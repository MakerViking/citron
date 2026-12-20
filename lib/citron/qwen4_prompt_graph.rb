require_relative 'qwen4'

module Citron
  # Long-prompt groups share working memory among consecutive layers. A
  # speculative group also exposes one layer's features to the draft model.
  class Qwen4PromptGraph < Qwen4
    LOOP_MIXERS = [15,19,23,27].freeze

    # RADV exposes a 32-bit storage buffer range. Larger context allocations
    # may require fewer layers in an arena, even with compact weights.
    def self.groups(model, layers, capacity, batch, taps: nil, looped: nil, **options)
      if looped && (layers.to_a != (0...40).to_a ||
          model.metadata.values_at('qwen4exp.embedding_length','qwen4exp.hyper_connection.count','qwen4exp.expert_count') != [2048,4,256])
        raise ArgumentError, '--looped requires the 40-layer, four-stream Qwen4-35B-A3B'
      end
      options[:taps] = taps if taps
      options[:adapter] = looped if looped
      sections = looped ? [[0...12,1],[12...28,3],[28...40,1]] : [[layers,1]]
      groups = []
      # The workspace output address of the last group built (see build_slice).
      handoff = nil
      sections.each do |section,visits|
        slices = []
        section.each do |layer|
          if slices.empty? || slices.last.size == 8 || (looped && LOOP_MIXERS.include?(layer)) ||
             (taps&.include?(layer) && slices.last.any? { |i| taps.include?(i) })
            slices << []
          end
          slices.last << layer
        end
        anchor = groups.last
        slices = slices.flat_map do |slice|
          built = build_slice(model,slice,capacity,batch,options,visits,handoff)
          handoff = handoff_of(built,visits)
          built
        end
        slices.transpose.each_with_index do |pass,i|
          if i.positive?
            # The entry uses the prelude output. All four mixers read the previous pass's exit.
            pass.each { |g| g.reference = groups.last }
            pass.first.reference = anchor
          end
          groups.concat(pass)
        end
      end
      bytes = groups.map(&:scratch_bytes).compact.max
      groups.each { |g| g.workspace_bytes = bytes } if bytes
      groups
    end

    # A single-visit group with a shared workspace places its input where the
    # previous group left its output (input_at), so the link between them
    # copies nothing.
    def self.build_slice(model,slice,capacity,batch,options,visits,input_at)
      copies = []
      split = (slice.size+1)/2
      begin
        visits.times do |pass|
          # Later visits share weights and reserve their state after the previous visit.
          args = visits == 1 && input_at ? options.merge(input_at:input_at) : options
          if pass.positive?
            args = options.merge(pass:pass,owner:copies.first,start:copies.last.arena_bytes/4)
            args[:taps] = [] if options[:taps]
          end
          graph = new(model,slice,capacity,batch:batch,checkpoints:false,**args)
          break if graph.arena_bytes > 0xffff_ffff
          # The PLE layer starts a group, so the host gathers its rows while the
          # layers before it run. A PLE input in the shared workspace also
          # must not be overwritten by those layers' temporaries.
          if graph.ple_input
            i = slice.index { |layer| model.metadata.fetch('qwen4exp.ple.layers').include?(layer) }
            if i && i.positive?
              split = i
              break
            end
          end
          copies << graph
        end
        if copies.size == visits
          copies.first.storage_bytes = copies.last.arena_bytes if visits > 1
          return [copies]
        end
      rescue RangeError => e
        raise unless e.message == 'temporary layout exceeds uint32' && slice.size > 1
      end
      raise RangeError, 'one layer exceeds the arena limit' if slice.size == 1
      left = build_slice(model,slice.take(split),capacity,batch,options,visits,input_at)
      left + build_slice(model,slice.drop(split),capacity,batch,options,visits,handoff_of(left,visits))
    end

    # The input_at for the group after the built ones.
    def self.handoff_of(built,visits) = visits == 1 ? built.last.last.shared_output : nil

    attr_writer :reference

    # The output's workspace address, or nil outside the shared workspace.
    def shared_output = @shared_scratch && @output >> 30 == 1 ? @output : nil
    attr_reader :scratch_bytes, :tail_modes

    # Record a full-size matrix schedule for the aligned part of a known
    # remainder. The final short schedule consumes real tokens only.
    # tokens == :any records a fixed set for prompts of every length (the
    # server): each multiple of 128 up to 896 and of 1024 below the batch, 32,
    # and the powers of two below 32, so how a prompt is split never depends
    # on which request built the graph.
    def self.tail_modes(batch, tokens=nil, cached:false)
      return any_tail_modes(batch) if tokens == :any
      bulk = tokens ? (tokens%batch)/128*128 : (batch >= 1024 ? 512 : 0)
      short = tokens ? tokens%batch%32 : 0
      modes = [[bulk,20],[32,14],[short,21]].select { |width,_| width>1 && width<batch }
      return modes unless batch == 4096 && tokens
      # A cached graph outlives its first prompt. Keep the largest aligned
      # remainder and progressively smaller tiles to avoid repeated 32-row runs.
      modes.concat([[batch-128,25],[1024,26],[256,27]])
      # Keep every aligned remainder on matrix kernels, without changing the
      # short schedules or recording extra commands for one-shot generation.
      modes.concat([[2048,28],[512,29],[128,30]]) if cached
      modes.uniq(&:first).sort_by { |width,_| -width }
    end

    # Modes 25 and up (EXTRA_COMMANDS in src/compute.c) are free here: upstream's
    # batch-4096 tails above use 25..30 only for a known prompt length.
    ANY_TAIL_MODES = [20,21,*25..41].freeze

    def self.any_tail_modes(batch)
      bulk = ((1..7).map { |k| 128*k } + (1..7).map { |k| 1024*k }).select { |width| width < batch }
      widths = (bulk + [16,8,4,2]).select { |width| width < batch }.sort.reverse
      raise ArgumentError, "no tail modes for batch #{batch}" if widths.size >= ANY_TAIL_MODES.size
      modes = ANY_TAIL_MODES.each
      widths.map { |width| [width, modes.next] }.insert(widths.count { |w| w > 32 }, *([[32,14]] if batch > 32))
    end

    def initialize(model,layers,capacity,batch:,prompt_tokens:nil,cached:false,adapter:nil,pass:0,input_at:nil,**options)
      @input_at = input_at
      @tail_modes = self.class.tail_modes(batch,prompt_tokens,cached:cached)
      @shared_scratch = batch >= 1024 && !layers.empty?
      @retain_output = adapter && (layers.last == 11 || (layers.last == 27 && pass < 2))
      if pass.positive?
        @bridge = 'workspace_entry' if layers.first == 12
        @bridge = "mixer.#{layers.first}" if LOOP_MIXERS.include?(layers.first)
      end
      super(model,layers,capacity,batch:batch,**options)
      prepare_loop_bridge(adapter,pass) if @bridge
      @workspace_bytes = @scratch_bytes if @shared_scratch
    end

    private

    def prepare_loop_bridge(adapter,pass)
      entry = @bridge == 'workspace_entry'
      @bridge_data = {}
      load = lambda do |name|
        data = adapter.fetch(name)
        addr = reserve(data.bytesize/4)
        @bridge_data[addr] = data
        addr
      end
      @ref_row = reserve(@batch*8192)
      temp = [reserve(@batch*(entry ? 16384 : 8192)),reserve(@batch*128),reserve(@batch*8192)]
      norm_s = load.call(entry ? 'workspace_entry.norm_s.weight' : "#{@bridge}.norm.weight")
      norm_a = entry ? load.call('workspace_entry.norm_a.weight') : 0
      matrices = entry ? %w[entry_a_t entry_b_t] : %w[mix_a_t mix_b_t]
      gates = entry ? %w[gs_tanh gm_tanh] : %w[one_plus_dkappa_tanh gamma_tanh]
      @bridge_args = [entry ? 1 : 0,@input,@ref_row,*temp,norm_s,norm_a,
                      *matrices.map { |n| load.call("#{@bridge}.#{n}") },
                      *gates.map { |n| load.call("pass.#{pass}.#{@bridge}.#{n}") }]
      @bridge_kernel = prompt_kernel('qwen4_loop')
    end

    def record_input_transform(ctx,width)
      return unless @bridge
      Compute.link(ctx,@reference.ctx,@ref_row*4,@reference.output*4,width*8192*4)
      # Normalize four streams, project 8192 (or 16384) → 128 → 8192,
      # then apply the per-stream RMS match and learned residual gates.
      [4,8,512,4].each_with_index do |groups,phase|
        args = [phase,*@bridge_args].pack('L*').ljust(64, "\0")
        Compute.record_grid(ctx,@bridge_kernel,args,groups,width,1)
      end
    end

    def build_tail_schedules
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tails = {}
      @tail_modes.each do |width,mode|
        @batch = width
        @expert_order = nil
        yield
        @tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end

    def relocate_extra_schedules(resolve)
      @tails&.each_value do |schedule|
        schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
        schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      end
    end

    def upload_extra_parameters(arena)
      super
      @bridge_data&.each { |addr,data| arena[addr*4,data.bytesize] = data }
      @tails&.each_value { |_,base,params,_| arena[base*4,params.bytesize] = params }
    end

    def record_extra_schedules(ctx,previous,readback)
      @tails&.each do |mode,(width,_,_,dispatches)|
        Compute.check(Compute.begin_extra(ctx,mode-2))
        record_prompt_rows(ctx,previous,width,dispatches)
        record_aux_outputs(ctx,width)
        Compute.output(ctx,@output*4,width*@output_size*4) if readback
        Compute.check(Compute.finish(ctx))
      end
    end

    # Place large, simultaneously live prompt tensors first. Small intermediate
    # rows can occupy gaps between them in different layers of the group.
    def scratch_prefix(name,words)
      @scratch_prefix ||= {}
      if (entry = @scratch_prefix[name])
        raise 'scratch prefix too small' if words > entry.last
        return entry.first
      end
      address = (1 << 30) + @scratch_prefix.values.sum(&:last)
      @scratch_prefix[name] = [address,words]
      address
    end

    def pack_temporaries(spans, base)
      private_end = base
      base = (1 << 30) + @scratch_prefix.values.sum(&:last) if @shared_scratch
      fixed = {}
      fixed[@input] = @input_at if @shared_scratch && @input_at && @input_at >= base && spans.key?(@input)
      order = spans.sort_by { |addr,(first,_)| [-@temporary.fetch(addr),first] }.map(&:first) - fixed.keys
      locations,stop = first_fit(order, spans, base, fixed)
      if @shared_scratch
        @scratch_bytes = (stop-(1 << 30))*4
        raise RangeError, 'scratch exceeds the storage buffer limit' if @scratch_bytes > 0xffff_ffff
        stop = private_end
      end
      [locations,stop]
    end

    # Pipelines sharing the same tensor layout share one specialization. The
    # primary decode pipeline is created before its layout is available.
    def workspace_masks
      return @workspace_masks if @workspace_masks
      kernels = @prompt_kernels.invert
      variants = @variants.invert
      primary = [decode_shader, attention_shader, 'prepare']
      masks = {}
      @workspace_sources = {}
      bind = lambda do |op, words|
        id = op.first
        shared = words.each_index.sum { |i| words[i] >> 30 == 1 ? 1 << i : 0 }
        if id.zero? || (masks.key?(id) && masks[id].last != shared)
          shader, formats = kernels[id]
          shader ||= primary[id] || 'tile_matvec'
          formats ||= variants[id]
          variant = prompt_kernel(shader, formats, storage: shared)
          @workspace_sources[variant] = id
          op[0] = id = variant
        end
        masks[id] = [0xffff ^ shared, shared]
      end
      @dispatches.each { |op| bind.call(op,op[2]) }
      schedules = [@prompt_dispatches,*(@tails || {}).values.map(&:last),*(@verify || {}).values.map(&:last)]
      schedules.compact.each do |schedule|
        schedule.each { |op| bind.call(op,op[1].unpack('L16')) }
      end
      @workspace_masks = masks
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64
      alloc(stride,rows:slots)
    end

    def pinned_temporaries
      pins = super - [@input,@output]
      pins << @output if @retain_output
      pins << @input if @bridge
      pins
    end
  end

  class Qwen4CompletionGraph < Qwen4PromptGraph
    private

    def pinned_temporaries
      @shared_scratch ? super - [@ple_input] : super
    end

    def build_prompt_schedule
      super
      build_tail_schedules { super }
    end
  end
end
