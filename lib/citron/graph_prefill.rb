module Citron
  class Graph
    def prompt_times(ctx, base = @prompt_base, params_buffer = @prompt_params, dispatches = @prompt_dispatches)
      return {} unless dispatches
      n = dispatches.size
      buf = "\0" * (8*n)
      count = Compute.last_times(ctx, buf, n)
      sums = Hash.new(0.0)
      buf.unpack('d*').first(count).each_with_index do |ms, i|
        kernel, params = dispatches[i]
        kernel = @workspace_sources.fetch(kernel,kernel) if @workspace_sources
        shader = @prompt_kernels.key(kernel)&.first
        label = if kernel.zero?
                  {14=>'cache staging',16=>'activation staging',17=>'projection reduction',
                   20=>'convolution state'}.fetch(params.unpack1('L'),'other')
                elsif %w[decode_qwen4_prompt decode_qwen4_prompt_strided].include?(shader)
                  address = params.unpack1('L')
                  op = @shared_opcodes&.[](address) || params_buffer.unpack1('L',offset:(address-base/16)*64)
                  "prompt op #{op}"
                else
                  shader || 'projection'
                end
        if ENV['CITRON_PROFILE_WEIGHTS']=='1' && (%w[tile_prompt projection].include?(label) || label.match?(/\Aqwen4_verify[2-7]\z/))
          @weight_labels ||= @weights.values.to_h { |offset,t,_| [offset,"#{t.name.sub(/\Ablk\.\d+\./,'').delete_suffix('.weight')} #{t.type} #{t.dims.first(2).join('x')}"] }
          names = params.unpack('L16')[4,2].reject(&:zero?).map { |offset| @weight_labels.fetch(offset,'?') }
          label = "#{label} #{names.join('+')}"
        end
        sums[label] += ms
      end
      sums
    end

    private

    # Address operands that refer to token-local scratch. Weights, causal state
    # and the K/V cache are shared. Recurrent updates replay in token order.
    TOKEN_ARGS = { 0 => [1,3], 1 => [1,4], 2 => [1,2,3,7], 3 => [1,2,3],
                   5 => [1,3,7,10], 6 => [1,3], 7 => [1,2,3,5], 19 => [1,4], 18 => [1,2,3], 13 => [1,2,3,5], 15 => [1,3,5], 12 => [1,2] }.freeze

    def prompt_shader(kernel) = KERNELS.fetch(kernel) + '_prompt'
    def token_fields(op) = TOKEN_ARGS.fetch(op)
    def serial_op?(op) = [1,2].include?(op)

    def prompt_kernel(shader, formats = nil, storage: nil)
      @prompt_kernels[[shader, formats, storage]] ||= KERNELS.size + @variants.size + @prompt_kernels.size
    end

    def prompt_operations = @dispatches

    def build_prompt_schedule
      ops = prompt_operations.each
      prepare_prompt_workspace
      @words = (@words + 15) & ~15
      @prompt_base = @words
      @prompt_params = String.new(encoding: Encoding::BINARY)
      @prompt_dispatches = []
      loop do
        kernel, groups, args = ops.next
        if kernel == :direct
          # A row unit's dispatch for verification rows.
          @prompt_dispatches << args
        elsif kernel == 1
          merge_kernel, heads, merge = ops.next
          raise 'expected tiled attention merge' unless merge_kernel.zero? && [7,13].include?(merge.first)
          schedule_prompt_attention(groups, args, heads, merge)
        elsif kernel.zero? && args[0] == 1 && @batch >= 64
          convolve = args.dup
          convolve[0] = 19
          stride = @strides.fetch(args[1])
          convolve[6] = stride
          prompt_op(0, groups, convolve, 0, @batch)
          commit = [20,args[1],args[3],args[5],@position,@batch,stride]
          @prompt_dispatches << [0, commit.pack('L*').ljust(64, "\0"), groups, 1]
        elsif kernel.zero? && args[0] == 2 && args[10] == 128 && (@batch >= 64 || @capacity >= 1024)
          schedule_delta(args, groups)
        elsif kernel >= KERNELS.size
          schedule_projection(kernel, groups, args)
        else
          prompt_op(kernel, groups, args, 0, @batch)
        end
      end
      reserve(@prompt_params.bytesize / 4)
      (@prompt_schedules ||= []) << @prompt_dispatches unless @temporary.empty?
    end

    def schedule_prompt_attention(groups, args, heads, merge)
      # Matrix attention consumes complete groups of 16 prompt rows. Verification
      # reuses the same arena for shorter windows through the tiled attention path.
      if @batch % 16 == 0 && @matrix_partials.key?(args[3])
        schedule_matrix_attention(args, merge)
        return
      end
      slots = @partial_slots.fetch(args[3])
      (0...@batch).step(slots) do |first|
        count = [slots, @batch-first].min
        prompt_op(1, groups, args, first, count)
        prompt_op(0, heads, merge, first, count)
      end
    end

    def schedule_matrix_attention(args, merge)
      dest, splits, window, keys, values, merged = @matrix_partials.fetch(args[3])
      q, k, v, _, pos, dim, kvheads, repeats = args
      nh = kvheads * repeats
      matrix_kernel = prompt_kernel('prompt_attention')
      windows = (splits+window-1)/window
      (0...splits).step(window) do |first_split|
        n = [window, splits-first_split].min
        stage = [14,k,v,keys,values,pos+@batch-1,kvheads,first_split*128]
        @prompt_dispatches << [0, stage.pack('L*').ljust(64, "\0"), n*128*kvheads, 1]
        lanes = @partial_slots.fetch(dest)
        (0...@batch).step(lanes) do |first|
          count = [lanes,@batch-first].min
          params = [q+first*dim*nh,keys,values,dest,pos+first,nh,kvheads,window,first_split]
          @prompt_dispatches << [matrix_kernel, params.pack('L*').ljust(64, "\0"), [n,nh], count/16]
          if windows > 1
            collect = [15,dest,0,merged,dim,pos,window,128,first_split*128,windows,first_split/window] + [0]*5
            prompt_op(0, nh*(dim/16), collect, first, count)
          else
            collect = [13,dest,merge[2],merge[3],dim,pos,splits,128] + [0]*8
            prompt_op(0, nh*(dim/16), collect, first, count)
          end
        end
      end
      if windows > 1
        collect = [13,merged,merge[2],merge[3],dim,pos,windows,128*window] + [0]*8
        prompt_op(0, nh*(dim/16), collect, 0, @batch)
      end
    end

    def schedule_projection(kernel, groups, args)
      formats = @variants.key(kernel)
      tile = @batch % 8 == 0 ? 8 : 1
      kernel = prompt_kernel('tile_prompt', formats) if tile == 8
      @prompt_dispatches << [kernel, args.pack('L16'), groups, @batch / tile]
    end

    def prompt_op(kernel, groups, args, first, count)
      fields = case kernel
               when 0 then token_fields(args.first)
               when 1 then [0,3,4,9]
               when 2 then [0,1,2,4,5,6,7]
               end
      start = (@prompt_base + @prompt_params.bytesize / 4) / 16
      if @shared_scratch && count >= 64
        base = args.dup
        strides = Array.new(16,0)
        serial = kernel.zero? && serial_op?(args.first)
        if serial
          base[15] = @position+first
          strides[15] = 1
        end
        fields.each do |i|
          next if args[i].zero?
          strides[i] = @strides.fetch(args[i])
          base[i] += first*strides[i] unless @partial_slots.key?(args[i])
        end
        @prompt_params << base.pack('L16') << strides.pack('L16')
        schedule = [start,serial ? count : 0].pack('L2').ljust(64,"\0")
        shader = prompt_kernel(prompt_shader(kernel)+'_strided')
        @prompt_dispatches << [shader,schedule,groups,serial ? 1 : count]
        prompt_operands(args)
        return
      end
      # Verification widths can read the same prefix of immutable token rows.
      reused = false
      if @param_prefixes
        key = [kernel,args,fields,first]
        previous = @param_prefixes[key]
        if previous && previous.last >= count
          start = previous.first
          reused = true
        else
          @param_prefixes[key] = [start,count]
          (@shared_opcodes ||= {})[start] = args.first if kernel.zero?
        end
      end
      serial = kernel.zero? && serial_op?(args.first)
      schedule = [start, serial ? count : 0].pack('L2').ljust(64, "\0")
      @prompt_dispatches << [prompt_kernel(prompt_shader(kernel)), schedule, groups, serial ? 1 : count]
      prompt_operands(args)
      return if reused
      (first...first+count).each do |token|
        params = args.dup
        params[15] = @position + token if serial
        fields.each do |i|
          next if args[i].zero?
          lane = @partial_slots.key?(args[i]) ? token - first : token
          params[i] += lane * @strides.fetch(args[i])
        end
        @prompt_params << params.pack('L16')
      end
    end

    # The last prompt dispatch reads its operands from per-token parameter
    # rows built from these arguments rather than from its own parameters.
    def prompt_operands(args)
      return if @temporary.empty?
      (@prompt_operands ||= {}.compare_by_identity)[@prompt_dispatches.last] = args
    end

    # Temporaries a prompt dispatch may access: its parameters and the
    # arguments behind its parameter rows.
    def dispatch_operands(op) = op[1].unpack('L16') + @prompt_operands&.[](op).to_a

    def temporary_operands(_kernel, args) = args

    # Placement orders temporaries by their lifetimes in the generic op
    # sequence. The GPU runs them in other orders, though: prompt schedules
    # fuse ops (one dispatch may read an operand of one generic op and write
    # the result of a later one) or alternate them over slots of rows, and
    # decode and short widths run row units. Every schedule that uses the
    # temporaries is also given as [operands, independent] per dispatch. Two
    # temporaries may share memory only if their lifetimes are disjoint in
    # the generic sequence and in each of these schedules.
    def dispatch_schedules
      @prompt_schedules.to_a.map { |ops| ops.map { |op| [dispatch_operands(op),op[4]] } }
    end

    # Host-written inputs are live from the start of every schedule, and the
    # caller reads the results after it.
    def live_inputs = [@input, *extra_inputs.map(&:first)]
    def live_outputs = [@output]

    # Lifetimes over barrier phases. An independent dispatch has no barrier of
    # its own and runs concurrently with the next one.
    def phase_spans(schedule, owner)
      spans = {}
      phase = 0
      schedule.each do |operands, independent|
        operands.each do |word|
          next unless (addr = owner.call(word))
          (spans[addr] ||= [phase,phase])[1] = phase
        end
        phase += 1 unless independent
      end
      live_inputs.each { |addr| spans[addr][0] = 0 if spans.key?(addr) }
      live_outputs.each { |addr| spans[addr][1] = phase if spans.key?(addr) }
      spans
    end

    # Whether two temporaries are live at the same time in any schedule.
    # Do two temporaries' lifetimes (one span or nil per schedule, generic
    # order first) overlap in any schedule? Called for every pair of placed
    # temporaries, so it avoids allocating.
    def interfere?(mine, theirs)
      i = 0
      while i < mine.size
        x, y = mine[i], theirs[i]
        return true if x && y && x[0] <= y[1] && y[0] <= x[1]
        i += 1
      end
      false
    end

    # First fit in the given order: each temporary takes the lowest offset
    # from base that no interfering, already placed temporary occupies.
    # fixed maps temporaries to preset offsets, placed before the others.
    def first_fit(order, spans, base, fixed = {})
      schedules = [spans,*@schedule_spans]
      locations = {}
      regions = []
      stop = base
      fixed.sort_by(&:last).each do |addr,start|
        finish = start+@temporary.fetch(addr)
        regions << [start,finish,schedules.map { |s| s[addr] }]
        locations[addr] = start
        stop = [stop,finish].max
      end
      order.each do |addr|
        size = @temporary.fetch(addr)
        mine = schedules.map { |s| s[addr] }
        start = base
        regions.each do |offset,limit,theirs|
          next unless interfere?(mine, theirs)
          break if start+size <= offset
          start = [start,limit].max
        end
        finish = start+size
        regions.insert(regions.bsearch_index { |r| r.first >= start } || regions.size,[start,finish,mine])
        locations[addr] = start
        stop = [stop,finish].max
      end
      [locations,stop]
    end

    def pack_temporaries(spans, base)
      first_fit(spans.sort_by { |_,r| r.first }.map(&:first), spans, base)
    end

    def place_temporaries
      ends = @temporary.map { |addr,size| addr+size }
      addrs = @temporary.keys
      owner = lambda do |word|
        next unless word >= TEMP_BASE && word < @next_temporary
        addrs.fetch(ends.bsearch_index { |e| word < e })
      end
      spans = {}
      @dispatches.each_with_index do |(kernel, _, args), index|
        temporary_operands(kernel,args).each do |arg|
          if (base_addr = owner.call(arg))
            (spans[base_addr] ||= [index,index])[1] = index
          end
        end
        if @matrix_partials.key?(args[3])
          combined = @matrix_partials.fetch(args[3]).last
          spans[combined] = [index,index+1] if @temporary.key?(combined)
        end
      end
      # Inputs are populated before replay and the caller reads the results afterwards.
      live_inputs.each { |addr| spans[addr][0] = 0 if spans.key?(addr) }
      live_outputs.each { |addr| spans[addr][1] = @dispatches.size if spans.key?(addr) }
      @schedule_spans = dispatch_schedules.map { |schedule| phase_spans(schedule, owner) }
      # A temporary that the generic sequence never touches stays live throughout.
      @schedule_spans.each { |s| s.each_key { |addr| spans[addr] ||= [0,@dispatches.size] } }
      locations = {}
      pinned_temporaries.uniq.each do |addr|
        locations[addr] = reserve(@temporary.fetch(addr)) if @temporary.key?(addr)
      end
      base = @words
      movable = spans.reject { |addr,_| locations.key?(addr) }
      placements,stop = pack_temporaries(movable,base)
      locations.merge!(placements)
      @words = stop
      resolve = lambda do |word|
        addr = owner.call(word)
        next word unless addr
        locations.fetch(addr) + word-addr
      end
      @resolve = resolve
      @position,@input,@output = [@position,@input,@output].map(&resolve)
      relocate_extra_inputs(resolve)
      @checkpoints.transform_values!(&resolve)
      @dispatches.each { |_,_,args| args.map!(&resolve) }
      @prompt_dispatches.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
      @prompt_params = @prompt_params.unpack('L*').map(&resolve).pack('L*')
      relocate_extra_schedules(resolve)
      @schedule_spans = @prompt_operands = @prompt_schedules = nil
    end
  end
end
