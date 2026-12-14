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
        if ENV['CITRON_PROFILE_WEIGHTS']=='1' && %w[tile_prompt qwen4_verify2 qwen4_verify4 qwen4_verify_partial projection].include?(label)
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
                   5 => [1,3,7], 6 => [1,3], 7 => [1,2,3,5], 19 => [1,4], 18 => [1,2,3], 13 => [1,2,3,5], 15 => [1,3,5], 12 => [1,2] }.freeze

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

    def temporary_operands(_kernel, args) = args

    # Lifetimes come from the generic op sequence. A subclass that later fuses
    # a run of those ops into fewer dispatches widens them here.
    def extend_fused_spans(_spans, _owner); end

    def pack_temporaries(spans, base)
      locations = {}
      stop = base
      active = []
      spans.sort_by { |_,r| r.first }.each do |addr,(first,last)|
        active.reject! { |x| x[2] < first }
        start = base
        size = @temporary.fetch(addr)
        active.each do |used, length, _|
          break if start+size <= used
          start = [start,used+length].max
        end
        active << [start,size,last]
        active.sort_by!(&:first)
        locations[addr] = start
        stop = [stop,start+size].max
      end
      [locations,stop]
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
      extend_fused_spans(spans, owner)
      # Inputs are populated before replay and the caller reads the result afterwards.
      spans.fetch(@input)[0] = 0 if spans.key?(@input)
      spans.fetch(@output)[1] = @dispatches.size if spans.key?(@output)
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
    end
  end
end
