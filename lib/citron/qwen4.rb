require_relative 'graph'
require_relative 'sampling'
require_relative 'langfix'

module Citron
  # Single-sequence Qwen4 trunk. Groups exchange four residual streams on device.
  class Qwen4 < Graph
    # Compact projection IDs occupy the range starting at 32. A nil layout
    # reads GGUF blocks directly. :compact interleaves an equal-size tile.
    TILES = %w[IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q8_0 Q4_K IQ1_S IQ1_M Q3_K Q2_K Q5_K Q6_K].to_h do |type|
      layout = %w[Q2_K Q3_K IQ1_S IQ1_M].include?(type) ? nil : :compact
      [type, [32 + GGUF::TYPES.index(type), layout]]
    end.freeze
    WMMA_EXPERT_FORMATS = %w[Q8_0 Q4_K Q5_K Q6_K IQ4_XS].map { |type| TILES.fetch(type).first }.freeze
    WIDE_WMMA_EXPERT_FORMATS = (WMMA_EXPERT_FORMATS + %w[IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S].map { |type| TILES.fetch(type).first }).freeze
    BACKBONE_MATRIX_FORMATS = %w[Q4_K Q5_K Q6_K IQ4_XS].map { |type| TILES.fetch(type).first }.freeze
    attr_reader :ple_input

    def self.prefill_batch(tokens, verifier: false, model: nil, capacity: nil, looped: nil)
      # Without matrix cores (RDNA2) the packed-dot prompt kernels run fastest
      # at 1024 on a 16K prompt (64: 1313, 256: 2056, 1024: 2824, 2048: 2639,
      # 4096: 2382 tok/s on an RX 6900 XT). Batch 1024 also shares one
      # workspace across layers, the smallest layout of any width. The
      # DFlash2 verifier uses the same width: greedy DFlash2 output equals
      # ordinary output only at a shared prefill width.
      return 1024 if !looped && !Compute.matrix?
      return 32 if tokens < 4096
      # Leave room for the two extra passes' KV and recurrent state at 256K.
      return 128 if looped
      if tokens >= 32_768 && model &&
         model.metadata['general.file_type'] == 23 &&
         model.metadata.values_at('qwen4exp.embedding_length','qwen4exp.expert_feed_forward_length',
                                  'qwen4exp.expert_count','qwen4exp.expert_used_count') == [2048,512,256,8] &&
         model.tensors['blk.0.ffn_gate_exps.weight']&.type == 'IQ2_XXS' &&
         model.tensors['blk.0.ffn_down_exps.weight']&.type == 'IQ3_S'
        return 4096
      end
      if model && capacity && capacity <= 65_536 && tokens >= 32_768 &&
         model.metadata['general.file_type'] == 15 && model.metadata['general.name'] == 'Qwen4-35B-A3B' &&
         model.tensors['blk.0.ffn_gate_exps.weight']&.type == 'IQ4_XS' &&
         model.tensors['blk.0.ffn_down_exps.weight']&.type == 'Q5_K'
        return 4096
      end
      verifier ? 512 : 768
    end

    def initialize(*args, candidates: 0, langfix: false, sampling: nil, batch: 1, checkpoints: true, prompt_cache_layer: nil, split_ffn: ENV.key?('CITRON_SPLIT_FFN'), **kwargs)
      raise ArgumentError, 'supported batches are 1 through 32 or 64, 128, 256, 512, 768, 1024, 2048, 4096 or 8192' unless batch.between?(1,32) || [64,128,256,512,768,1024,2048,4096,8192].include?(batch)
      @prompt_cache_layer = prompt_cache_layer
      @unused_prompt_queries = []
      @pool_score_grids = {}
      @stream_prepares = {}
      @attention_workspaces = {}
      @short_kernels = {}
      @routed_quant = {}
      @prefill_combine = {}
      @combined_norm = {}
      @prefill_mix = {}
      @silu_pack = {}
      @mix_inverse = {}
      @mixer_down_q8 = {}
      @mixer_low = {}
      @recurrent_pack = {}
      @recurrent_gated = {}
      # RDNA2 and older have no matrix cores. Every WMMA branch below then
      # takes its packed-dot fallback.
      @matrix = Compute.matrix?
      @matrix_expert_formats = !@matrix ? [] : batch >= 4096 ? WIDE_WMMA_EXPERT_FORMATS : WMMA_EXPERT_FORMATS
      @use_langfix = langfix
      @split_ffn = split_ffn
      @candidates = candidates
      @sampling = sampling
      @keep_checkpoints = checkpoints
      @select_scratch = []
      @row_units = []
      @decode_moves = []
      super(*args, batch: batch, **kwargs)
      # Placement already built and marked the decode sequence when it packed
      # temporaries, before their addresses could coincide.
      @dispatches = @decode_dispatches || decode_sequence
      if ENV['CITRON_PROFILE_GATE_REPLAY']=='1'
        # The immediate replay overwrites the same gate output. Give it a
        # separate timing label so each layer is its own cache-reuse control.
        @dispatches = @dispatches.flat_map do |op|
          name = @prompt_kernels.key(op.first)&.first
          %w[qwen4_ffn_gate qwen4_ffn_gate_stream qwen4_ffn_gate_expert_major].include?(name) ? [op,op] : [op]
        end
      end
    end

    # Each verifier row sees the committed prefix and its own speculative inputs.
    def write_penalty_history(arena, history, ids)
      rows = ids.map do |id|
        history = (history + [id]).last(Sampling::HISTORY)
        unique = history.uniq
        unique.fill(0xffffffff, unique.size...Sampling::HISTORY)
      end
      data = rows.flatten.pack('L<*')
      arena[@penalty_input*4,data.bytesize] = data
      history
    end

    def write_langfix_phase(arena, phase, ids)
      rows = ids.map { |id| phase.consume(id) ? 1 : 0 }.pack('L<*')
      arena[@reasoning_input*4,rows.bytesize] = rows
    end

    private

    def select_output(greedy)
      if @sampling&.penalties?
        @penalty_input = alloc(Sampling::HISTORY)
        record(0, 1, 42, @output, @penalty_input, bits(@sampling.presence_penalty), bits(@sampling.repetition_penalty))
      end
      return super if @candidates.zero?
      n = @output_size
      pairs = 0
      loop do
        groups = (n+255)/256
        dest = alloc(groups*@candidates*2)
        record(0, groups, 32, @output, dest, n, @candidates, pairs)
        @output = dest
        n = groups*@candidates
        pairs = 1
        break if groups == 1
      end
      @output_size = @candidates*2
    end

    # Extend the preceding mix unit over the next op when that op packs the
    # unit's output for a projection.
    def record(kernel, groups, *args)
      pack, @pack_after = @pack_after, nil
      super
      unit, mixed = pack
      if unit && kernel == 2 && args[0] == mixed && args[1,4].all?(&:zero?) && args[6].to_i.zero?
        unit.last = @dispatches.last
        unit.state[:qx] = args[5]
      end
    end

    def tile_formats = TILES

    # Panels for GPUs without matrix cores, by input width and whether a
    # second (up) projection is fused: shader, rows per lane cluster and
    # prompt positions per workgroup. Bit-identical to qwen4_panel*_prompt.
    BUTTERFLY_PANELS = {
      [256, false] => ['qwen4_panel1_butterfly8', 4, 64],
      [512, false] => ['qwen4_panel1_butterfly16', 4, 32],
      [2048, false] => ['qwen4_panel2_butterfly', 8, 256],
      [2048, true] => ['qwen4_panel2_pair_butterfly', 2, 128],
      [4096, false] => ['qwen4_panel4_butterfly', 4, 128]
    }.freeze
    HALF_PLANES = 15
    LANGFIX_HEAD = 2048 # specialization bit in tile_matvec
    def projection_format(tensor)
      cols,rows = tensor.dims
      return super | LANGFIX_HEAD if @langfix && tensor.name == 'output.weight'
      return super unless @batch >= 64 && tensor.type == 'BF16' && cols % 1024 == 0 && rows % 16 == 0
      (@half_planes ||= {})[tensor.name] = true
      HALF_PLANES
    end

    def weight_layout(tensor)
      @half_planes&.key?(tensor.name) ? :half_planes : super
    end

    def weight_row_bytes(t, expand)
      raise "unsupported compact weight format #{t.type} in #{t.name}" if expand && t.type != 'BF16'
      Weights.row_size(t)
    end

    def meta(key) = @model.metadata.fetch("qwen4exp.#{key}")
    def streams = meta('hyper_connection.count')
    def input_width = @emb * streams
    def extra_inputs
      inputs = @ple_input ? [[@ple_input,@emb]] : []
      inputs << [@rope_input,6] if @rope_input
      inputs << [@penalty_input,Sampling::HISTORY] if @penalty_input
      inputs << [@reasoning_input,1] if @reasoning_input
      inputs
    end
    def relocate_extra_inputs(resolve)
      @ple_input = resolve.call(@ple_input) if @ple_input
      @rope_input = resolve.call(@rope_input) if @rope_input
      @penalty_input = resolve.call(@penalty_input) if @penalty_input
      @reasoning_input = resolve.call(@reasoning_input) if @reasoning_input
    end

    def variant_loader(shader)
      return :add_wave32_variant if %w[qwen4_panel2_butterfly qwen4_backbone_wmma qwen4_routed_wmma qwen4_routed_dot4 tile_matvec qwen4_ffn_verify_input qwen4_ffn_reuse_gate qwen4_ffn_verify_down qwen4_ffn_gate qwen4_ffn_down qwen4_ffn_gate_grouped qwen4_ffn_down_grouped qwen4_ffn_gate_rows4 qwen4_ffn_gate_expert_major qwen4_ffn_gate_stream qwen4_expert_fused qwen4_expert_serial qwen4_expert_gate qwen4_expert_down qwen4_expert_down_packed qwen4_control_gate qwen4_control_down].include?(shader)
      super
    end

    def decode_shader = 'decode_qwen4'

    def temporary_operands(kernel, args)
      if kernel.zero? && args.first.zero? && (pack = @recurrent_pack[args[3]])
        return args + pack
      end
      if kernel >= KERNELS.size && (dest = @mixer_down_q8[args[2]] || @routed_quant[args[2]])
        return args + [dest]
      end
      if kernel.zero? && args.first==36 && (combined=@combined_norm[args[2]])
        return args + combined + @stream_prepares.fetch(args[2])[1,3]
      end
      if kernel.zero? && args.first == 22 && (mix = @prefill_mix[args[2]])
        return args + mix.drop(1)
      end
      if kernel.zero? && args.first == 21 && (packed = @silu_pack[args[3]])
        return args + [packed]
      end
      if kernel.zero? && args.first == 31 && (grid = @pool_score_grids[args[1]])
        # Later score windows still read the queries after the first selector writes.
        return args + [grid.last[1]]
      end
      super
    end

    # Selection for decode and target verification (qwen4_select.comp).
    SELECT_ROWS = 8
    SELECT_SCORE_GROUPS = 256
    # STAGE 2 of qwen4_select.comp keeps per-tile counters for this many tiles.
    SELECT_MAX_TILES = 1024
    def select_scratch_words(blocks) = 264 + 3*((blocks+255)/256) + 2*2048

    # Four dispatches selecting attention pools for `rows` rows, matching
    # op30, op35, qwen4_cutoff and op39/op40.
    def select_dispatches(score_args, cutoff_args, scratch, tiles, stride)
      _, query, pooled, scores, position, keep = score_args
      _, _, selected, last = cutoff_args
      params = [query,pooled,scores,stride,position,keep,scratch,selected,last,tiles]
      [[0,SELECT_SCORE_GROUPS],[1,tiles],[2,1],[3,tiles]].map do |stage,groups|
        [prompt_kernel("qwen4_select#{stage}"),groups,params]
      end
    end

    def attention_workspace(stride, slots)
      return super unless @sparse
      @attention_workspaces[[stride,slots]] ||= reserve(stride*slots)
    end

    def attention_shader = @sparse ? 'qwen4_attention' : super

    def prompt_shader(kernel)
      return 'decode_qwen4_prompt' if kernel.zero?
      return 'qwen4_attention_prompt' if kernel == 1 && @sparse
      super
    end

    QWEN4_FIELDS = {
      8=>[1,2,3], 21=>[1,3], 22=>[1,2,3], 23=>[1,2,3,4], 24=>[1,2,3],
      25=>[2,3], 26=>[1,2,3,4,7], 27=>[1,2,3,4], 28=>[1,2,3,6],
      29=>[1,4,10], 30=>[1,3,4], 31=>[1,2,3,4], 32=>[1,2], 33=>[1,2,3,7], 34=>[1,7,8], 36=>[1,2], 41=>[1,3], 42=>[1,2],
      43=>[1,3,4], 44=>[1,3,4], 45=>[1,4,10,13]
    }.freeze
    def token_fields(op) = QWEN4_FIELDS.fetch(op) { super }
    def serial_op?(op) = op == 28 || op == 29 || op == 34 || super

    def view(base, offset)
      @strides[base+offset] = @strides.fetch(base)
      base+offset
    end

    def prepare_prompt_workspace
      jobs = @batch * meta('expert_used_count')
      @expert_tile = if @batch >= 512
                       16
                     elsif @batch >= 64
                       4
                     else
                       1
                     end
      # Round each expert's run up to a whole tile when ordering the jobs.
      # Each of the 256 experts may need up to tile-1 padding slots.
      @ordered_jobs = (jobs + 256 * (@expert_tile-1)) / @expert_tile * @expert_tile
      if @batch >= 8 && meta('expert_count') == 256
        @expert_order = @shared_scratch ? scratch_prefix(:order,@ordered_jobs) : reserve(@ordered_jobs)
      end
      stride = 4 * meta('ssm.time_step_rank')
      @delta_coefficients ||= @shared_scratch ? scratch_prefix(:coefficients,@batch*stride) : reserve(@batch*stride)
      @strides[@delta_coefficients] = stride
    end

    # Per-row snapshots of a recurrent state during verification.
    def prefix_state(_state) = 0
    # The DeltaNet state; verification graphs recompute it at commit.
    def recurrent_state(words) = state(words)
    # Verification graphs keep each layer's per-row DeltaNet inputs.
    def recurrent_inputs(_words) = nil

    # Hard expert routing amplifies small recurrent errors. Keep the scalar
    # multiplication and summation order while reusing state across the batch.
    def schedule_delta(args, groups)
      vh = groups / 128
      coefficients = @delta_coefficients
      prepared = args.dup
      prepared[0], prepared[7] = 33, coefficients
      prompt_op(0, vh, prepared, 0, @batch)
      if @batch >= 32
        params = [args[1],coefficients,args[6],args[7],args[11],vh,@batch,@position]
        shader = @batch >= 128 ? 'qwen4_delta_wave' : 'qwen4_delta_prompt'
        @prompt_dispatches << [prompt_kernel(shader),params.pack('L*').ljust(64,"\0"),groups/2,1]
        return
      end
      update = args.dup
      update[0], update[8] = 34, coefficients
      prompt_op(0, groups, update, 0, @batch)
    end

    def prompt_op(kernel, groups, args, first, count)
      # Independent prompt positions already occupy many waves; the additional
      # cross-workgroup histogram pays off only for single-token decode.
      return if kernel.zero? && [35,39,40].include?(args.first)
      return if kernel==2 && first.zero? && count>=512 && @routed_quant.key?(args[0])
      if first.zero? && count>=64
        if kernel.zero? && args.first.zero? && (pack = @recurrent_pack[args[3]])
          gate,q8 = pack
          params = [args[1],gate,args[2],q8,@strides.fetch(gate),args[5]]
          @prompt_dispatches << [prompt_kernel('qwen4_recurrent_pack'),params.pack('L*').ljust(64,"\0"),groups,count]
          return
        end
        return if kernel.zero? && args.first==24 && @recurrent_gated.key?(args[3])
        return if kernel==2 && @recurrent_gated.key?(args[0])
      end
      if first.zero? && packed_mixer_width?(count)
        return if kernel.zero? && args.first == 21 && @mixer_down_q8.key?(args[1])
        return if kernel == 2 && @mixer_low.key?(args[0])
      end
      if kernel.zero? && first.zero? && count>=64
        return if args.first==23 && @prefill_combine.key?(args[4])
        if args.first==36 && (combined=@combined_norm[args[2]])
          residual,norm,normalized,qx,eps = @stream_prepares.fetch(args[2])
          x,branch,inject = combined
          normalized,inverse = 0,args[2] if @mix_inverse.key?(args[2])
          params = [x,branch,inject,residual,norm,normalized,qx,eps,@strides.fetch(inject),inverse.to_i]
          @prompt_dispatches << [prompt_kernel('qwen4_combine_norm'),params.pack('L*').ljust(64,"\0"),4,count]
          return
        end
      end
      if kernel.zero? && args.first==22 && first.zero? && count%128==0 && (mix=@prefill_mix[args[2]])
        weight,quantized = mix
        if @matrix
          params = [args[1],quantized,args[3],256,weight,0,0,0,0,8192]
          @prompt_dispatches << [prompt_kernel('qwen4_hc_wmma'),params.pack('L*').ljust(64,"\0"),64,count/128]
        else
          # The up projection's butterfly panel finishes the four gates of a
          # channel in one lane cluster and mixes the streams as op 22 does.
          _,_,residual,inverse,norm = mix
          params = [residual,quantized,args[3],256,weight,args[5],norm,inverse,@table_offset,args[4]*args[5]]
          shader = prompt_kernel('qwen4_hc_mix_butterfly',[TILES.fetch('Q8_0').first|1024,0])
          @prompt_dispatches << [shader,params.pack('L*').ljust(64,"\0"),args[4]/16,count/64]
        end
        return
      end
      if first.zero? && count >= 64
        if kernel.zero? && args.first == 36 && (params = @stream_prepares[args[2]])
          if streams == 4 && @emb == 2048
            # Same normalization as qwen4_combine_norm, so a layer's result
            # does not depend on where the graph groups begin.
            residual,norm,normalized,qx,eps = params
            normalized,inverse = 0,args[2] if @mix_inverse.key?(args[2])
            combined = [residual,0,0,0,norm,normalized,qx,eps,0,inverse.to_i]
            @prompt_dispatches << [prompt_kernel('qwen4_combine_norm'),combined.pack('L*').ljust(64,"\0"),4,count]
          else
            @prompt_dispatches << [prompt_kernel('qwen4_norm_prepare'),params.pack('L*').ljust(64,"\0"),groups,count]
          end
          return
        end
        return if kernel == 2 && @stream_prepares.key?(args[7])
      end
      if !@matrix && first.zero? && count >= 64
        # Op 21 and the Q8 packing of its low-rank channels in one dispatch.
        if kernel.zero? && args.first == 21 && (packed = @silu_pack[args[3]])
          down,low = args[1],args[3]
          params = [down,packed,args[4]/32,@strides.fetch(down),@strides.fetch(packed),low,@strides.fetch(low),args[5]]
          @prompt_dispatches << [prompt_kernel('qwen4_silu_quantize_prompt'),params.pack('L*').ljust(64,"\0"),(args[4]/32+7)/8,count]
          return
        end
        return if kernel == 2 && @silu_pack.key?(args[0])
        # Op 28 for every position in parallel, then its state shift.
        if kernel.zero? && args.first == 28 && args[13].zero?
          x,gated,normalized,weight,history,y,width = args[1,7]
          params = [x,gated,normalized,weight,history,y,width,*[x,gated,normalized,y].map { |a| @strides.fetch(a) },count,0]
          shader = prompt_kernel('qwen4_ple_conv_prompt')
          @prompt_dispatches << [shader,params.pack('L*').ljust(64,"\0"),(width+63)/64,count]
          params[-1] = 1
          @prompt_dispatches << [shader,params.pack('L*').ljust(64,"\0"),(width+63)/64,1]
          return
        end
        if kernel == 2 && args[1].zero? && args[3].zero? && args[7].zero? &&
           !@partial_slots.key?(args[0]) && !@partial_slots.key?(args[5])
          x,qx = args[0],args[5]
          params = [x,qx,groups,@strides.fetch(x),@strides.fetch(qx)]
          @prompt_dispatches << [prompt_kernel('qwen4_quantize_prompt'),params.pack('L*').ljust(64,"\0"),(groups+7)/8,count]
          return
        end
      end
      if kernel.zero? && args.first == 25 && count >= 32 && count % 8 == 0 && first.zero?
        params = [*args[1,4],groups]
        wide = count >= 64 && (groups % 8).zero?
        if wide && !@matrix && (groups % 16).zero?
          @prompt_dispatches << [prompt_kernel('qwen4_router16_prompt'),params.pack('L*').ljust(64,"\0"),groups/16,count/8]
          return
        end
        shader = wide ? 'qwen4_router8_prompt' : 'qwen4_router_prompt'
        @prompt_dispatches << [prompt_kernel(shader),params.pack('L*').ljust(64,"\0"),wide ? groups/8 : groups,count/8]
        return
      end
      if kernel.zero? && args.first == 29 && args[13].zero? && first.zero? && count >= 32 && count % 4 == 0
        params = args[1,8]+[count,args[10]]
        @prompt_dispatches << [prompt_kernel('qwen4_pool_prompt'),params.pack('L*').ljust(64,"\0"),count/4,1]
        return
      end
      if kernel.zero? && args.first == 30 && @pool_score_grids.key?(args[3])
        # Select the pools for each window before the next window reuses its scores.
        return
      end
      if kernel.zero? && args.first == 31 && (grid = @pool_score_grids[args[1]])
        scores = args[1]
        slots = @partial_slots.fetch(scores)
        _,score_groups,score_args = grid
        (first...first+count).step(slots) do |start|
          n = [slots,first+count-start].min
          if n >= 32 || (@shared_scratch && @saving_prefix && n.between?(2,8))
            _,query,pooled,_,position,keep = score_args
            params = [query+start*512,pooled,scores,position+start,keep,@strides.fetch(scores),n]
            shader,rows = n < 32 ? ['qwen4_scores_short',8] : @matrix ? ['qwen4_scores_matrix',16] : ['qwen4_scores_rdna2',32]
            @prompt_dispatches << [prompt_kernel(shader),params.pack('L*').ljust(64,"\0"),256,(n+rows-1)/rows]
          else
            super(0,score_groups,score_args,start,n)
          end
          params = [scores,args[2],args[3],args[4],args[5],@strides.fetch(scores),start]
          @prompt_dispatches << [prompt_kernel('qwen4_cutoff_prompt'),params.pack('L*').ljust(64,"\0"),n,1]
        end
        return
      end
      super
    end

    # Rows of pooled indexer scores per scoring window. Each window is scored
    # and then selected before the next one reuses the buffer. RDNA2's FP32
    # scorer needs wider windows than the matrix scorer to amortize its query
    # loads and dispatch. Without matrix cores, qwen4_scores_rdna2 (FP32, 32
    # rows) replaces qwen4_scores_matrix and computes qwen4_scores_prompt's
    # scores bit for bit with an unrolled key loop.
    def score_rows = [@matrix ? 64 : 256, @batch].min

    # Retain each selected position's softmax weight once. Four value sums per
    # channel preserve the scalar tile order while avoiding a 256-channel
    # partial vector for every 16-position tile.
    def schedule_prompt_attention(groups, args, head_groups, merge)
      q, k, v, scratch, last, dim, kvheads, repeats, tiles, selected = args
      return super unless @batch >= 32 && @sparse && dim == 256 && repeats % 8 == 0 && tiles <= 132 && merge.first == 13
      heads = kvheads * repeats
      if repeats == 8
        # RDNA2 has no matrix cores: qwen4_sparse_dot4 reads each selected K/V
        # row once for all eight query heads, and its split form merges
        # 128-position parts through the same qwen4_sparse_matrix_end.
        gated, split, gated_batch, split_batch = @matrix ?
          ['qwen4_sparse_gated','qwen4_sparse_matrix',512,64] :
          ['qwen4_sparse_dot4','qwen4_sparse_dot4_split',256,32]
        if @batch >= gated_batch
          # Independent tokens supply enough work to finish each K/V head in one group.
          params = [q,k,v,merge[3],last,selected,merge[2],heads,kvheads,@strides.fetch(selected)]
          @prompt_dispatches << [prompt_kernel(gated),params.pack('L*').ljust(64,"\0"),[1,kvheads],@batch]
          return
        end
        if @batch >= split_batch
          splits = (tiles+7)/8
          stride = heads*splits*258
          slots = [@batch,@strides.fetch(scratch)*@partial_slots.fetch(scratch)/stride].min
          (0...@batch).step(slots) do |first|
            count = [slots,@batch-first].min
            params = [q,k,v,scratch,last,selected,splits,heads,kvheads,@strides.fetch(selected),stride,first]
            @prompt_dispatches << [prompt_kernel(split),params.pack('L*').ljust(64,"\0"),[splits,kvheads],count]
            final = [scratch,merge[2],merge[3],last,stride,first,heads,splits]
            @prompt_dispatches << [prompt_kernel('qwen4_sparse_matrix_end'),final.pack('L*').ljust(64,"\0"),heads,count]
          end
          return
        end
      end
      factors = heads * tiles * 18
      stride = factors + heads * 4 * 257
      slots = [@batch,@strides.fetch(scratch)*@partial_slots.fetch(scratch)/stride].min
      (0...@batch).step(slots) do |first|
        count = [slots,@batch-first].min
        params = [q,k,scratch,last,selected,tiles,heads,kvheads,repeats,@strides.fetch(selected),stride,first]
        @prompt_dispatches << [prompt_kernel('qwen4_sparse_qk'),params.pack('L*').ljust(64,"\0"),[tiles,heads/8],count]
        params[1] = v
        @prompt_dispatches << [prompt_kernel('qwen4_sparse_value'),params.pack('L*').ljust(64,"\0"),[4,heads/4],count]
        final = [scratch+factors,merge[2],merge[3],stride,first,heads]
        @prompt_dispatches << [prompt_kernel('qwen4_sparse_end'),final.pack('L*').ljust(64,"\0"),heads,count]
      end
    end

    def projection_layout(cols, rows, first, second)
      # One lane consumes 32 columns. Pack several short rows into a wave.
      if cols == 256 && rows % 16 == 0
        first |= 1024
        groups = rows/16
      elsif cols == 512 && rows % 8 == 0
        first |= 512
        groups = rows/8
      else
        return super
      end
      [@variants[[first,second]] ||= KERNELS.size + @variants.size, groups]
    end

    def prompt_operations
      return short_operations if @batch<=8 && !@split_ffn
      return @cache_only_prompt if @cache_only_prompt && !@saving_prefix
      super
    end

    def matrix(name,x)
      y = super
      if @prompt_cache_layer && @layer==@prompt_cache_layer && %w[attn_q indexer.q_proj].include?(name)
        @unused_prompt_queries << y
      end
      y
    end

    def output_projection(x)
      return super unless @use_langfix
      unless @emb == 2048 && @output_size == 248320 && @model.metadata['tokenizer.ggml.pre'] == 'qwen4'
        raise ArgumentError, '--langfix requires the Qwen4 v4 probe dimensions and vocabulary'
      end

      @langfix = File.binread(File.expand_path('../../build/langfix.bin', __dir__))
      penalties_offset = 30*@emb + 30 # D and b precede the class table
      ids_offset = penalties_offset + 18*30 + 4
      raise 'invalid LangFix table size' unless @langfix.bytesize == 4*ids_offset + @output_size
      @langfix_base = reserve(@langfix.bytesize/4)
      scores, bias = alloc(30), alloc(18)
      @reasoning_input = alloc(1)
      record(0, 30, 43, x, @langfix_base, scores, @reasoning_input)
      record(0, 1, 44, scores, @langfix_base + penalties_offset, bias, @reasoning_input)
      fused_projection(x, weight('output.weight'), extra: [@langfix_base + ids_offset, bias])
    end

    # Positions per qwen4_sparse_tiles workgroup. Decode and verification
    # must use the same value: it determines the softmax grouping.
    ATTENTION_SPLIT = Integer(ENV.fetch('CITRON_ATTN_SPLIT','32')) # multiple of 16; 0 disables

    def sparse_tiles?(args)
      _, _, _, _, _, dim, _, repeats = args
      @sparse && dim == 256 && repeats == 8 && ATTENTION_SPLIT.positive? && ATTENTION_SPLIT % 16 == 0
    end

    # The attention dispatch and its op13 merge arguments over splits.
    def sparse_tiles_dispatch(args, merge, strides)
      q, k, v, partial, last, dim, kvheads, repeats, tiles, selection = args
      splits = (tiles*16+ATTENTION_SPLIT-1)/ATTENTION_SPLIT
      params = [q,k,v,partial,last,dim,kvheads,repeats,splits,selection,*strides,ATTENTION_SPLIT]
      merge = merge.dup
      raise 'expected op13 merge' unless merge[0] == 13
      merge[6], merge[7] = splits, ATTENTION_SPLIT
      [prompt_kernel('qwen4_sparse_tiles'),[splits,kvheads],params,merge]
    end

    # Sparse attention and its op13 merge for decode and verification rows.
    def attention(x)
      start = @dispatches.size
      output = super
      overlap_attention_inputs(@dispatches[start..])
      i = @dispatches.index.with_index { |op,k| k >= start && op[0] == 1 }
      tile_op, merge_op = @dispatches[i,2] if i
      if tile_op && sparse_tiles?(tile_op[2])
        q, _, _, partial, last, _, _, _, _, selected = tile_op[2]
        row_unit(tile_op, merge_op) do |stride, rows|
          raise 'unsupported verification attention layout' if rows > 1 && (@partial_slots.fetch(partial) < rows || @strides.fetch(last) != 1)
          kernel, grid, params, merged = sparse_tiles_dispatch(tile_op[2], merge_op[2], [q,partial,selected].map(&stride))
          [[kernel,grid,params],[0,merge_op[1],merged]]
        end
      end
      output
    end

    # Decode runs the attention inputs in three barrier phases instead of
    # eleven: the Q/K/V and indexer projections; the RoPE norms, the value
    # cache write and the indexer key ring; the key cache write next to the
    # pool scores. No op reads another op's output within its phase.
    def overlap_attention_inputs(ops)
      generic = ->(op, code) { op[0] == 0 && op[2][0] == code }
      ropes = ops.select { |op| generic.(op,5) }
      caches = ops.select { |op| generic.(op,41) }
      ring = ops.find { |op| generic.(op,29) }
      return unless ropes.size == 3 && caches.size == 2 && ring
      i = ops.index { |op| op.equal?(ropes.first) }
      q, k, v = ops[i-3,3]
      indexer = ops[i+4,2]
      return unless ops[i,4] == [*ropes.first(2),*caches] && ops[i+6,2] == [ropes.last,ring]
      unjoined = [ropes[0],ropes[1],caches[1],ropes[2],caches[0]]
      decode_move(q, [q,k,v,*indexer,ropes[0],ropes[1],caches[1],ropes[2],ring,caches[0]], unjoined, scope: :both)
    end

    # Verification rows run the attention inputs in decode's phases. With the
    # FFN split they keep the generic order, where these ops read each other.
    prepend(Module.new do
      private def prompt_op(kernel, groups, args, first, count)
        start = @prompt_dispatches.size
        super
        return unless verify_rows? && !@split_ffn && kernel.zero?
        @unjoined_rows ||= decode_moves(rows: true).flat_map { |_,_,unjoined,_| unjoined }.to_h { |op| [op[2].object_id,true] }
        @prompt_dispatches[start..].each { |op| op[4] = :independent } if @unjoined_rows[args.object_id]
      end
    end)

    # In decode and/or verification rows (scope :decode, :rows or :both),
    # `list` (the anchor and later ops) replaces the anchor and the unjoined
    # ops run without a barrier of their own.
    def decode_move(anchor, list, unjoined = [], scope: :decode)
      @decode_moves << [anchor, list, unjoined, scope]
    end

    def decode_moves(rows: false) = @decode_moves.select { |*,scope| scope == :both || scope == (rows ? :rows : :decode) }

    def decode_order(ops, rows: false)
      moves = decode_moves(rows: rows)
      return ops if moves.empty?
      moved = moves.flat_map { |anchor,list,_| list.reject { |op| op.equal?(anchor) } }.to_h { |op| [op.object_id,true] }
      moves = moves.to_h { |anchor,list,_| [anchor.object_id,list] }
      ops.each_with_object([]) do |op,result|
        next if moved[op.object_id]
        result.concat(moves.fetch(op.object_id) { [op] })
      end
    end

    # Consecutive projections of the same input (attention Q/K/V, the
    # indexer's Q/K, recurrent QKV/gate and beta/alpha) only read that input
    # and its Q8 form, which stay live until the last of them. Let all but
    # the last run without a barrier. The block yields [kernel, words].
    def mark_independent_projections(ops)
      return if ENV['CITRON_JOIN_ALL'] == '1'
      shaders = ['tile_prompt',*(2..7).map { |n| "qwen4_verify#{n}" }]
      projection = lambda do |kernel|
        name = @prompt_kernels.key(kernel)&.first
        name ? shaders.include?(name) : @variants.key(kernel) && @variants.key(kernel).first & 256 == 0
      end
      ops.each_cons(2) do |a,b|
        ka,wa = yield(a)
        kb,wb = yield(b)
        next unless projection.call(ka) && projection.call(kb)
        next unless wa[0] == wb[0] && wa[1] == wb[1] && wa[2] != wb[2] && wa[6].zero? && wb[6].zero?
        next if [wb[0],wb[1],wb[6],wb[7]].include?(wa[2])
        a[independent_slot(a)] = :independent
      end
    end

    def independent_slot(op) = op[1].is_a?(String) ? 4 : 3

    # A row unit replaces a run of recorded generic ops (identified by the
    # first and last op objects) in decode and in verification widths 2-8.
    # Its emitter returns [kernel, groups, params, y] for `rows` token rows:
    # groups is x or [x, z], y defaults to one workgroup row per token row,
    # and kernel 0 entries stay generic ops. `stride` gives an operand's
    # per-row stride (zero for one row). Prefill keeps the generic ops.
    RowUnit = Struct.new(:first, :last, :emit, :state, :tails)

    # tails: also used by short prefill tails of up to eight tokens.
    def row_unit(first, last, tails: false, &emit)
      unit = RowUnit.new(first, last, emit, {}, tails)
      @row_units << unit
      unit
    end

    # Row units also define decode arithmetic shared with verification,
    # so they apply even when the FFN stays split for diagnostics.
    def scalar_operations = @split_ffn ? apply_row_units(decode_order(@dispatches), 1) : short_operations(scalar: true)

    def decode_sequence
      ops = scalar_operations
      mark_independent_projections(ops) { |op| [op[0],op[2]] }
      decode_moves.each { |_,_,unjoined,_| unjoined.each { |op| op[3] = :independent } }
      ops
    end

    # Decode, verification rows and short prefill tails run row units: a run
    # of generic ops as fewer dispatches without barriers in between.
    # qwen4_mix_q8, for one, writes the next projection's Q8 input while other
    # workgroups still read the normalized streams, which the generic
    # lifetimes let share memory. Build and mark the decode sequence before
    # placement so that it respects decode's lifetimes too. The prompt
    # schedules, including the short ones, are already among the others.
    def dispatch_schedules
      return super if @row_units.empty?
      @decode_dispatches = decode_sequence
      [@decode_dispatches.map { |op| [op[2],op[3]] },*super]
    end

    # The decode sequence was built with unplaced addresses. Its generic ops
    # are shared with @dispatches and already relocated.
    def place_temporaries
      super
      return unless @decode_dispatches
      generic = @dispatches.to_h { |op| [op.object_id,true] }
      @decode_dispatches.each { |op| op[2].map!(&@resolve) unless generic[op.object_id] }
    end

    def apply_row_units(ops, rows, tails: false)
      return ops if @row_units.empty?
      starts = @row_units.select { |u| !tails || u.tails }.to_h { |u| [u.first.object_id,u] }
      resolve = rows == 1 && @resolve ? @resolve : ->(word) { word }
      stride = rows == 1 ? ->(_) { 0 } : ->(addr) { addr.zero? ? 0 : @strides.fetch(addr) }
      result = []
      i = 0
      while i < ops.size
        unit = starts[ops[i].object_id]
        unless unit
          result << ops[i]
          i += 1
          next
        end
        j = i
        j += 1 until j == ops.size || ops[j].equal?(unit.last)
        raise 'row unit ops were rewritten' if j == ops.size
        unit.emit.call(stride, rows).each do |kernel,groups,params,y|
          params = params.map { |word| resolve.call(word) }.fill(0,params.size...16)
          if rows > 1 && kernel >= KERNELS.size
            # Verification rows: y rows of workgroups (default one per row).
            result << [:direct,nil,[kernel,params.pack('L16'),groups,y || rows]]
          else
            result << [kernel,groups,params]
          end
        end
        i = j+1
      end
      result
    end

    def upload_extra_parameters(arena)
      super
      @select_scratch.each do |address,tiles,_|
        bytes = SELECT_ROWS*select_scratch_words(tiles*256)*4
        arena[address*4,bytes] = "\0"*bytes
      end
      return unless @langfix
      arena[@langfix_base*4, @langfix.bytesize] = @langfix
      arena[@reasoning_input*4, @batch*4] = "\0" * (@batch*4)
    end

    # These prompt widths underfill the 64 x 64 FP16 mixer-down tiles.
    def packed_mixer_width?(width)
      width.between?(128, 768) && (width % 128).zero?
    end

    def schedule_projection(kernel, groups, args)
      if @short_kernels.key?(kernel)
        grid = groups.is_a?(Array) ? groups : [groups,@batch]
        @prompt_dispatches << [kernel,args.pack('L16'),*grid]
        return
      end
      unless groups.is_a?(Array)
        return if (@batch%128).zero? && @prefill_mix.key?(args[2])
        first, second = @variants.key(kernel)
        # Up to 512 output rows give at most 128 workgroups, too few to hide
        # latency when one workgroup covers every row. One token row per
        # workgroup (the decode kernel) has the same per-token sums, and these
        # small weights are re-read from cache.
        if @batch.between?(2,8) && args[9] <= 512
          @prompt_dispatches << [kernel,args.pack('L16'),groups,@batch]
          return
        end
        if [2,4].include?(@batch) || (@saving_prefix && [3,5,6,7].include?(@batch))
          tile = prompt_kernel("qwen4_verify#{@batch}",[first,second])
          @prompt_dispatches << [tile,args.pack('L16'),groups,1]
          return
        end
        return super if (first & LANGFIX_HEAD) != 0
        if packed_mixer_width?(@batch) && (low_q = @mixer_down_q8[args[2]])
          params = [args[1], args[4], low_q, args[2]]
          @prompt_dispatches << [prompt_kernel('qwen4_mixer_down'), params.pack('L*').ljust(64,"\0"), 9, @batch/8]
          return
        end
        # The hyperconnection has 256 low-rank channels and four injection gates.
        if @matrix && (@batch%64).zero? && first==TILES.fetch('Q8_0').first &&
           second.zero? && args[3]==8192 && args[9]==260
          @prompt_dispatches << [prompt_kernel('qwen4_small_wmma'),args.pack('L16'),4,@batch/64]
          tail = args.dup
          tail[10] = 256
          @prompt_dispatches << [prompt_kernel('qwen4_projection_prompt',[first,second]),tail.pack('L16'),1,@batch/16]
          return
        end
        if @matrix && (@batch%128).zero? && (first & 255) == TILES.fetch('Q8_0').first &&
           second.zero? && args[9]>=2048 && (args[9]%128).zero? && (args[3]%64).zero?
          @prompt_dispatches << [prompt_kernel('qwen4_dense_wmma'),args.pack('L16'),args[9]/128,@batch/128]
          return
        end
        if @matrix && (@batch % 128).zero? && second.zero? && BACKBONE_MATRIX_FORMATS.include?(first) &&
           [2048, 4096].include?(args[3]) && args[9] >= 2048 && (args[9] % 128).zero?
          tile = prompt_kernel('qwen4_backbone_wmma', [first, second])
          @prompt_dispatches << [tile, args.pack('L16'), args[9]/128, @batch/128]
          return
        end
        if @batch >= 64 && first == HALF_PLANES && second.zero?
          transpose = prompt_kernel('qwen4_transpose_input')
          address = [args[0]].pack('L').ljust(64,"\0")
          grid = @batch*args[3]/1024
          @prompt_dispatches << [transpose,address,grid,1]
          @prompt_dispatches << [prompt_kernel('qwen4_half_planes_prompt'),args.pack('L16'),args[9]/16,@batch/8]
          @prompt_dispatches << [transpose,address,grid,1]
          return
        end
        if @matrix && @batch >= 64 && (@batch % 64).zero? && second.zero? && args[3] == 2048 && args[9] >= 8192 && (args[9] % 64).zero?
          shader = case first
                   when TILES.fetch('IQ4_XS').first then 'qwen4_iq4_matrix_prompt'
                   when TILES.fetch('Q8_0').first then 'qwen4_q8_matrix_prompt' if @shared_scratch
                   end
          if shader
            @prompt_dispatches << [prompt_kernel(shader),args.pack('L16'),args[9]/64,@batch/64]
            return
          end
        end
        if @batch >= 64 && (first & 255) >= 32 && (second.zero? || second >= 32) && args[9] >= 512
          panel = case args[3]
                  when 256 then [1,2,32] if (first & 1024) != 0
                  when 512 then [1,2,32] if (first & 512) != 0
                  when 2048 then [2,4,64]
                  when 4096 then [4,2,64]
                  end
          if panel
            blocks,rows,tokens = panel
            shader = "qwen4_panel#{blocks}_prompt"
            # Without matrix cores, each lane finishes one reduced output.
            butterfly = BUTTERFLY_PANELS[[args[3], !second.zero?]] unless @matrix
            shader,rows,tokens = butterfly if butterfly && (@batch % butterfly[2]).zero?
            @prompt_dispatches << [prompt_kernel(shader,[first,second]),args.pack('L16'),(groups+rows-1)/rows,@batch/tokens]
            return
          end
        end
        # Without matrix cores the 8192-column hyperconnection projections (260
        # rows) are bound by activation reads. Five rows per lane cluster read
        # each activation block once per 20 rows, with the same sums.
        if !@matrix && @batch >= 64 && (@batch % 16).zero? && (first & 255) >= 32 && (first & 1536).zero? &&
           second.zero? && args[3] == 8192 && args[9] < 512
          projection = prompt_kernel('qwen4_projection5_prompt', [first,second])
          @prompt_dispatches << [projection,args.pack('L16'),(args[9]+19)/20,@batch/16]
          return
        end
        # Wider projections amortize each weight load across 32 prompt positions.
        if @batch >= 64 && (first & 255) >= 32 && second.zero?
          wide = args[3] >= 1024 && args[9] >= 512
          shader = wide ? 'qwen4_projection32_prompt' : 'qwen4_projection_prompt'
          projection = prompt_kernel(shader, [first,second])
          @prompt_dispatches << [projection,args.pack('L16'),(groups+1)/2,@batch/(wide ? 32 : 16)]
          return
        end
        return super
      end
      if @expert_order
        first, second = @variants.key(kernel)
        segmented = @batch >= 512 && groups.first.even? && (first & 255) >= 32 &&
                    args[6].zero? && args[7].zero? &&
                    ((args[3] == 2048 && second >= 32 && (first & 1536).zero?) ||
                     (args[3] == 512 && second.zero? && (first & 1536) == 512))
        order = [args[10],segmented]
        jobs = @batch*args[14]
        segments = (jobs+256*63)/64
        if args[13].zero? || @previous_order != order
          sort = segmented ? [38,args[10],@expert_order,jobs,64,segments] :
                             [37,args[10],@expert_order,jobs,@expert_tile,@ordered_jobs]
          if segmented && !@matrix
            # Op 38 with 1024 threads.
            @prompt_dispatches << [prompt_kernel('qwen4_segment_sort'),sort.drop(1).pack('L*').ljust(64,"\0"),1,1]
          else
            @prompt_dispatches << [0,sort.pack('L*').ljust(64,"\0"),1,1]
          end
          @previous_order = order
        end
        if segmented
          args = args.dup
          args[15] = @expert_order
          if @matrix_expert_formats.include?(first & 255) && (second.zero? || @routed_quant.key?(args[2]))
            args[6] = @routed_quant.fetch(args[2]) unless second.zero?
            projection = prompt_kernel('qwen4_routed_wmma',[first,second])
            @prompt_dispatches << [projection,args.pack('L16'),args[9]/64,segments]
            return
          end
          if !@matrix
            # RDNA2: same arithmetic, cross-lane sums through shared memory.
            # Gate/up covers 4 rows per workgroup, down 32.
            projection = prompt_kernel('qwen4_routed_dot4',[first,second])
            @prompt_dispatches << [projection,args.pack('L16'),args[9]/(second.zero? ? 32 : 4),segments]
            return
          end
          projection = prompt_kernel('qwen4_segment_prompt',[first,second])
          @prompt_dispatches << [projection,args.pack('L16'),groups.first/2,segments]
          return
        end
        shader = @expert_tile == 1 ? 'qwen4_expert_prompt' : "qwen4_expert_tile#{@expert_tile}"
        groups_x = groups.first
        if @expert_tile == 16 && groups_x.even? && (first & 255) >= 32 &&
           (second.zero? || second >= 32) && args[6].zero? && args[7].zero?
          shader = 'qwen4_routed16_prompt'
          groups_x /= 2
        end
        kernel = prompt_kernel(shader,[first,second])
        args = args.dup
        args[15] = @expert_order
        if @expert_tile > 1
          @prompt_dispatches << [kernel,args.pack('L16'),groups_x,@ordered_jobs/@expert_tile]
          return
        end
      end
      @prompt_dispatches << [kernel, args.pack('L16'), groups, @batch]
    end

    def write_attention_cache(vec,blocks,dim)
      return super unless dim == 256 && @capacity > meta('attention.indexer.top_k')
      cache = reserve(@capacity * (blocks/2) * 17)
      @kv_layout << [cache,(blocks/2)*17,1]
      record(0,blocks/2,41,vec,cache,@position,blocks)
      cache
    end

    def attention_selection(x)
      budget = meta('attention.indexer.top_k')
      return super if @capacity <= budget
      width = meta('attention.indexer.key_length')
      heads = meta('attention.indexer.head_count')
      pool = meta('attention.compress_ratios').fetch(@layer)
      raise 'unsupported QSA geometry' unless pool == 4 && width == 128 && heads == 4 && budget % pool == 0
      raise 'expected groups of four query heads per KV head' unless (meta('attention.head_count') / meta('attention.head_count_kv')) % 4 == 0
      @sparse = true
      blocks = (@capacity+pool-1)/pool
      q = matrix('indexer.q_proj', x)
      k = matrix('indexer.k_proj', x)
      query = alloc(width*heads)
      record(0, heads, 5, q, weight('indexer.q_norm.weight').first, query, width, width,
             meta('rope.dimension_count'), @position, @eps, bits(meta('rope.freq_base')), rope_rows)
      pooled = reserve(blocks*width/2)
      @kv_layout << [pooled,width/2,pool]
      ring = state(pool*width)
      record(0, 1, 29, k, ring, pooled, @position, weight('indexer.k_norm.weight').first,
             @eps, meta('rope.dimension_count'), bits(meta('rope.freq_base')), 0, rope_rows)
      key_op = @dispatches.last
      # Verification rows build their rings in parallel (op 45).
      row_unit(key_op, key_op) do |stride, rows|
        args = key_op[2].dup
        args[0], args[9], args[13] = 45, stride.(k), prefix_state(ring) if rows > 1
        [[0, 1, args]]
      end
      slots = score_rows
      scores = alloc(blocks,rows:slots)
      @partial_slots[scores] = slots
      record(0, [(blocks+3)/4,512].min, 30, query, pooled, scores, @position, budget/pool)
      @pool_score_grids[scores] = @dispatches.last
      selected = alloc(budget/pool+1)
      last = alloc(1)
      tiles = (blocks+511)/512
      bins = reserve(tiles*256)
      record(0, tiles, 35, scores, bins, @position, budget/pool)
      tiles256 = (blocks+255)/256
      raise ArgumentError, "context size must be at most #{SELECT_MAX_TILES*256*pool}" if tiles256 > SELECT_MAX_TILES
      ranked = reserve(1+2*tiles256)
      record(0, 1, 31, scores, selected, last, @position, budget/pool, bins, ranked)
      [39,40].each { |op| record(0,tiles256,op,scores,selected,ranked,@position,budget/pool) }
      scratch = reserve(SELECT_ROWS*select_scratch_words(blocks))
      @select_scratch << [scratch,tiles256,@strides.fetch(scores)]
      # Pool selection for decode and verification rows (qwen4_select.comp).
      score_op = @pool_score_grids.fetch(scores)
      cutoff_op = @dispatches[-3]
      score_stride = @strides.fetch(scores)
      row_unit(score_op, @dispatches.last) do |_stride|
        select_dispatches(score_op[2], cutoff_op[2], scratch, tiles256, score_stride)
      end
      [selected,last,budget+pool-1]
    end

    def grouped_norm(x, name)
      y = alloc(input_width)
      record(0, streams, 0, x, weight("#{name}.weight").first, y, @emb, @eps, @emb)
      y
    end

    def mix(x, prefix, head: false)
      # The down projection and stream mixer consume quantized and float
      # versions of the same weighted RMS-normalized residual.
      inverse = alloc(streams)
      if @batch>=64 && @emb==2048 && streams==4 && (previous=@dispatches.last) && previous[0]==0 && previous[2][0]==23 && previous[2][4]==x
        @prefill_combine[x] = true
        @combined_norm[inverse] = previous[2][1,3]
      end
      combine_op = @dispatches.last if prefix == 'hc_ffn' && @dispatches.last&.dig(2,0) == 23 && @dispatches.last[2][4] == x
      record(0, streams, 36, x, inverse, @emb, @eps)
      norm_op = @dispatches.last
      normalized = alloc(input_width)
      blocks = input_width/32
      quantized = @quantized[normalized] = alloc(10*blocks)
      norm = weight("#{prefix}_norm.weight").first
      @stream_prepares[inverse] = [x,norm,normalized,quantized,@eps,streams] if @emb == 2048
      record(2, blocks, x, 0, 0, norm, normalized,
             quantized, 0, inverse, @emb)
      if @emb == 2048 && streams == 4
        # RMS norm of the four streams and Q8 packing, after the attention
        # branch's residual combination on the FFN side (qwen4_norm_scalar).
        combine_args = combine_op&.at(2)
        eps = @eps
        row_unit(combine_op || norm_op, @dispatches.last) do |stride|
          if combine_args
            residual, branch, inject = combine_args[1,3]
            shader = prompt_kernel('qwen4_norm_scalar',[1,0])
          else
            residual = branch = inject = 0
            shader = prompt_kernel('qwen4_norm_scalar')
          end
          params = [x,norm,normalized,quantized,eps,4,residual,branch,inject]
          params += [x,normalized,quantized,residual,branch,inject].map(&stride)
          [[shader,16,params]]
        end
      end
      down_name = head ? "#{prefix}_down" : "#{prefix}_down_inject"
      down = matrix(down_name, normalized)
      rank = meta('hyper_connection.low_rank')
      low = alloc(rank)
      record(0, (rank+63)/64, 21, down, 0, low, rank, streams)
      low_op = @dispatches.last
      up = weight("#{prefix}_up.weight")
      gates = fused_projection(low, up)
      mixed = alloc(@emb)
      record(0, (@emb+63)/64, 22, normalized, gates, mixed, @emb, streams)
      if !head && rank==256 && streams==4 && @emb==2048 && up[1].type=='Q8_0'
        if @batch >= 128
          low_q = @quantized.fetch(low)
          if @matrix
            @prefill_mix[gates] = [up.first,low_q]
          elsif [@strides.fetch(x),@strides.fetch(inverse),@strides.fetch(mixed)] == [input_width,streams,@emb]
            # qwen4_hc_mix_butterfly normalizes the streams itself.
            @prefill_mix[gates] = [up.first,low_q,x,inverse,norm]
            @mix_inverse[inverse] = true
          end
          @silu_pack[low] = low_q if !@matrix && rank%32 == 0
          tensor = weight("#{down_name}.weight")[1]
          if tensor.type == 'Q8_0' && tensor.dims == [8192,260]
            @mixer_down_q8[down] = low_q
            @mixer_low[low] = true
          end
        end
        # SiLU of the low-rank channels, Q8 packing, the up projection and
        # the stream mix (qwen4_mix_q8); it also packs `mixed` when the next
        # projection's quantization follows immediately.
        up_weight = up.first
        unit = row_unit(low_op, @dispatches.last) do |stride|
          qx = unit.state[:qx] || 0
          params = [down,up_weight,normalized,mixed,stride.(down),stride.(normalized),stride.(mixed),qx,stride.(qx)]
          [[prompt_kernel('qwen4_mix_q8'),64,params]]
        end
        @pack_after = [unit,mixed]
      end
      [mixed, view(down,rank)]
    end

    def combine(x, branch, inject)
      y = alloc(input_width)
      record(0, (input_width+63)/64, 23, x, branch, inject, y, @emb, streams)
      y
    end

    def head_input(x) = mix(x, 'output_hc', head: true).first

    def build_layer(x, layer)
      @layer = layer
      start = @dispatches.size
      x = ple(x) if meta('ple.layers').include?(layer)
      mixed, inject = mix(x, 'hc_attn')
      branch = meta('attention.recurrent_layers').fetch(layer) == 1 ? recurrent(mixed) : attention(mixed)
      x = combine(x, branch, inject)
      mixed, inject = mix(x, 'hc_ffn')
      first = @dispatches.size
      output = combine(x, experts(mixed), inject)
      ffn_unit(@dispatches[first], @dispatches.last, layer, mixed, x, inject, output)
      # Multi-token prefill stops before the final prompt token. Only the
      # final layer's state (K/V and the indexer's pooled keys) survives until
      # that token. Verification and scalar decode still compute the logits.
      if @prompt_cache_layer == layer
        prefix = @dispatches.drop(start)
        pool = prefix.index { |kernel,_,args| kernel==0 && args.first==29 }
        if pool
          @cache_only_prompt = @dispatches.take(start) + prefix.take(pool+1).reject do |kernel,_,args|
            (kernel>=KERNELS.size && @unused_prompt_queries.include?(args[2])) ||
              (kernel==0 && args.first==5 && @unused_prompt_queries.include?(args[1]))
          end
        end
      end
      @checkpoints[layer] = output if @keep_checkpoints
      output
    end

    # Target verification widths reuse the fused decode kernels row by row.
    def verify_rows? = @saving_prefix && @batch.between?(2,8)

    def short_operations(scalar: false)
      return apply_row_units(decode_order(@dispatches), 1) if scalar
      return apply_row_units(decode_order(@dispatches, rows: true), @batch) if verify_rows?
      # Short prefill tails: FFN units, and the stream normalization with
      # sixteen tiles per stream.
      apply_row_units(@dispatches, @batch, tails: true).each_with_object([]) do |op,result|
        kernel,_,args = op
        previous = result.last
        if @emb == 2048 && kernel==2 && previous && previous[0]==0 && previous[2][0]==36 &&
           previous[2][1]==args[0] && previous[2][2]==args[7]
          _,streams,norm = result.pop
          params = [args[0],args[3],args[4],args[5],norm[4],streams]
          shader = prompt_kernel('qwen4_norm_decode')
          @short_kernels[shader] = true
          result << [shader,streams*16,params.fill(0,params.size...16)]
        else
          result << op
        end
      end
    end

    # Routed and shared experts with the residual combination, for decode,
    # verification rows and short prefill tails. One row: qwen4_ffn_input,
    # qwen4_ffn_gate, qwen4_ffn_down. Verification rows add per-row router
    # input (qwen4_ffn_verify_input) and, from four rows, decode each expert
    # once for all rows (qwen4_ffn_plan, qwen4_ffn_reuse_gate,
    # qwen4_ffn_verify_down). All layers share one device scratch.
    def ffn_unit(first_op, last_op, layer, input, residual, injection, output)
      return unless @emb == 2048 && meta('expert_used_count') == 8 && meta('expert_count') == 256 && streams == 4
      fetch = ->(name) { weight("ffn_#{name}.weight") }
      gate, up, down, sg, su, sd = %w[gate_exps up_exps down_exps gate_shexp up_shexp down_shexp].map(&fetch)
      return unless gate[1].dims==[@emb,512,256] && up[1].dims==gate[1].dims && down[1].dims==[512,@emb,256]
      return unless sg[1].dims==[@emb,512] && su[1].dims==sg[1].dims && sd[1].dims==[512,@emb]
      return unless gate[1].type==up[1].type && sg[1].type==su[1].type && [sg,sd].all? { |w| tile_formats.key?(w[1].type) }
      gf, df, sgf, sdf = [gate,down,sg,sd].map { |w| tile_formats.fetch(w[1].type).first }
      router, shared_router = fetch.call('gate_inp').first, fetch.call('gate_inp_shexp').first
      injection_stride = @strides.fetch(injection)
      row_unit(first_op, last_op, tails: true) do |_stride, rows|
        @ffn_scratch ||= [257,8,8,10*@emb/32,9*16*10].map { |words| reserve(8*words) }
        logits,ids,routing,input_q,hidden_q = @ffn_scratch
        route = [input,router,shared_router,logits,input_q,@emb]
        gates = [input_q,hidden_q,ids,gate.first,up.first,expert_stride(gate[1]),expert_stride(up[1]),sg.first,su.first,@emb,@table_offset,logits,routing]
        out = [hidden_q,ids,routing,logits+256,down.first,expert_stride(down[1]),sd.first,512,@table_offset,residual,injection,output,@emb,injection_stride]
        verify = @saving_prefix && rows >= 2
        stages = [verify ? [prompt_kernel('qwen4_ffn_verify_input',[0,0]),257+@emb/32,route+[rows],(rows+7)/8] :
                           [prompt_kernel('qwen4_ffn_input'),257+@emb/64,route]]
        if verify && rows >= 4
          stages << [prompt_kernel('qwen4_ffn_plan'),1,[logits,ids,routing,rows],1]
          stages << [prompt_kernel('qwen4_ffn_reuse_gate',[gf,sgf]),16*9,gates]
          stages << [prompt_kernel('qwen4_ffn_verify_down',[df,sdf]),@emb/8,out]
        else
          stages << [prompt_kernel('qwen4_ffn_gate',[gf,sgf]),16*9,gates]
          stages << [prompt_kernel('qwen4_ffn_down',[df,sdf]),@emb/8,out]
        end
        stages
      end
    end

    def recurrent(x)
      width, kh, vh = %w[state_size group_count time_step_rank].map { |k| meta("ssm.#{k}") }
      channels = width * (2*kh+vh)
      qkvz = matrix('attn_qkv_gate', x)
      qkvz_op = @dispatches.last
      beta_alpha = matrix('ssm_beta_alpha', x)
      short = @dispatches[-2].equal?(qkvz_op) ? [@dispatches.last] : []
      # The short beta/alpha projection starts first so as not to trail the long one.
      decode_move(qkvz_op, [*short,qkvz_op], scope: :rows) unless short.empty?
      conv = alloc(channels)
      filter, history = weight('ssm_conv1d.weight').first, state(channels*3)
      record(0, (channels+63)/64, 1, qkvz, filter, history, conv, channels)
      conv_op = @dispatches.last
      core = alloc(width*vh)
      alpha, dt_bias, ssm_a = view(beta_alpha,vh), weight('ssm_dt.bias').first, weight('ssm_a').first
      delta_state = recurrent_state(width*width*vh)
      record(0, width*vh, 2, conv, alpha, beta_alpha, dt_bias, ssm_a, delta_state, core, 0, 0, width, kh, @eps)
      delta_op = @dispatches.last
      if width == 128
        # Convolution and recurrent update. Decode: the QKV/gate projection
        # convolves in its epilogue (op 1's arithmetic), then
        # qwen4_delta_scalar. Verification rows: qwen4_delta_input
        # (convolution, coefficients and history snapshots) and
        # qwen4_verify_delta, which leaves the state unchanged. Both keep
        # their per-row inputs, from which commit applies the accepted rows.
        eps = @eps
        inputs, coefficients = recurrent_inputs(SELECT_ROWS*channels), recurrent_inputs(SELECT_ROWS*4*vh)
        recurrent_commit(inputs, coefficients, delta_state, kh, vh) if inputs
        convolve = conv_projection(qkvz_op, filter, history, conv, channels, short)
        output_gate = nil
        row_unit(conv_op, delta_op) do |stride, rows|
          if rows == 1
            params = delta_op[2].dup
            params[8], params[9], params[13], params[14], params[15] = output_gate if output_gate
            [*([[0, conv_op[1], conv_op[2]]] unless convolve), [prompt_kernel('qwen4_delta_scalar'), vh, params]]
          else
            conv_saved = prefix_state(history)
            input = [qkvz,filter,history,inputs,conv_saved,rows,alpha,beta_alpha,dt_bias,ssm_a,coefficients,
                     kh,vh,eps,stride.(qkvz),stride.(conv_saved)]
            update = [inputs,coefficients,delta_state,core,kh,vh,rows,@position]
            [[prompt_kernel('qwen4_delta_input'),kh+vh*width/256,input,1],
             [prompt_kernel('qwen4_verify_delta'),delta_op[1]/2,update,1]]
          end
        end
      end
      gate = view(qkvz,channels)
      start = @dispatches.size
      normalized = norm(core, 'ssm_norm', width, vh)
      gated = elementwise(24,gate,normalized,width*vh)
      output = matrix('ssm_out',gated)
      norm_op, _, pack_op = @dispatches[start,3]
      if width == 128 && pack_op[0] == 2 && pack_op[2][0] == gated
        # Head RMS norm, sigmoid gate and Q8 packing (qwen4_ssm_gate_q8).
        # Decode: qwen4_delta_scalar's epilogue.
        norm_weight, eps, qx = norm_op[2][2], norm_op[2][5], pack_op[2][5]
        output_gate = [norm_weight, gate, gated, qx, eps]
        row_unit(norm_op, pack_op) do |stride, rows|
          next [] if rows == 1
          params = [core,norm_weight,gate,gated,qx,eps,*[core,gate,gated,qx].map(&stride),128]
          [[prompt_kernel('qwen4_ssm_gate_q8'),vh,params]]
        end
      end
      if @batch>=64 && width==128 && TILES.key?(weight('ssm_out.weight')[1].type)
        @recurrent_pack[normalized] = [gate,@quantized.fetch(gated)]
        @recurrent_gated[gated] = true
      end
      output
    end

    CONV_EPILOGUE = 4096 # specialization bit in tile_matvec
    def conv_projection(op, filter, history, conv, channels, first = [])
      formats = @variants.key(op[0])
      return unless formats && (formats.first & ~255) == 0
      # Kernel ids of variants precede those of prompt kernels.
      raise 'projection variant after prompt kernels' unless @prompt_kernels.empty?
      kernel = @variants[[formats.first|CONV_EPILOGUE,formats.last]] ||= KERNELS.size + @variants.size
      params = op[2].dup
      params[10], params[11], params[12], params[14] = filter, history, conv, channels
      decode_move(op, [*first,[kernel, op[1], params]])
    end

    def ple(x)
      raise 'unsupported PLE convolution geometry' unless meta('ple.conv_kernel') == 4 && meta('ple.ngram_size') == 3
      @ple_input = alloc(@emb)
      key = grouped_norm(matrix('ple_key', @ple_input), 'ple_norm_key')
      query = grouped_norm(x, 'ple_norm_query')
      value = matrix('ple_value', @ple_input)
      # A stream consumes its entire key before writing the gated value.
      gated = key
      record(0, streams, 27, key, query, value, gated, @emb)
      normalized = grouped_norm(gated, 'ple_norm_conv')
      y = alloc(input_width)
      record(0, (input_width+63)/64, 28, x, gated, normalized, weight('ple_conv1d.weight').first,
             state(input_width*9), y, input_width)
      y
    end

    def router_projection(name, x)
      offset, t = weight("#{name}.weight")
      raise 'expected FP32 router' unless t.type == 'F32'
      cols, rows = t.dims
      rows ||= 1
      y = alloc(rows)
      record(0, rows, 25, offset, x, y, cols)
      y
    end

    def expert_stride(tensor)
      Weights.row_size(tensor) * tensor.dims[1] / 4
    end

    def expert_projection(name, x, ids, used, up: nil, per_slot: false)
      offset, t = weight("#{name}.weight")
      cols, rows, count = t.dims
      raise 'invalid expert matrix' unless count == meta('expert_count')
      fmt = tile_formats.fetch(t.type).first
      other, up_fmt, up_stride = 0, 0, 0
      if up
        other, u = weight("#{up}.weight")
        raise 'incompatible expert projections' unless u.dims == t.dims
        up_fmt = tile_formats.fetch(u.type).first
        up_stride = expert_stride(u)
      end
      blocks = cols / 32
      qx = @quantized[x] ||= begin
        n = blocks * (per_slot ? used : 1)
        dest = alloc(n*10)
        record(2, n, x, 0, 0, 0, 0, dest, 0)
        dest
      end
      kernel, groups = projection_layout(cols, rows, fmt|256, up_fmt)
      y = alloc(rows*used)
      record(kernel, [groups,used], x, qx, y, cols, offset, other, 0, 0, @table_offset,
             rows, ids, expert_stride(t), up_stride, per_slot ? 1 : 0, used)
      y
    end

    def experts(x)
      used = meta('expert_used_count')
      ids, routing = alloc(used), alloc(used)
      logits = router_projection('ffn_gate_inp', x)
      record(0, 1, 8, logits, ids, routing, meta('expert_count'), used)
      hidden = expert_projection('ffn_gate_exps', x, ids, used, up: 'ffn_up_exps')
      routed = expert_projection('ffn_down_exps', hidden, ids, used, per_slot: true)
      if @batch>=512 && @emb==2048 && used==8 && meta('expert_count')==256
        gate = @model.tensors.fetch("blk.#{@layer}.ffn_gate_exps.weight")
        up = @model.tensors.fetch("blk.#{@layer}.ffn_up_exps.weight")
        if gate.dims.first(2)==[2048,512] && gate.type==up.type && @matrix_expert_formats.include?(TILES[gate.type]&.first)
          @routed_quant[hidden] = @quantized.fetch(hidden)
        end
      end
      shared_hidden = fused_projection(x, weight('ffn_gate_shexp.weight'), second: weight('ffn_up_shexp.weight'))
      shared = matrix('ffn_down_shexp', shared_hidden)
      coefficient = router_projection('ffn_gate_inp_shexp', x)
      y = alloc(@emb)
      record(0, (@emb+63)/64, 26, routed, routing, shared, y, @emb, used, coefficient)
      y
    end
  end

  # The 21 GB PLE table stays on the host. Fetch only the sixteen rows
  # selected for this position, using the checkpoint's unsigned 64-bit hash.
  class Qwen4Embedding
    def initialize(model)
      @embedding = model.tensors.fetch('token_embd.weight')
      @copies = model.metadata.fetch('qwen4exp.hyper_connection.count')
      shard_path = model.path.sub(/-00001-of-00002\.gguf\z/, '-00002-of-00002.gguf')
      shard = GGUF.new(shard_path)
      raise 'expected second Qwen4 shard' unless shard.metadata['split.no'] == 1
      @table = shard.tensors.fetch('per_layer_token_embd.weight')
      @multipliers, @offsets, @sizes, @per_gram, @eos = %w[layer_multipliers head_offsets head_vocab_sizes heads_per_ngram eos_token_id].map { |k| model.metadata.fetch("qwen4exp.ple.#{k}") }
      depth = @multipliers.size-1
      raise 'invalid PLE hash geometry' unless depth.positive? && @per_gram.positive? &&
        @offsets.size==depth*@per_gram && @sizes.size==@offsets.size && @offsets.zip(@sizes).all? { |off,n| off>=0 && n>0 && off+n<=[@table.dims.last,2**32].min }
      @heads = @sizes.size
      @multipliers,@offsets,@sizes = @multipliers.pack('Q*'),@offsets.pack('L*'),@sizes.pack('L*')
      @history = Array.new(depth, @eos)
      @main = Weights::MappedRows.new(model.path,@embedding)
      @shard = Weights::MappedRows.new(shard_path,@table)
    rescue StandardError
      @main&.close
      raise
    end

    def checkpoint = @history.dup
    def restore(history) = @history.replace(history)

    def next_token(id) = tokens([id])

    def tokens(ids)
      packed,rows = ple_rows(ids)
      [@main.gather_packed(packed,@copies),@shard.gather_packed(rows)]
    end

    # ids occupy slots start...start+ids.size. Image rows (id <|image_pad|>)
    # take their trunk input from the image's embeddings instead of the token
    # table, copied into every residual stream; PLE still hashes the id.
    # Most PLE rows miss the page cache. With defer, the caller runs the
    # returned PLE gather while the device executes the groups before it;
    # prefetched says that prefetch already requested these rows.
    def write_inputs(active,ids,start: 0,media: [],defer: false,prefetched: false)
      packed,rows = ple_rows(ids)
      graph,_,arena = active.first
      # A decode window can touch sixteen unrelated PLE rows per token.
      # Request the trunk input rows, and the PLE rows on a background
      # thread, before waiting for either: the device needs the PLE rows only
      # after the groups before the first PLE layer, which the trunk input
      # starts. A request reads just the row's pages, where a plain page
      # fault would also read ahead.
      window = ids.size <= 8
      if window
        @main.prefetch(packed)
        @shard.prefetch(rows,async:true) unless prefetched
      end
      @main.gather_packed(packed,@copies) { |bytes| arena.pointer(graph.input*4,bytes) }
      write_images(arena,graph.input,start,ids.size,media) unless media.empty?
      ple = lambda do
        Weights.prefetch_wait if window && !prefetched
        Compute.trace_mark(25) if Compute::TRACE
        active.each do |g,_,dst|
          @shard.gather_packed(rows,prefetch:!prefetched && !window) { |bytes| dst.pointer(g.ple_input*4,bytes) } if g.ple_input
        end
        Compute.trace_mark(26) if Compute::TRACE
      end
      return ple if defer
      ple.call
      nil
    end

    # Request the PLE rows of the inputs after the written ones, which only
    # the history of written inputs selects.
    def prefetch(ids)
      @shard.prefetch(ple_rows(ids,advance:false).last) unless ids.empty?
    end

    def write_images(arena,input,start,count,media)
      width = @embedding.dims.first*4
      stride = width*@copies
      stop = start+count
      media.each do |m|
        first,last = [m.slot,start].max,[m.slot+m.rows,stop].min
        next if first >= last
        data = m.embeddings
        raise ArgumentError, "image at slot #{m.slot} has no embeddings" unless data
        raise ArgumentError, "image at slot #{m.slot} has the wrong embedding size" unless data.bytesize == m.rows*width
        rows = String.new(capacity: (last-first)*stride, encoding: Encoding::BINARY)
        (first-m.slot...last-m.slot).each { |i| rows << data.byteslice(i*width,width)*@copies }
        arena[input*4+(first-start)*stride,rows.bytesize] = rows
      end
    end
    private :write_images

    def ple_rows(ids,advance: true)
      raise RangeError, 'invalid token ID' unless ids.all? { |id| id.between?(0,@embedding.dims.last-1) }
      packed = ids.pack('L*')
      history = @history.pack('L*')
      rows = "\0" * (ids.size*@heads*4)
      Weights.ple_rows(packed,ids.size,history,@history.size,@multipliers,@offsets,@sizes,@per_gram,@eos,rows)
      @history.replace(history.unpack('L*')) if advance
      [packed,rows]
    end
    private :ple_rows

    def advance_history(id)
      @history.unshift(id).pop
      @history.fill(@eos) if id == @eos
    end

    def close
      @main.close
      @shard.close
    end
  end
end
