require 'fiddle'
require_relative 'compute'
require_relative 'gguf'
require_relative 'weights'

module Citron
  # GPU vision encoder for the Qwen4 mmproj (qwen3vl_merger): 27 ViT blocks of
  # width 1152 (16 heads of 72), then the 2x2 merger to 2048. It runs on the
  # text model's Vulkan device with almost no VRAM of its own:
  #
  # - All weights (861 MiB, raw BF16 plus a few fp32 tensors) stay in the
  #   context's host arena, which is host-visible system memory. Each layer's
  #   29 MiB is copied by DMA into one device slot just before it runs.
  # - Activations and the weight slot live in the shared prefill workspace,
  #   which is idle between text schedules (every Citron submission waits for
  #   the queue). Only a standalone context (no parent) allocates its own;
  #   a parent without a workspace is refused (see VisionGPU.usable?).
  # - The residual stream, LayerNorm statistics, GEMM accumulation, attention
  #   and softmax are fp32. The attention is tiled (online softmax), so the
  #   N x N scores never exist.
  #
  # Input (#encode_pixels): the resized, normalized image as little-endian
  # f32 [3][H'][W'] (planar RGB: channel, then row, then column; H' = 32*ny,
  # W' = 32*nx; value = (u8/255 - 0.5)/0.5), i.e. llama.cpp's inp_raw and
  # exactly what Citron::Vision#preprocess returns. Output: [nx*ny][2048]
  # little-endian f32 rows in raster order, the same format as
  # Citron::Vision#encode's embeddings.
  #
  # The encoder submits to the same queue as the text graphs and returns only
  # after vkQueueWaitIdle, holding the GVL throughout. Never call it while a
  # text submission of the same device is being prepared on another thread;
  # the server already serializes requests.
  class VisionGPU
    class CapacityError < StandardError; end

    WIDTH, HEADS, HEAD, FFN, LAYERS, OUT = 1152, 16, 72, 4304, 27, 2048
    MERGED = 4 * WIDTH
    GRID = 48
    EPS = 1e-6
    ALIGN = 256

    # GEMM flags (vit_gemm.comp spec constant 0).
    BIAS, GELU, RESIDUAL, LN_A, F32_W, MIMIC = 0, 1, 2, 4, 8, 16
    STATS, ROPE, POSITION, PATCHES = 0, 1, 2, 3

    # One copy per layer: these tensors, in this order, 16-byte aligned.
    # (Splitting it so half a layer streams while the other half computes
    # measured no gain at 768x768 or 1472x1472, so it stays one copy.)
    LAYER_TENSORS = %w[attn_qkv.weight attn_out.weight ffn_up.weight ffn_down.weight attn_qkv.bias attn_out.bias
                       ffn_up.bias ffn_down.bias ln1.weight ln1.bias ln2.weight ln2.bias].freeze
    MERGER_TENSORS = %w[mm.0.weight mm.2.weight mm.0.bias mm.2.bias v.post_ln.weight v.post_ln.bias].freeze
    SHAPES = {
      'attn_qkv.weight' => [[WIDTH, 3*WIDTH], 'BF16'], 'attn_out.weight' => [[WIDTH, WIDTH], 'BF16'],
      'ffn_up.weight' => [[WIDTH, FFN], 'BF16'], 'ffn_down.weight' => [[FFN, WIDTH], 'BF16'],
      'attn_qkv.bias' => [[3*WIDTH], 'F32'], 'attn_out.bias' => [[WIDTH], 'F32'], 'ffn_up.bias' => [[FFN], 'F32'],
      'ffn_down.bias' => [[WIDTH], 'F32'], 'ln1.weight' => [[WIDTH], 'F32'], 'ln1.bias' => [[WIDTH], 'F32'],
      'ln2.weight' => [[WIDTH], 'F32'], 'ln2.bias' => [[WIDTH], 'F32'],
      'mm.0.weight' => [[MERGED, MERGED], 'BF16'], 'mm.2.weight' => [[MERGED, OUT], 'BF16'],
      'mm.0.bias' => [[MERGED], 'F32'], 'mm.2.bias' => [[OUT], 'F32'],
      'v.post_ln.weight' => [[WIDTH], 'F32'], 'v.post_ln.bias' => [[WIDTH], 'F32'],
      'v.patch_embd.weight' => [[16, 16, 3, WIDTH], 'F32'], 'v.patch_embd.weight.1' => [[16, 16, 3, WIDTH], 'F32'],
      'v.patch_embd.bias' => [[WIDTH], 'F32'], 'v.position_embd.weight' => [[WIDTH, GRID*GRID], 'F32']
    }.freeze

    Plan = Struct.new(:n, :heads, :chunk, :x, :attn, :stats, :rope, :slot, :qkv, :ffn, :pixels, :im2col,
                      :patch, :xcoord, :ycoord, :merger, :merger_hidden, :output, :bytes, keyword_init: true)

    LIBM = Fiddle.dlopen(nil)
    FLOAT = Fiddle::TYPE_FLOAT
    COSF, SINF, POWF = %w[cosf sinf powf].map do |name|
      Fiddle::Function.new(LIBM[name], name == 'powf' ? [FLOAT, FLOAT] : [FLOAT], FLOAT)
    end

    def self.f32(x) = [x].pack('e').unpack1('e')

    # Weight streaming needs one layer slot plus the fp32 residual, the
    # attention output and at least one head of q/k/v for every patch.
    def self.layer_bytes = LAYER_TENSORS.sum { |name| tensor_bytes(name) }
    def self.merger_bytes = MERGER_TENSORS.sum { |name| tensor_bytes(name) }

    def self.tensor_bytes(name)
      dims, type = SHAPES.fetch(name)
      (dims.reduce(:*) * (type == 'BF16' ? 2 : 4) + 15) / 16 * 16
    end

    attr_reader :workspace_bytes, :last_seconds

    # parent: a context of the text graph that owns the shared prefill
    # workspace (any group of it), with workspace_bytes equal to that
    # workspace's size; a parent without a workspace, or with one of another
    # size, makes context creation fail. Without a parent, a standalone
    # device and a dedicated workspace of workspace_bytes are created.
    # max_tokens bounds the merged tokens per image (llama.cpp's default cap
    # is 2116). mimic reproduces ggml-cpu's roundings (BF16 activations into
    # BF16 matmuls, the fp16 GELU table, fp16 patches) for verification
    # against its dumps.
    def initialize(mmproj_path, parent: nil, workspace_bytes:, gpu_index: nil, max_tokens: 2116, mimic: false,
                   profile: !!ENV['CITRON_PROFILE_VISION'], tap_bytes: 0, lifetime: nil)
      @mutex = Mutex.new
      @mimic = mimic
      @max_tokens = max_tokens
      @workspace_bytes = workspace_bytes
      @model = GGUF.new(mmproj_path)
      validate_model
      layout_host(tap_bytes)
      shader = ->(name) { File.binread(File.expand_path("../../build/#{name}.spv", __dir__)) }
      @ctx = Compute.create(@host_bytes, shader.('vit_ops'), parent, profile ? 1 : 0, 0, 0, workspace_bytes, gpu_index)
      lifetime&.defer { close }
      @arena = Compute.mapped(@ctx)
      @kernels = {}
      add = lambda do |name, flags|
        code = shader.(name)
        values = flags ? [flags].pack('L') : ''
        Compute.check(Compute.add_wave32_variant(@ctx, code, code.bytesize, flags ? 1 : 0, values))
        @kernels[[name, flags]] = @kernels.size + 1
      end
      [STATS, ROPE, POSITION, PATCHES].each { |op| add.('vit_ops', op) }
      add.('vit_attention', nil)
      mimic_bit = mimic ? MIMIC : 0
      [F32_W, LN_A, RESIDUAL, LN_A | GELU, BIAS].each { |flags| add.('vit_gemm', flags | mimic_bit) }
      load_weights
      @recorded = nil
    end

    def close
      Compute.free(@ctx) if @ctx
      @ctx = @arena = nil
    end

    # Device bytes needed for an image of n patches with the given number of
    # heads per attention pass (1..16), or nil if no head split fits.
    def self.plan(n, workspace_bytes, rope_positions: 2*n)
      align = ->(bytes) { (bytes + ALIGN - 1) / ALIGN * ALIGN }
      at = 0
      take = lambda do |bytes|
        offset = at
        at += align.(bytes)
        offset
      end
      x = take.(4*WIDTH*n)
      attn = take.(4*WIDTH*n)
      stats = take.(8*n)
      rope = take.(rope_positions*18*8)
      slot = take.(layer_bytes)
      free = workspace_bytes - at
      heads = [16, 8, 4, 2, 1].find { |h| align.(12*HEAD*h*n) <= free }
      raise CapacityError, "an image of #{n} patches needs more than the #{workspace_bytes} byte vision workspace" unless heads
      qkv = at
      hidden_row = 4*FFN
      chunk = [n, free / hidden_row / 128 * 128].min
      raise CapacityError, "no room for the FFN chunk of #{n} patches" if chunk < [n, 128].min
      peak = qkv + [align.(12*HEAD*heads*n), align.(hidden_row*chunk)].max
      # The patch stage runs before anything but x is live (the rope table is
      # copied after it), so its scratch starts at the attention region.
      pixels = attn
      im2col = pixels + align.(3072*n)
      patch = im2col + align.(3072*n)
      xcoord = patch + align.(PATCH_BLOCK_BYTES)
      ycoord = xcoord + align.(rope_positions*12)
      peak = [peak, ycoord + align.(rope_positions*12)].max
      # The merger reads x, writes the 4608-wide hidden state over attn,
      # streams its weights over the slot and q/k/v, and writes its output over x.
      merger = slot
      peak = [peak, merger + merger_bytes].max
      raise CapacityError, "an image of #{n} patches needs #{peak} bytes of vision workspace, #{workspace_bytes} available" if peak > workspace_bytes
      Plan.new(n:, heads:, chunk:, x:, attn:, stats:, rope:, slot:, qkv:, ffn: qkv, pixels:, im2col:, patch:,
               xcoord:, ycoord:, merger:, merger_hidden: attn, output: x, bytes: peak)
    end

    PATCH_BLOCK_BYTES = 4*(16*16*3*WIDTH + WIDTH + GRID*GRID*WIDTH)

    # Whether the GPU encoder can serve every image up to max_tokens merged
    # tokens inside a shared prefill workspace of workspace_bytes (nil when
    # the text graph has none: prefill batch below 1024, or looped mode). It
    # never allocates VRAM of its own next to a text graph, so it adds 0
    # bytes to Fit; when this is false, encode on the CPU (Citron::Vision).
    # A dedicated 64 MiB scratch would not help: the merger weights alone
    # stream 61 MiB. The longest side of max_tokens is max_tokens.
    def self.usable?(workspace_bytes, max_tokens: 2116)
      return false unless workspace_bytes&.positive?
      plan(4*max_tokens, workspace_bytes, rope_positions: 2*max_tokens)
      true
    rescue CapacityError
      false
    end

    def fits?(nx, ny) = VisionGPU.fits?(nx, ny, @workspace_bytes, max_tokens: @max_tokens)

    # Whether an nx x ny merged grid fits a workspace of workspace_bytes. A
    # pure function of its arguments, so the encoder choice it drives is
    # deterministic per image and configuration.
    def self.fits?(nx, ny, workspace_bytes, max_tokens: 2116)
      return false unless workspace_bytes&.positive? && nx*ny <= max_tokens
      plan(4*nx*ny, workspace_bytes, rope_positions: 2*[nx, ny].max)
      true
    rescue CapacityError
      false
    end

    # pixels: f32 [3][32*ny][32*nx], as Citron::Vision#preprocess returns
    # them (see the class comment). Returns the
    # [nx*ny][2048] f32 embeddings as a binary String.
    def encode_pixels(pixels, nx, ny, taps: nil)
      raise ArgumentError, 'grid must be at least 1x1' unless nx.positive? && ny.positive?
      raise ArgumentError, "image has #{nx*ny} tokens, at most #{@max_tokens}" if nx*ny > @max_tokens
      expected = 32*nx * 32*ny * 3 * 4
      raise ArgumentError, "expected #{expected} bytes of f32 pixels, got #{pixels.bytesize}" unless pixels.bytesize == expected
      @mutex.synchronize do
        raise IOError, 'vision encoder is closed' unless @ctx
        key = [nx, ny, taps]
        unless @recorded == key
          @recorded = nil
          Compute.check(Compute.restart(@ctx)) if @recorded_once
          @recorded_once = true
          @plan = record(nx, ny, taps)
          @recorded = key
        end
        @arena[@pixels_host, pixels.bytesize] = pixels
        write_tables(nx, ny)
        start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        Compute.check(Compute.run(@ctx))
        @last_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - start
        rows = nx * ny
        result = @arena[@output_host, rows*OUT*4]
        if taps
          @taps = @tap_list.to_h { |name, offset, bytes| [name, @arena[@taps_host + offset, bytes]] }
        end
        result
      end
    end

    attr_reader :taps, :plan

    # Per-kernel GPU milliseconds of the last run (needs profile: true).
    def gpu_times
      return {} unless @labels
      buf = "\0" * (8 * @labels.size)
      count = Compute.last_times(@ctx, buf, @labels.size)
      sums = Hash.new(0.0)
      buf.unpack('d*').first(count).each_with_index { |ms, i| sums[@labels[i]] += ms }
      sums
    end

    private

    def validate_model
      meta = @model.metadata
      expected = {
        'clip.projector_type' => 'qwen3vl_merger', 'clip.vision.embedding_length' => WIDTH,
        'clip.vision.block_count' => LAYERS, 'clip.vision.attention.head_count' => HEADS,
        'clip.vision.feed_forward_length' => FFN, 'clip.vision.patch_size' => 16,
        'clip.vision.spatial_merge_size' => 2, 'clip.vision.projection_dim' => OUT
      }
      expected.each do |key, value|
        raise ArgumentError, "mmproj #{key} is #{meta[key].inspect}, expected #{value.inspect}" unless meta[key] == value
      end
      eps = meta['clip.vision.attention.layer_norm_epsilon']
      raise ArgumentError, "unexpected LayerNorm epsilon #{eps}" unless eps && (eps - EPS).abs < 1e-12
      @eps_bits = [eps].pack('e').unpack1('L')
      names = SHAPES.keys.reject { |name| LAYER_TENSORS.include?(name) } +
              (0...LAYERS).flat_map { |i| LAYER_TENSORS.map { |name| "v.blk.#{i}.#{name}" } }
      names.each do |name|
        t = @model.tensors.fetch(name) { raise ArgumentError, "mmproj lacks #{name}" }
        dims, type = SHAPES.fetch(name.sub(/\Av\.blk\.\d+\./, ''))
        raise ArgumentError, "#{name} is #{t.type} #{t.dims.inspect}" unless t.dims == dims && t.type == type
      end
      deep = @model.tensors.keys.grep(/deepstack/)
      raise ArgumentError, 'deepstack mmproj files are not supported' unless deep.empty?
    end

    def layout_host(tap_bytes)
      at = 0
      take = lambda do |bytes|
        offset = at
        at += (bytes + ALIGN - 1) / ALIGN * ALIGN
        offset
      end
      @patch_host = take.(PATCH_BLOCK_BYTES)
      @merger_host = take.(VisionGPU.merger_bytes)
      @layer_host = Array.new(LAYERS) { take.(VisionGPU.layer_bytes) }
      positions = 2*@max_tokens
      @pixels_host = take.(@max_tokens*1024*12)
      @rope_host = take.(positions*18*8)
      @xcoord_host = take.(positions*12)
      @ycoord_host = take.(positions*12)
      @output_host = take.(@max_tokens*OUT*4)
      @taps_host = take.(tap_bytes)
      @tap_bytes = tap_bytes
      @host_bytes = at
    end

    def load_weights
      File.open(@model.path, 'rb') do |io|
        read = lambda do |name|
          t = @model.tensors.fetch(name)
          io.seek(t.offset)
          Weights.read_exact(io, VisionGPU.tensor_bytes(name.sub(/\Av\.blk\.\d+\./, '')))
        end
        copy_block = lambda do |base, names, prefix|
          offset = base
          names.each do |name|
            data = read.(prefix + name)
            @arena[offset, data.bytesize] = data
            offset += data.bytesize
          end
        end
        LAYERS.times { |i| copy_block.(@layer_host[i], LAYER_TENSORS, "v.blk.#{i}.") }
        copy_block.(@merger_host, MERGER_TENSORS, '')
        # Conv3d over a duplicated frame equals one conv2d with W0 + W1 (fp32 sum).
        w0 = read.('v.patch_embd.weight').unpack('e*')
        w1 = read.('v.patch_embd.weight.1').unpack('e*')
        w0.each_index { |i| w0[i] += w1[i] }
        summed = w0.pack('e*')
        @arena[@patch_host, summed.bytesize] = summed
        bias = read.('v.patch_embd.bias')
        @arena[@patch_host + summed.bytesize, bias.bytesize] = bias
        table = read.('v.position_embd.weight')
        @arena[@patch_host + summed.bytesize + bias.bytesize, table.bytesize] = table
      end
    end

    # ggml_mrope_cache_init (VISION): theta starts at the position and is
    # multiplied by theta_scale = powf(10000, -2/36) once per pair, in fp32;
    # cos and sin come from libm's cosf and sinf, as in ggml-cpu.
    def rope_table(positions)
      @rope_rows ||= []
      @theta_scale ||= POWF.call(10000.0, VisionGPU.f32(-2.0/36))
      while @rope_rows.size < positions
        theta = VisionGPU.f32(@rope_rows.size.to_f)
        row = []
        18.times do
          row << COSF.call(theta) << SINF.call(theta)
          theta = VisionGPU.f32(theta * @theta_scale)
        end
        @rope_rows << row.pack('e*')
      end
      @rope_rows.first(positions).join
    end

    # ggml_compute_forward_upscale_f32, bilinear with align corners, for one axis.
    def coordinates(size)
      return (0...size).map { |i| [i, [i+1, GRID-1].min, 0.0] } if size == GRID
      scale = VisionGPU.f32(VisionGPU.f32(size-1) / (GRID-1))
      (0...size).map do |i|
        x = VisionGPU.f32(i.to_f / scale)
        x0 = x.floor
        x1 = (x0+1).clamp(0, GRID-1)
        x0 = x0.clamp(0, GRID-1)
        d = VisionGPU.f32(x - x0).clamp(0.0, 1.0)
        [x0, x1, d]
      end
    end

    def write_tables(nx, ny)
      gw, gh = 2*nx, 2*ny
      positions = [gw, gh].max
      rope = rope_table(positions)
      @arena[@rope_host, rope.bytesize] = rope
      [[@xcoord_host, gw], [@ycoord_host, gh]].each do |host, size|
        data = coordinates(size).map { |x0, x1, d| [x0, x1, d].pack('L<L<e') }.join
        @arena[host, data.bytesize] = data
      end
    end

    WORKSPACE = 1 << 32

    def copy(host, device, bytes, flags = 0)
      Compute.copy_host(@ctx, host, WORKSPACE | device, bytes, flags)
    end

    def dispatch(label, kernel, groups_x, groups_y, *args)
      raise ArgumentError, 'too many push constants' if args.size > 16
      @labels << label
      Compute.record_grid(@ctx, kernel, args.pack('L*').ljust(64, "\0"), groups_x, groups_y, 1)
    end

    def ops(label, op, *args)
      groups = op == STATS ? (args[3] + 3) / 4 : 1024
      dispatch(label, @kernels.fetch(['vit_ops', op]), groups, 1, *args)
    end

    def gemm(label, flags, a:, w:, bias:, c:, n:, m:, k:, lda:, ldc:, span: 0, base: 0, pitch: 0,
             stats: 0, lnw: 0, lnb: 0, lnd: WIDTH)
      kernel = @kernels.fetch(['vit_gemm', flags | (@mimic ? MIMIC : 0)])
      raise ArgumentError, 'GEMM depth must be a multiple of 16' unless k % 16 == 0
      dispatch(label, kernel, (m + 127) / 128, (n + 127) / 128,
               a/4, w/4, bias/4, c/4, n, m, k, lda, ldc, span, base, stats/4, lnw/4, lnb/4, lnd, pitch)
    end

    # Device byte offsets of tensors inside a streamed block.
    def block_offsets(base, names)
      offset = base
      names.to_h do |name|
        entry = [name, offset]
        offset += VisionGPU.tensor_bytes(name)
        entry
      end
    end

    def tap(name, device, bytes)
      return unless @tap_list
      offset = @tap_list.sum { |_, _, b| (b + ALIGN - 1) / ALIGN * ALIGN }
      raise RangeError, "taps exceed #{@tap_bytes} bytes" if offset + bytes > @tap_bytes
      copy(@taps_host + offset, device, bytes, Compute::COPY_TO_HOST)
      @tap_list << [name, offset, bytes]
    end

    def record(nx, ny, taps)
      gw, gh = 2*nx, 2*ny
      n = gw * gh
      positions = [gw, gh].max
      plan = VisionGPU.plan(n, @workspace_bytes, rope_positions: positions)
      @labels = []
      @tap_list = taps ? [] : nil
      wanted = ->(name) { taps&.include?(name) }

      # Patch embedding: pixels -> im2col -> one fp32 GEMM with W0 + W1, then
      # the bias and the interpolated learned position embedding.
      copy(@patch_host, plan.patch, PATCH_BLOCK_BYTES)
      copy(@pixels_host, plan.pixels, n*3072)
      copy(@xcoord_host, plan.xcoord, gw*12)
      copy(@ycoord_host, plan.ycoord, gh*12)
      ops('patches', PATCHES, plan.pixels/4, plan.im2col/4, 32*ny, n, 32*nx, @mimic ? 1 : 0, gw)
      patch_bias = plan.patch + 4*16*16*3*WIDTH
      table = patch_bias + 4*WIDTH
      gemm('patch_gemm', F32_W, a: plan.im2col, w: plan.patch, bias: patch_bias, c: plan.x, n: n, m: WIDTH, k: 768,
           lda: 768, ldc: WIDTH)
      tap('patch_bias', plan.x, 4*WIDTH*n) if wanted.('patch_bias')
      ops('position', POSITION, plan.x/4, table/4, plan.xcoord/4, n, 0, plan.ycoord/4, gw)
      tap('inp_pos_emb', plan.x, 4*WIDTH*n) if wanted.('inp_pos_emb')
      copy(@rope_host, plan.rope, positions*18*8)

      heads = plan.heads
      span = heads * HEAD
      scale = [VisionGPU.f32(1.0 / Math.sqrt(HEAD))].pack('e').unpack1('L')
      w = block_offsets(plan.slot, LAYER_TENSORS)
      LAYERS.times do |layer|
        copy(@layer_host[layer], plan.slot, VisionGPU.layer_bytes)
        ops('ln_stats', STATS, plan.x/4, plan.stats/4, 0, n, WIDTH, @eps_bits)
        (HEADS / heads).times do |group|
          gemm('qkv', LN_A, a: plan.x, w: w['attn_qkv.weight'], bias: w['attn_qkv.bias'], c: plan.qkv, n: n,
               m: 3*span, k: WIDTH, lda: WIDTH, ldc: 3*span, span: span, base: group*span, pitch: WIDTH,
               stats: plan.stats, lnw: w['ln1.weight'], lnb: w['ln1.bias'])
          ops('rope', ROPE, plan.qkv/4, plan.rope/4, 0, n, span, heads, gw)
          if layer.zero? && group.zero? && wanted.('Qcur_rope-0')
            raise ArgumentError, 'the Qcur_rope-0 tap needs all heads in one pass' unless heads == HEADS
            n.times { |i| tap("Qcur_rope-0.#{i}", plan.qkv + 4*3*span*i, 4*WIDTH) }
          end
          dispatch('attention', @kernels.fetch(['vit_attention', nil]), (n + 127) / 128, heads,
                   plan.qkv/4, plan.attn/4, n, span, WIDTH, group*span, scale)
        end
        tap("x_before_out-#{layer}", plan.x, 4*WIDTH*n) if wanted.("attn_out-#{layer}")
        gemm('attn_out', RESIDUAL, a: plan.attn, w: w['attn_out.weight'], bias: w['attn_out.bias'], c: plan.x, n: n,
             m: WIDTH, k: WIDTH, lda: WIDTH, ldc: WIDTH)
        tap("x_after_out-#{layer}", plan.x, 4*WIDTH*n) if wanted.("attn_out-#{layer}")
        ops('ln_stats', STATS, plan.x/4, plan.stats/4, 0, n, WIDTH, @eps_bits)
        (0...n).step(plan.chunk) do |first|
          rows = [plan.chunk, n - first].min
          gemm('ffn_up', LN_A | GELU, a: plan.x + 4*WIDTH*first, w: w['ffn_up.weight'], bias: w['ffn_up.bias'],
               c: plan.ffn, n: rows, m: FFN, k: WIDTH, lda: WIDTH, ldc: FFN, stats: plan.stats + 8*first,
               lnw: w['ln2.weight'], lnb: w['ln2.bias'])
          gemm('ffn_down', RESIDUAL, a: plan.ffn, w: w['ffn_down.weight'], bias: w['ffn_down.bias'],
               c: plan.x + 4*WIDTH*first, n: rows, m: WIDTH, k: FFN, lda: FFN, ldc: WIDTH)
        end
        tap("layer_out-#{layer}", plan.x, 4*WIDTH*n) if wanted.("layer_out-#{layer}")
      end

      # Merger: post_ln per patch, four patches of a 2x2 block side by side
      # (a 4608-wide row), mm.0 + tanh GELU, mm.2.
      tokens = n / 4
      m = block_offsets(plan.merger, MERGER_TENSORS)
      copy(@merger_host, plan.merger, VisionGPU.merger_bytes)
      ops('ln_stats', STATS, plan.x/4, plan.stats/4, 0, n, WIDTH, @eps_bits)
      gemm('mm0', LN_A | GELU, a: plan.x, w: m['mm.0.weight'], bias: m['mm.0.bias'], c: plan.merger_hidden, n: tokens,
           m: MERGED, k: MERGED, lda: MERGED, ldc: MERGED, stats: plan.stats, lnw: m['v.post_ln.weight'],
           lnb: m['v.post_ln.bias'])
      gemm('mm2', BIAS, a: plan.merger_hidden, w: m['mm.2.weight'], bias: m['mm.2.bias'], c: plan.output, n: tokens,
           m: OUT, k: MERGED, lda: MERGED, ldc: OUT)
      copy(@output_host, plan.output, tokens*OUT*4, Compute::COPY_TO_HOST)
      Compute.check(Compute.finish(@ctx))
      plan
    end
  end
end
