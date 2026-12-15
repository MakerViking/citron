require_relative 'images'
require_relative 'media'

module Citron
  # The image encoder the server and the CLI use: #layout(bytes) -> [nx, ny]
  # and #encode(bytes) -> Citron::Media, the interface Images and Chat expect.
  #
  # Backends:
  # - GPU (Citron::VisionGPU) on the text model's device, borrowing the shared
  #   prefill workspace of the CURRENT target graph. #attach binds it to a
  #   graph (call it whenever the graph is built: each build is a new
  #   VkDevice) and #detach closes it before that graph goes away. The
  #   VisionGPU itself (0.94 GB of pinned host memory for the weights) is
  #   created at the first GPU encode after an attach, so a text-only process
  #   never pays for it.
  # - CPU (Citron::Vision, libmtmd; bit-exact with llama.cpp). It is always
  #   loaded (about 0.9 GB of RAM): the GPU path needs its preprocessing too
  #   (Vision#preprocess is mtmd's own resize and normalization), so it cannot
  #   be loaded lazily for the fallback alone.
  #
  # Selection (#backend) is a pure function of the grid and the attached
  # workspace: GPU when a workspace is attached, VisionGPU.usable? says it can
  # serve every image up to the token cap, and VisionGPU.fits?(nx, ny);
  # otherwise CPU. The two backends agree only within tolerance, so callers
  # that cache encoder output (the embedding LRU, the prompt cache) must key
  # on #backend as well as on the image. If the GPU encoder fails at run time,
  # the image falls back to the CPU and the GPU stays off until the next
  # attach (a graph rebuild). Rows labelled with the old GPU name may then
  # hold CPU output (the images of the failing request), so the next GPU
  # attachment gets a new name ('gpu:<bytes>~<failures>'): a backend name
  # never stands for two different encoders' rows.
  #
  # GPU encodes are allowed only inside #window, which the caller opens after
  # the target graph is idle and before a prefill starts; the encoder also
  # asks the attached graph's idle check. A GPU encode anywhere else raises.
  class ImageEncoder
    attr_reader :path, :last_backend, :last_seconds

    def initialize(mmproj_path, model, gpu: ENV['CITRON_VISION_GPU'] != '0')
      @path = mmproj_path
      @cpu = Images.open_vision(mmproj_path, model)
      @gpu_wanted = @gpu_allowed = gpu
      @failures = 0
      @gpu = nil
      @workspace_bytes = nil
      @window = false
    end

    def layout(bytes) = @cpu.layout(bytes)

    # Identity of the projector file for cache keys (see Images.identity).
    def identity = Images.identity(@path)

    # Bind the GPU backend to a target graph: parent is a context of the graph
    # that owns the shared prefill workspace of workspace_bytes (nil when it
    # has none), lifetime the graph's Compute::Lifetime, idle a callable that
    # says whether no text submission is in flight.
    def attach(parent:, workspace_bytes:, lifetime: nil, idle: nil)
      detach
      @gpu_allowed = @gpu_wanted
      @parent, @lifetime, @idle = parent, lifetime, idle
      @workspace_bytes = workspace_bytes if parent && @gpu_allowed && VisionGPU.usable?(workspace_bytes)
    end

    # Close the GPU encoder before its graph's contexts are freed.
    def detach
      @gpu&.close
      @gpu = @parent = @lifetime = @idle = @workspace_bytes = nil
    end

    # 'gpu:<workspace bytes>' or 'cpu': which encoder #encode uses for an
    # nx x ny grid under the current attachment.
    def backend(nx, ny)
      return 'cpu' unless @workspace_bytes && VisionGPU.fits?(nx, ny, @workspace_bytes)
      @failures.zero? ? "gpu:#{@workspace_bytes}" : "gpu:#{@workspace_bytes}~#{@failures}"
    end

    def gpu? = !@workspace_bytes.nil?

    # Allow GPU encodes for the duration of the block.
    def window
      raise 'image encode window opened while a text submission is in flight' if @idle && !@idle.call
      @window = true
      yield
    ensure
      @window = false
    end

    def encode(bytes)
      start = clock
      nx, ny = layout(bytes)
      @last_backend = backend(nx, ny)
      media = @last_backend == 'cpu' ? @cpu.encode(bytes) : gpu_encode(bytes)
      @last_seconds = clock - start
      media
    end

    def close
      detach
      @cpu&.close
      @cpu = nil
    end

    private

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

    def gpu_encode(bytes)
      raise 'GPU image encode outside the encoder window (it must precede the prefill)' unless @window
      raise 'GPU image encode while a text submission is in flight' if @idle && !@idle.call
      # Corrupt data fails here, as a client error, before the GPU is involved.
      pixels, nx, ny, digest = @cpu.preprocess(bytes)
      begin
        unless @gpu
          start = clock
          @gpu = VisionGPU.new(@path, parent: @parent, workspace_bytes: @workspace_bytes, lifetime: @lifetime)
          warn format('citron: GPU image encoder ready in %.2f s (weights in pinned host memory)', clock - start)
        end
        embeddings = @gpu.encode_pixels(pixels, nx, ny)
      rescue VisionGPU::CapacityError => e
        # Deterministic for this grid and workspace (backend checked the same plan).
        warn "citron: #{e.message}; encoding on the CPU"
        @last_backend = 'cpu'
        return @cpu.encode(bytes)
      rescue StandardError => e
        warn "citron: GPU image encoder failed (#{e.class}: #{e.message}); using the CPU encoder until the next graph build"
        @gpu_allowed = false
        @failures += 1
        detach
        @last_backend = 'cpu'
        return @cpu.encode(bytes)
      end
      Media.new(nx: nx, ny: ny, digest: digest, embeddings: embeddings)
    end
  end
end

require_relative 'vision_gpu'
