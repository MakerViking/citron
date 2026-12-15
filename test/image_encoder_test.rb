require 'minitest/autorun'
require_relative 'vision_support'
require_relative '../lib/citron/image_encoder'

# Backend selection, the encode window and the GPU fallback of
# Citron::ImageEncoder, with the CPU encoder and the VisionGPU stubbed out.
class ImageEncoderTest < Minitest::Test
  WORKSPACE = 144_243_712

  class CPU < VisionSupport::Vision
    attr_reader :preprocessed
    def preprocess(bytes)
      @preprocessed = (@preprocessed || 0) + 1
      nx, ny = layout(bytes)
      ["\0".b * (3 * 32 * nx * 32 * ny * 4), nx, ny, Digest::SHA256.hexdigest(bytes)]
    end
    def close; end
  end

  class GPU
    class << self
      attr_accessor :created, :fail
    end
    attr_reader :closed
    def initialize(_path, parent:, workspace_bytes:, lifetime:)
      raise 'no parent' unless parent
      self.class.created += 1
      lifetime&.defer { close }
    end
    def encode_pixels(_pixels, nx, ny)
      raise 'device lost' if self.class.fail
      Array.new(nx * ny * 4, 7.0).pack('e*')
    end
    def close = @closed = true
  end

  def setup
    GPU.created = 0
    GPU.fail = false
    @cpu = CPU.new(4)
  end

  def encoder
    Citron::Images.stub(:open_vision, @cpu) { Citron::ImageEncoder.new('mmproj.gguf', nil, gpu: true) }
  end

  def with_gpu(&block)
    Citron::VisionGPU.stub(:new, ->(*a, **k) { GPU.new(*a, **k) }) { capture_io(&block) }
  end

  def test_cpu_without_an_attached_workspace
    e = encoder
    image = VisionSupport.image(3, 2)
    assert_equal 'cpu', e.backend(3, 2)
    e.attach(parent: :ctx, workspace_bytes: nil)
    assert_equal 'cpu', e.backend(3, 2)
    assert_equal 24 * 4, e.encode(image).embeddings.bytesize
    assert_equal ['cpu', 1], [e.last_backend, @cpu.encodes]
  end

  def test_gpu_inside_the_window_only
    with_gpu do
      e = encoder
      idle = true
      e.attach(parent: :ctx, workspace_bytes: WORKSPACE, idle: -> { idle })
      assert_equal "gpu:#{WORKSPACE}", e.backend(20, 15)
      image = VisionSupport.image(20, 15)
      error = assert_raises(RuntimeError) { e.encode(image) }
      assert_match(/outside the encoder window/, error.message)
      media = e.window { e.encode(image) }
      assert_equal ["gpu:#{WORKSPACE}", 0, 1], [e.last_backend, @cpu.encodes, GPU.created]
      assert_equal [20, 15, Digest::SHA256.hexdigest(image)], [media.nx, media.ny, media.digest]
      e.window { e.encode(image) }
      assert_equal 1, GPU.created
      idle = false
      assert_raises(RuntimeError) { e.window { } }
      idle = true
      # A rebuilt graph is a new device: a new attachment, a new VisionGPU.
      e.attach(parent: :ctx2, workspace_bytes: WORKSPACE)
      e.window { e.encode(image) }
      assert_equal 2, GPU.created
    end
  end

  def test_a_workspace_too_small_for_every_image_uses_the_cpu
    with_gpu do
      e = encoder
      small = 16 * 1024**2
      refute Citron::VisionGPU.usable?(small)
      e.attach(parent: :ctx, workspace_bytes: small)
      assert_equal 'cpu', e.backend(2, 2)
      e.encode(VisionSupport.image(2, 2))
      assert_equal [0, 1], [GPU.created, @cpu.encodes]
    end
  end

  def test_gpu_failure_falls_back_and_disables_the_gpu
    with_gpu do
      e = encoder
      e.attach(parent: :ctx, workspace_bytes: WORKSPACE)
      GPU.fail = true
      image = VisionSupport.image(4, 4)
      media = nil
      _, log = capture_io { media = e.window { e.encode(image) } }
      assert_match(/GPU image encoder failed \(RuntimeError: device lost\)/, log)
      assert_equal ['cpu', 1, 16 * 4 * 4], [e.last_backend, @cpu.encodes, media.embeddings.bytesize]
      assert_equal 'cpu', e.backend(4, 4)
      # Stays off for this graph (later images of the request go to the CPU).
      e.window { e.encode(image) }
      assert_equal [1, 2], [GPU.created, @cpu.encodes]
      # The next graph tries the GPU again, under a new name: rows labelled
      # "gpu:<bytes>" by the failing request may be CPU rows.
      GPU.fail = false
      e.attach(parent: :ctx2, workspace_bytes: WORKSPACE)
      assert_equal "gpu:#{WORKSPACE}~1", e.backend(4, 4)
      e.window { e.encode(image) }
      assert_equal ["gpu:#{WORKSPACE}~1", 2, 2], [e.last_backend, GPU.created, @cpu.encodes]
    end
  end

  def test_forced_cpu_stays_on_the_cpu_after_attach
    with_gpu do
      e = Citron::Images.stub(:open_vision, @cpu) { Citron::ImageEncoder.new('mmproj.gguf', nil, gpu: false) }
      e.attach(parent: :ctx, workspace_bytes: WORKSPACE)
      assert_equal 'cpu', e.backend(4, 4)
    end
  end

  def test_corrupt_images_fail_before_the_gpu
    with_gpu do
      e = encoder
      e.attach(parent: :ctx, workspace_bytes: WORKSPACE)
      @cpu.define_singleton_method(:preprocess) { |_| raise ArgumentError, 'could not decode the image' }
      assert_raises(ArgumentError) { e.window { e.encode(VisionSupport.image(4, 4)) } }
      assert_equal [0, "gpu:#{WORKSPACE}"], [GPU.created, e.backend(4, 4)]
    end
  end
end
