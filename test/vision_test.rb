require 'minitest/autorun'
require 'digest'
require 'zlib'
require_relative '../lib/citron/vision'

# Image headers, limits and layout run without the projector. The encoder tests need the mmproj
# (CITRON_MMPROJ, default below) and skip without it; they run on the CPU only.
class VisionTest < Minitest::Test
  FIXTURES = File.expand_path('fixtures/vision', __dir__)
  ROOT = File.expand_path('..', __dir__)
  MMPROJ = ENV.fetch('CITRON_MMPROJ', '/mnt/samsung970/models/qwen4-vision/Qwen4-35B-A3B-mmproj-BF16.gguf')
  GOLDEN = ENV.fetch('CITRON_VISION_GOLDEN',
                     File.expand_path('../../runs/vision/golden/test1_fa1.embd.f32', ROOT))
  TEST_JPEG = File.join(ROOT, 'deps/llama.cpp/tools/mtmd/test-1.jpeg')

  def self.vision
    return @vision if defined?(@vision)

    @vision = File.file?(MMPROJ) ? Citron::Vision.new(MMPROJ, threads: Integer(ENV.fetch('CITRON_VISION_THREADS', 12))) : nil
  end

  def vision
    self.class.vision || skip("no mmproj at #{MMPROJ}")
  end

  def fixture(name) = File.binread(File.join(FIXTURES, name))

  def chunk(type, data) = [data.bytesize].pack('N') + type + data + [Zlib.crc32(type + data)].pack('N')

  # A PNG whose header says width x height. With rgb (a block taking x, y) it is a real 8-bit
  # RGB image; without, it has an empty IDAT: enough for the header (stb scans up to the first
  # IDAT), but it cannot be decoded.
  def png(width, height, &rgb)
    out = "\x89PNG\r\n\x1a\n".b + chunk('IHDR', [width, height, 8, 2, 0, 0, 0].pack('NNC5'))
    return out + chunk('IDAT', '') + chunk('IEND', '') unless rgb

    raw = String.new(capacity: (width * 3 + 1) * height, encoding: Encoding::BINARY)
    height.times do |y|
      raw << "\0"
      width.times { |x| raw << rgb.call(x, y).pack('C3') }
    end
    out + chunk('IDAT', Zlib::Deflate.deflate(raw)) + chunk('IEND', '')
  end

  # A lossless WebP (VP8L) header claiming width x height.
  def webp_header(width, height)
    bits = (width - 1) | ((height - 1) << 14)
    vp8l = "\x2f".b + [bits].pack('V') + ("\0" * 16)
    body = 'WEBP' + 'VP8L' + [vp8l.bytesize].pack('V') + vp8l
    'RIFF' + [body.bytesize].pack('V') + body
  end

  def grid(width, height) = Citron::Vision.grid_for_size(width, height, 8, 2116)

  # --- header, layout and limits (no projector) ---

  def test_info_reads_every_format_from_the_header
    {
      'pattern.png' => :png, 'pattern.jpg' => :jpeg, 'pattern.gif' => :gif, 'pattern.bmp' => :bmp,
      'pattern.webp' => :webp, 'pattern-lossy.webp' => :webp
    }.each do |name, format|
      assert_equal [format, 70, 45], Citron::Vision.info(fixture(name)), name
      assert_equal [4, 3], Citron::Vision.grid(fixture(name), 8, 2116), name
    end
  end

  def test_layout_uses_float32_arithmetic
    # spec-critic R2: a double-precision port gives 576x3648, 32x640 and 64x192 here.
    assert_equal [18, 115], grid(604, 3775)
    assert_equal [1, 21], grid(3, 150)
    assert_equal [2, 7], grid(42, 189)
    # spec-encoder §3 table.
    {
      [640, 488] => [20, 15], [512, 512] => [16, 16], [768, 768] => [24, 24], [1024, 768] => [32, 24],
      [1472, 1472] => [46, 46], [1920, 1080] => [60, 34], [2048, 1536] => [53, 39], [200, 300] => [6, 9],
      [1, 1] => [3, 3], [1, 4000] => [1, 125]
    }.each { |(w, h), want| assert_equal want, grid(w, h), "#{w}x#{h}" }
    assert_equal [18, 115], Citron::Vision.grid(png(604, 3775), 8, 2116)
    assert_equal [2, 7], Citron::Vision.grid(webp_header(42, 189), 8, 2116)
  end

  def test_token_limits_change_the_layout
    assert_equal [32, 32], Citron::Vision.grid_for_size(1024, 1024, 8, 4096)
    assert_equal [32, 32], Citron::Vision.grid_for_size(256, 256, 1024, 2116)
    assert_raises(ArgumentError) { Citron::Vision.grid_for_size(10, 10, 0, 2116) }
    assert_raises(ArgumentError) { Citron::Vision.grid_for_size(10, 10, 100, 99) }
  end

  def test_limits_are_enforced_from_the_header
    max = Citron::Vision::MAX_BYTES
    assert_equal 20 * 1024 * 1024, max
    error = assert_raises(ArgumentError) { Citron::Vision.grid(png(10, 10).ljust(max + 1, "\0"), 8, 2116) }
    assert_match(/20 MiB/, error.message)
    Citron::Vision.grid(png(10, 10).ljust(max, "\0"), 8, 2116)

    error = assert_raises(ArgumentError) { Citron::Vision.grid(png(16_385, 10), 8, 2116) }
    assert_match(/16384 px per side/, error.message)
    assert_raises(ArgumentError) { Citron::Vision.grid(png(10, 16_385), 8, 2116) }
    Citron::Vision.grid(png(16_384, 3051), 8, 2116) # 49,987,584 px

    error = assert_raises(ArgumentError) { Citron::Vision.grid(png(10_000, 5001), 8, 2116) }
    assert_match(/50 MP/, error.message)
    error = assert_raises(ArgumentError) { Citron::Vision.grid(webp_header(16_384, 16_384), 8, 2116) }
    assert_match(/50 MP/, error.message)
    assert_equal [:webp, 16_384, 3051], Citron::Vision.info(webp_header(16_384, 3051))
  end

  def test_unsupported_and_broken_headers_raise_argument_errors
    ['', 'hello', "II*\0" + ("\0" * 64), "\x00\x00\x01\x00" + ("\0" * 64), 'RIFF....WAVEfmt ' + ("\0" * 64)].each do |bytes|
      error = assert_raises(ArgumentError) { Citron::Vision.info(bytes.b) }
      assert_match(/unsupported image format|empty/, error.message)
    end
    error = assert_raises(ArgumentError) { Citron::Vision.info("\x89PNG\r\n\x1a\n".b) }
    assert_match(/invalid png image/, error.message)
    assert_raises(ArgumentError) { Citron::Vision.info("\xFF\xD8\xFF\xE0".b) }
    assert_raises(ArgumentError) { Citron::Vision.info('RIFF0000WEBPVP8 '.b) }
    assert_raises(TypeError) { Citron::Vision.info(nil) }
  end

  # --- encoder (needs the mmproj; CPU only) ---

  def test_encode_matches_the_llama_cpp_golden_bit_for_bit
    skip "no golden at #{GOLDEN}" unless File.file?(GOLDEN)
    bytes = File.binread(TEST_JPEG)
    golden = File.binread(GOLDEN)
    assert_equal [300, 2048], golden[0, 8].unpack('l<2')
    assert_equal [20, 15], vision.layout(bytes)
    # The encode releases the GVL: another thread keeps running meanwhile.
    ticks = 0
    ticker = Thread.new { loop { ticks += 1; sleep 0.001 } }
    started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
    media = vision.encode(bytes)
    elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
    ticker.kill
    assert_operator ticks, :>, elapsed * 1000 * 0.2, "the ticker thread starved (#{ticks} ticks in #{elapsed.round(2)} s)"
    assert_kind_of Citron::Media, media
    assert_nil media.slot
    assert_equal [20, 15, 300], [media.nx, media.ny, media.rows]
    assert_equal Digest::SHA256.hexdigest(bytes), media.digest
    assert_equal Encoding::BINARY, media.embeddings.encoding
    assert golden.byteslice(8..) == media.embeddings, 'embeddings differ from golden/test1_fa1.embd.f32'
  end

  def test_lossless_formats_decode_to_identical_embeddings
    reference = vision.encode(fixture('pattern.png'))
    assert_equal [4, 3], [reference.nx, reference.ny]
    assert_equal 12 * 2048 * 4, reference.embeddings.bytesize
    %w[pattern.bmp pattern.gif pattern.webp pattern-rgba.png pattern-rgba.webp animated.gif].each do |name|
      bytes = fixture(name)
      media = vision.encode(bytes)
      assert_equal [4, 3], [media.nx, media.ny], name
      assert_equal Digest::SHA256.hexdigest(bytes), media.digest, name
      assert reference.embeddings == media.embeddings, "#{name} differs from the PNG (alpha must be dropped, GIF frame 0)"
    end
    %w[pattern.jpg pattern-lossy.webp].each do |name|
      media = vision.encode(fixture(name))
      assert_equal [4, 3], [media.nx, media.ny], name
      refute reference.embeddings == media.embeddings, name
    end
  end

  def test_preprocess_returns_planar_normalized_pixels
    # 128x64 is exactly 8 tokens, so there is no resize: the pixels are the image itself.
    color = ->(x, y) { [(x * 2) % 256, (y * 4) % 256, (x + y) % 256] }
    bytes = png(128, 64, &color)
    pixels, nx, ny, digest = vision.preprocess(bytes)
    assert_equal [4, 2], [nx, ny]
    assert_equal Digest::SHA256.hexdigest(bytes), digest
    assert_equal 3 * 64 * 128 * 4, pixels.bytesize
    values = pixels.unpack('e*')
    w, h = 128, 64
    [[0, 0], [127, 0], [5, 63], [100, 33]].each do |x, y|
      color.call(x, y).each_with_index do |u8, c|
        expected = [[[u8 / 255.0].pack('e').unpack1('e') - 0.5].pack('e').unpack1('e') / 0.5].pack('e').unpack1('e')
        assert_equal expected, values[((c * h) + y) * w + x], "channel #{c} at #{x},#{y}"
      end
    end
    assert(values.all? { |v| v.between?(-1.0, 1.0) })
    # A resized image: the pixel grid follows the layout.
    pixels, nx, ny, = vision.preprocess(fixture('pattern.jpg'))
    assert_equal [4, 3], [nx, ny]
    assert_equal 3 * 96 * 128 * 4, pixels.bytesize
  end

  def test_layout_agrees_with_mtmd
    sizes = [[604, 3775], [3, 150], [42, 189], [1, 1], [16_384, 3051], [1, 16_384]]
    (1..4096).step(37) { |w| (1..4096).step(41) { |h| sizes << [w, h] } }
    sizes.each do |w, h|
      assert_equal vision.mtmd_grid(w, h), grid(w, h), "#{w}x#{h}"
    end
    # Real decodes, resized by mtmd, including the float32-sensitive R2 shapes.
    [[3, 150], [42, 189], [604, 3775], [33, 17], [1000, 10]].each do |w, h|
      bytes = png(w, h) { |x, y| [x % 256, y % 256, (x * y) % 256] }
      _pixels, nx, ny, = vision.preprocess(bytes)
      assert_equal vision.layout(bytes), [nx, ny], "#{w}x#{h}"
    end
    [[3, 150], [42, 189]].each do |w, h|
      bytes = png(w, h) { |x, y| [x % 256, y % 256, (x * y) % 256] }
      media = vision.encode(bytes)
      assert_equal vision.layout(bytes), [media.nx, media.ny], "#{w}x#{h}"
    end
  end

  def test_encode_rejects_bad_images
    error = assert_raises(ArgumentError) { vision.encode(png(16_385, 10)) }
    assert_match(/16384/, error.message)
    error = assert_raises(ArgumentError) { vision.encode(png(64, 64)) } # header only, no pixels
    assert_match(/could not be decoded/, error.message)
    broken = webp_header(64, 64)
    error = assert_raises(ArgumentError) { vision.encode(broken) }
    assert_match(/webp image could not be decoded/, error.message)
    assert_raises(ArgumentError) { vision.preprocess('GIF89a'.b) }
    # The context is still usable afterwards.
    assert_equal 12, vision.encode(fixture('pattern.png')).rows
  end

  # A minimal GGUF v3 file with the given u32 metadata and f32 tensors of one element each.
  def gguf(path, u32: {}, tensors: [])
    str = ->(s) { [s.bytesize].pack('Q<') + s.b }
    out = 'GGUF'.b + [3, tensors.size, u32.size].pack('L<Q<Q<')
    u32.each { |key, value| out << str.(key) << [4, value].pack('L<L<') }
    tensors.each_with_index { |name, i| out << str.(name) << [1, 1, 0, i * 32].pack('L<Q<L<Q<') }
    out << ("\0" * (-out.bytesize % 32))
    tensors.size.times { out << [0.0].pack('e') << ("\0" * 28) }
    File.binwrite(path, out)
  end

  def test_rejects_projectors_with_deepstack_rows
    require 'tmpdir'
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'deepstack.gguf')
      gguf(path, u32: { 'clip.vision.projection_dim' => 2048 }, tensors: ['v.deepstack.0.fc1.weight'])
      error = assert_raises(ArgumentError) { Citron::Vision.new(path, threads: 1) }
      assert_match(/deepstack/, error.message)
      gguf(path, u32: { 'clip.vision.projection_dim' => 2048 }, tensors: ['v.blk.0.attn_q.weight'])
      assert_raises(IOError) { Citron::Vision.new(path, threads: 1) } # passes the check, then mtmd refuses it
    end
  end

  def test_digest_is_a_plain_hex_string
    media = vision.encode(fixture('pattern.webp'))
    assert_equal Encoding::US_ASCII, media.digest.encoding
    assert_match(/\A\h{64}\z/, media.digest)
    assert_equal Encoding::US_ASCII, vision.preprocess(fixture('pattern.png'))[3].encoding
  end

  def test_concurrent_encodes_are_serialized
    bytes = fixture('pattern.png')
    results = 4.times.map { Thread.new { vision.encode(bytes).embeddings } }.map(&:value)
    assert_equal 1, results.uniq.size
  end
end
