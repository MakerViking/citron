require 'minitest/autorun'
require_relative 'vision_support'

class ImagesTest < Minitest::Test
  Images = Citron::Images

  def error(&block) = assert_raises(ArgumentError, &block).message

  def test_data_uri_forms
    bytes = VisionSupport.image(2, 3)
    assert_equal bytes, Images.data_uri_bytes({'url' => VisionSupport.data_uri(bytes)}, 1)
    assert_equal bytes, Images.data_uri_bytes(VisionSupport.data_uri(bytes), 1)
    # Declared subtype, parameters, case and base64 line breaks do not matter.
    wrapped = Base64.encode64(bytes)
    assert_equal bytes, Images.data_uri_bytes("DATA:image/jpeg;name=x.png;BASE64,#{wrapped}", 1)
    assert_equal bytes, Images.data_uri_bytes("data:image/svg+xml;base64,#{Base64.strict_encode64(bytes)}", 1)
  end

  def test_rejected_urls
    assert_match(/remote image URLs are not supported/, error { Images.data_uri_bytes('https://example.com/a.png', 1) })
    assert_match(/remote image URLs are not supported/, error { Images.data_uri_bytes({'url' => 'HTTP://x/a.png'}, 1) })
    assert_match(/file: image URLs are not supported/, error { Images.data_uri_bytes('file:///etc/passwd', 1) })
    assert_match(/image_url.url must be a string/, error { Images.data_uri_bytes({'url' => 7}, 1) })
    assert_match(/image_url.url must be a string/, error { Images.data_uri_bytes(nil, 1) })
    assert_match(/invalid image data URI/, error { Images.data_uri_bytes('iVBORw0KGgo=', 1) })
    assert_match(/invalid image data URI/, error { Images.data_uri_bytes('data:text/plain;base64,aGk=', 1) })
    assert_match(/invalid image data URI/, error { Images.data_uri_bytes('data:image/png,raw', 1) })
    assert_match(/image 3 has invalid base64 data/, error { Images.data_uri_bytes('data:image/png;base64,a$b=', 3) })
    assert_match(/image 2 is empty/, error { Images.data_uri_bytes('data:image/png;base64,', 2) })
  end

  def test_byte_limit
    big = 'A' * ((Images::MAX_BYTES / 3 + 2) * 4)
    assert_match(/image 1 is larger than 20 MiB/, error { Images.data_uri_bytes("data:image/png;base64,#{big}", 1) })
    vision = VisionSupport::Vision.new
    over = VisionSupport.image(1, 1) + 'x' * Images::MAX_BYTES
    assert_match(/image 4 is larger than 20 MiB/, error { Images.image(over, 4, vision) })
  end

  def test_format_sniffing_and_layout
    {png: "\x89PNG\r\n\x1a\n", jpeg: "\xFF\xD8\xFF\xE0", gif: 'GIF89a', bmp: 'BM', webp: "RIFF\0\0\0\0WEBPVP8 "}.each do |format, magic|
      assert_equal format, Images.format(magic.b + 'rest'.b)
    end
    assert_nil Images.format('RIFF0000WAVE'.b)
    vision = VisionSupport::Vision.new
    assert_match(/image 2 has an unsupported format \(supported: png, jpeg, gif, bmp, webp\)/,
                 error { Images.image("<svg/>grid=1x1;".b, 2, vision) })
    assert_match(/image 5: could not read the image header/, error { Images.image(VisionSupport::PNG + 'junk'.b, 5, vision) })
    image = Images.image(VisionSupport.image(4, 3), 1, vision)
    assert_equal [4, 3, 12], [image.nx, image.ny, image.rows]
    assert_equal Digest::SHA256.hexdigest(VisionSupport.image(4, 3)), image.digest
  end

  def test_tokenize_inserts_rows_at_the_marker
    images = [Images::Image.new('a', 'da', 2, 2), Images::Image.new('b', 'db', 3, 1)]
    mark = Images.marker
    text = "<|im_start|>user\nA#{Images.framed(mark)}B#{Images.framed(mark)}<|im_end|>\n"
    Citron::Vocab.stub(:tokens, ->(_, s) { VisionSupport.tokens(s) }) do
      ids, media = Images.tokenize(nil, text, mark, images)
      whole = VisionSupport.tokens(text.sub(mark, '<|image_pad|>' * 4).sub(mark, '<|image_pad|>' * 3))
      assert_equal whole, ids
      assert_equal [[8, 2, 2, 'da'], [15, 3, 1, 'db']], media.map { |m| [m.slot, m.nx, m.ny, m.digest] }
      media.each do |m|
        assert_equal Citron::VISION_START, ids[m.slot - 1]
        assert_equal [Citron::IMAGE_PAD] * m.rows, ids[m.range]
        assert_equal Citron::VISION_END, ids[m.slot + m.rows]
      end
      assert_match(/reserved media marker/, error { Images.tokenize(nil, text + mark, mark, images) })
    end
  end

  def test_encode_checks_the_encoder_output
    vision = VisionSupport::Vision.new(4)
    image = Images.image(VisionSupport.image(2, 3), 1, vision)
    data = Images.encode(vision, image, 4)
    assert_equal 6 * 4 * 4, data.bytesize
    assert data.frozen?
    vision.grid_override = [3, 2]
    assert_match(/produced a 3x2 grid; the layout predicted 2x3/, assert_raises(RuntimeError) { Images.encode(vision, image, 4) }.message)
    vision.grid_override = nil
    assert_match(/expected 192/, assert_raises(RuntimeError) { Images.encode(vision, image, 8) }.message)
  end

  def test_lru_keeps_recent_entries_within_the_budget
    cache = Images::EmbeddingCache.new(100)
    computed = []
    fetch = ->(key, size) { cache.fetch(key) { computed << key; ('x' * size).freeze } }
    fetch.(:a, 40)
    fetch.(:b, 40)
    fetch.(:a, 40)                      # hit: a becomes most recent
    assert_equal [:a, :b], computed
    fetch.(:c, 40)                      # 120 > 100 evicts b, the least recently used
    assert_equal [true, false, true], [cache.key?(:a), cache.key?(:b), cache.key?(:c)]
    assert_equal 80, cache.bytes
    fetch.(:b, 40)
    assert_equal [:a, :b, :c, :b], computed
    assert_equal [false, true, true], [cache.key?(:a), cache.key?(:b), cache.key?(:c)]
    big = fetch.(:huge, 101)            # larger than the whole budget: returned, not stored
    assert_equal 101, big.bytesize
    refute cache.key?(:huge)
    assert_equal [2, 80, 1, 5], [cache.size, cache.bytes, cache.hits, cache.misses]
    zero = Images::EmbeddingCache.new(0)
    2.times { zero.fetch(:a) { 'x' } }
    assert_equal [0, 2], [zero.size, zero.misses]
  end

  def test_cli_prompt_places_images_without_encoding
    vision = VisionSupport::Vision.new(4)
    images = [VisionSupport.image(2, 2, 'one'), VisionSupport.image(1, 3, 'two')].each_with_index.map do |bytes, i|
      Images.image(bytes, i + 1, vision)
    end
    Citron::Vocab.stub(:tokens, ->(_, s) { VisionSupport.tokens(s) }) do
      plain = Citron::Sampling.new(reasoning: 'off')
      ids, media = Images.cli_prompt(nil, 'Hi', plain, images)
      expected = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" \
                 "<|vision_start|>#{'<|image_pad|>' * 4}<|vision_end|><|vision_start|>#{'<|image_pad|>' * 3}<|vision_end|>" \
                 "Hi<|im_end|>\n<|im_start|>assistant\n<think></think>"
      assert_equal VisionSupport.tokens(expected), ids
      # Layouts only: the caller checks the context before anything is encoded.
      assert_equal [nil, nil], media.map(&:embeddings)
      assert_equal [0, 2], [vision.encodes, vision.layouts]
      ids, media = Images.cli_prompt(nil, "A<__media__>B<__media__>", plain, images)
      assert_equal [ids.index(Citron::IMAGE_PAD), ids.rindex(Citron::IMAGE_PAD) - 2], media.map(&:slot)
      raw = Citron::Sampling.new
      assert_match(/one <__media__> marker per image/, error { Images.cli_prompt(nil, 'Hi', raw, images) })
      assert_match(/1 <__media__> markers for 2 images/, error { Images.cli_prompt(nil, 'A<__media__>', plain, images) })
    end
  end

  def test_embedding_file
    file = Tempfile.new(['embd', '.f32']).tap { |f| f.binmode.write([6, 4].pack('l<2') + Array.new(24, 1.5).pack('e*')); f.flush }
    image, rows = Images.embedding_file(file.path, 3, 2, 1, 4)
    assert_equal [3, 2, 96], [image.nx, image.ny, rows.bytesize]
    assert_equal Digest::SHA256.file(file.path).hexdigest, image.digest
    assert_match(/expected 2x2 rows of 4 floats/, error { Images.embedding_file(file.path, 2, 2, 1, 4) })
  ensure
    file&.close!
  end
end
