require 'digest'
require 'securerandom'
require_relative 'gguf'
require_relative 'media'

module Citron
  # Image input on the request side: data: URI parsing, format sniffing, request
  # limits, the CLI marker, encoder output checks and the host-RAM embedding LRU.
  # The encoder itself (Citron::Vision, lib/citron/vision.rb) is another track's;
  # this file only relies on #layout(bytes) -> [nx, ny] and #encode(bytes) -> Media.
  module Images
    FORMATS = %w[png jpeg gif bmp webp].freeze
    MAX_IMAGES = 16
    MAX_BYTES = 20 * 1024**2
    # llama.cpp defaults for qwen3vl (merged tokens per image). They are part of the
    # embedding cache key, so a different budget can never reuse a stale encoding.
    MIN_TOKENS = 8
    MAX_TOKENS = 2116
    VISION_THREADS = 12
    # llama-mtmd-cli's default media marker, used by the stdin CLI.
    CLI_MARKER = '<__media__>'.b.freeze
    # Client text must not smuggle in the tokens that frame or fill an image.
    VISION_TOKENS = /<\|(?:vision_start|vision_end|vision_pad|image_pad|video_pad)\|>/

    # One image in render order: the encoded file bytes, the SHA-256 hex digest of
    # those bytes, the merged grid predicted by Vision#layout and its 1-based number
    # in the request (for error messages).
    Image = Struct.new(:bytes, :digest, :nx, :ny, :number) do
      def rows = nx * ny
    end

    # The encoder rejected an image whose header passed #layout (corrupt data, for
    # example). That is a client error even after a stream has started.
    InvalidImage = Class.new(ArgumentError)

    module_function

    # Parse an OpenAI image_url value (a String or {"url" => String}) into encoded
    # file bytes. Only data:image/...;base64 URIs are accepted.
    def data_uri_bytes(value, number)
      url = value.is_a?(Hash) ? value['url'] : value
      raise ArgumentError, 'image_url.url must be a string' unless url.is_a?(String)
      scheme = url[/\A[a-z][a-z0-9+.-]*:/i]&.downcase
      if %w[http: https:].include?(scheme)
        raise ArgumentError, 'remote image URLs are not supported; send the image as a data: URI'
      elsif scheme == 'file:'
        raise ArgumentError, 'file: image URLs are not supported; send the image as a data: URI'
      end
      header, payload = url.split(',', 2)
      unless payload && header.match?(/\Adata:image\/[a-z0-9.+-]+(?:;[^,;]*)*;base64\z/i)
        raise ArgumentError, 'invalid image data URI; expected data:image/<type>;base64,<data>'
      end
      payload = payload.delete(" \t\r\n\f\v")
      if payload.bytesize / 4 * 3 > MAX_BYTES + 2
        raise ArgumentError, "image #{number} is larger than #{MAX_BYTES / 1024**2} MiB"
      end
      bytes = begin
        payload.unpack1('m0')
      rescue ArgumentError
        raise ArgumentError, "image #{number} has invalid base64 data"
      end
      raise ArgumentError, "image #{number} is empty" if bytes.empty?
      raise ArgumentError, "image #{number} is larger than #{MAX_BYTES / 1024**2} MiB" if bytes.bytesize > MAX_BYTES
      bytes
    end

    # The declared MIME subtype is ignored (the AI SDK labels every image/* as
    # image/jpeg); the magic bytes decide.
    def format(bytes)
      if bytes.start_with?("\x89PNG\r\n\x1a\n".b) then :png
      elsif bytes.start_with?("\xFF\xD8\xFF".b) then :jpeg
      elsif bytes.start_with?('GIF87a'.b, 'GIF89a'.b) then :gif
      elsif bytes.start_with?('BM'.b) then :bmp
      elsif bytes.bytesize >= 12 && bytes.byteslice(0, 4) == 'RIFF'.b && bytes.byteslice(8, 4) == 'WEBP'.b then :webp
      end
    end

    # Validate the bytes and predict the merged grid from the header alone.
    # Vision#layout raises ArgumentError for unsupported, corrupt or oversized
    # images (16384 px per side, 50 MP); that becomes a 400.
    def image(bytes, number, vision)
      raise ArgumentError, "image #{number} is larger than #{MAX_BYTES / 1024**2} MiB" if bytes.bytesize > MAX_BYTES
      raise ArgumentError, "image #{number} has an unsupported format (supported: #{FORMATS.join(', ')})" unless format(bytes)
      nx, ny = begin
        vision.layout(bytes)
      rescue ArgumentError => e
        raise ArgumentError, "image #{number}: #{e.message}"
      end
      raise "image layout must be two positive integers, got #{[nx, ny].inspect}" unless
        [nx, ny].all? { |n| n.is_a?(Integer) && n.positive? }
      Image.new(bytes, Digest::SHA256.hexdigest(bytes), nx, ny, number)
    end

    # A per-request marker that client text cannot contain (128 random bits).
    def marker = "<__citron_media_#{SecureRandom.hex(16)}__>".b

    def framed(marker) = "<|vision_start|>#{marker}<|vision_end|>"

    # Split a rendered prompt at its image markers, tokenize the text pieces
    # separately and insert rows x IMAGE_PAD per image. Each marker sits between
    # <|vision_start|> and <|vision_end|>, and special tokens partition the text
    # before BPE, so the ids equal whole-string tokenization with the markers
    # replaced by image rows (and the GGUF has add_bos = false, so no piece gets a
    # BOS). The image spans come from this structure, never from scanning ids.
    # A block, if given, tokenizes each piece instead (Chat.tokens for chat
    # prompts, whose message text is marked).
    def tokenize(vocab, text, marker, images, &tokens)
      pieces = text.split(marker, -1)
      raise ArgumentError, 'message contains a reserved media marker' unless pieces.size == images.size + 1
      ids, media = [], []
      pieces.each_with_index do |piece, i|
        ids.concat(tokens ? tokens.(piece) : Vocab.tokens(vocab, piece)) unless piece.empty?
        next unless (image = images[i])
        media << Media.new(slot: ids.size, nx: image.nx, ny: image.ny, digest: image.digest)
        ids.concat(Array.new(image.rows, IMAGE_PAD))
      end
      [ids, media]
    end

    # Run the encoder and check its output against the predicted layout. A
    # mismatch is a server error, never a silent row misalignment.
    def encode(vision, image, width)
      encoded = begin
        vision.encode(image.bytes)
      rescue ArgumentError => e
        raise InvalidImage, (image.number ? "image #{image.number}: #{e.message}" : e.message)
      end
      unless [encoded.nx, encoded.ny] == [image.nx, image.ny]
        raise "image encoder produced a #{encoded.nx}x#{encoded.ny} grid; the layout predicted #{image.nx}x#{image.ny}"
      end
      raise 'image encoder digest differs from the request digest' if encoded.digest && encoded.digest != image.digest
      data = encoded.embeddings
      size = image.rows * width * 4
      raise "image encoder returned #{data&.bytesize.inspect} bytes; expected #{size}" unless data.is_a?(String) && data.bytesize == size
      data.frozen? ? data : data.dup.freeze
    end

    # Open the mmproj after checking that it fits the text model.
    def open_vision(path, model)
      raise ArgumentError, "mmproj file not found: #{path}" unless File.file?(path)
      meta = begin
        GGUF.new(path).metadata
      rescue RuntimeError, EOFError
        raise ArgumentError, "#{path} is not a GGUF file"
      end
      unless meta['general.architecture'] == 'clip' && [true, 1].include?(meta['clip.has_vision_encoder'])
        raise ArgumentError, "#{path} is not an mmproj with a vision encoder"
      end
      dim, width = meta['clip.vision.projection_dim'], model.metadata['qwen4exp.embedding_length']
      raise ArgumentError, "mmproj projects to #{dim} values but the model embeds #{width}" unless dim == width
      begin
        require_relative 'vision'
      rescue LoadError
        raise ArgumentError, 'this build has no image encoder (lib/citron/vision.rb)'
      end
      Vision.new(path, threads: VISION_THREADS)
    end

    # Identity of the encoder configuration for the embedding cache key.
    def identity(path)
      stat = File.stat(path)
      [File.realpath(path), stat.size, stat.mtime.to_r, MIN_TOKENS, MAX_TOKENS].freeze
    end

    # Images for the stdin CLI: one <__media__> marker per image in the prompt
    # text, or none, in which case the markers go before the text of a plain
    # prompt (as llama-mtmd-cli does). images are Image structs (from #image,
    # so their grids come from the encoder's #layout and nothing is encoded
    # yet). Returns [ids, media] without embeddings: the caller checks the
    # context first and encodes later.
    def cli_prompt(vocab, text, sampling, images)
      count = text.b.scan(CLI_MARKER).size
      if count.zero?
        unless sampling.reasoning && !text.start_with?('<|im_start|>')
          raise ArgumentError, "a raw or preformatted prompt needs one #{CLI_MARKER} marker per image"
        end
        text = CLI_MARKER * images.size + text.b
      elsif count != images.size
        raise ArgumentError, "the prompt has #{count} #{CLI_MARKER} markers for #{images.size} images"
      end
      mark = marker
      tokenize(vocab, sampling.format_prompt(text.b.gsub(CLI_MARKER, framed(mark))), mark, images)
    end

    # Precomputed embeddings (diagnostic --media-embeddings) in the golden
    # format: int32 rows, int32 width, float32 rows x width. Returns
    # [Image, embeddings]; the digest is the SHA-256 of the file.
    def embedding_file(path, nx, ny, number, width)
      data = File.binread(path)
      rows, columns = data.unpack('l<2')
      unless rows == nx * ny && columns == width && data.bytesize == 8 + rows * width * 4
        raise ArgumentError, "#{path}: expected #{nx}x#{ny} rows of #{width} floats"
      end
      [Image.new(nil, Digest::SHA256.hexdigest(data), nx, ny, number), data.byteslice(8..).freeze]
    end

    # Least-recently-used encoder outputs in host RAM, bounded by a byte budget.
    # Keys are [digest, *identity]; values are frozen embedding Strings.
    class EmbeddingCache
      attr_reader :bytes, :budget, :hits, :misses

      def initialize(budget)
        @budget = budget
        @entries = {}
        @bytes = @hits = @misses = 0
        @lock = Mutex.new
      end

      def size = @entries.size
      def key?(key) = @entries.key?(key)

      def fetch(key)
        @lock.synchronize do
          if (value = @entries.delete(key))
            @hits += 1
            return @entries[key] = value
          end
          @misses += 1
        end
        value = yield
        @lock.synchronize { store(key, value) }
        value
      end

      private

      def store(key, value)
        return if value.bytesize > @budget || @entries.key?(key)
        @entries[key] = value
        @bytes += value.bytesize
        until @bytes <= @budget
          _, old = @entries.shift
          @bytes -= old.bytesize
        end
      end
    end
  end
end
