# frozen_string_literal: true

require_relative 'native'
require_relative 'media'

module Citron
  # CPU vision encoder for Qwen4 image input: the mmproj ViT and merger run in libmtmd on the
  # CPU (no VRAM), and its output is the llama.cpp CPU reference bit for bit.
  #
  # Accepted input: the encoded bytes of a PNG, JPEG, GIF (first frame), BMP or WebP file, at
  # most MAX_BYTES (20 MiB), MAX_SIDE (16384) px per side and MAX_PIXELS (50 MP). Anything else
  # raises ArgumentError with a message that can go to the client. Alpha is dropped, not
  # composited; EXIF orientation is ignored (both as in llama.cpp).
  #
  # The layout is a grid of nx x ny merged tokens: the image is resized to 32*nx x 32*ny px
  # (aspect-preserving, 8..2116 tokens by default) and each token covers a 32x32 block.
  # The grid is computed in C, in float32, from the header alone; never compute it in Ruby.
  #
  # Thread safety: one encode at a time per instance (a Mutex serializes them). The encode
  # releases the GVL, so other Ruby threads keep running while the CPU works.
  class Vision
    DEFAULT_THREADS = 12
    MIN_TOKENS = 8
    MAX_TOKENS = 2116
    EMBEDDING_SIZE = 2048

    attr_reader :path, :threads, :min_tokens, :max_tokens

    # Loads the projector (about 0.9 GB of RAM; ~1 s). min_tokens/max_tokens bound the merged
    # tokens per image, like llama.cpp's --image-min-tokens/--image-max-tokens.
    def initialize(mmproj_path, threads: DEFAULT_THREADS, min_tokens: MIN_TOKENS, max_tokens: MAX_TOKENS)
      @path = mmproj_path
      @threads = threads
      @min_tokens = min_tokens
      @max_tokens = max_tokens
      @mutex = Mutex.new
      @context = Context.new(mmproj_path, threads, min_tokens, max_tokens)
      return if @context.embedding_size == EMBEDDING_SIZE

      size = @context.embedding_size
      @context.close
      raise ArgumentError, "#{mmproj_path} projects to #{size} dims; the Qwen4 text model needs #{EMBEDDING_SIZE}"
    end

    # [nx, ny] of the merged token grid, from the image header only (no decode, no encode).
    # The prompt holds nx*ny IMAGE_PAD rows for the image; M-RoPE advances by max(nx, ny).
    def layout(bytes) = Vision.grid(bytes, @min_tokens, @max_tokens)

    # Citron::Media with slot nil, nx, ny, digest (SHA-256 hex of bytes) and embeddings:
    # nx*ny rows of 2048 little-endian f32 in raster order (row-major over the ny x nx grid).
    # Raises RuntimeError if mtmd's grid ever differs from #layout (it must not).
    def encode(bytes)
      nx, ny, digest, embeddings = @mutex.synchronize { @context.encode(bytes) }
      Media.new(slot: nil, nx: nx, ny: ny, digest: digest, embeddings: embeddings)
    end

    # [pixels, nx, ny, digest]: the image exactly as the ViT consumes it, before the patch
    # embedding. It is captured from libmtmd's own preprocessing (the graph input inp_raw), so it
    # is bit-identical to what the CPU encoder sees.
    #
    # pixels is a binary String of 3*H*W little-endian f32, with W = 32*nx and H = 32*ny:
    # planar RGB, channel-major, then rows top to bottom, then columns left to right, i.e. the
    # value of channel c (0 R, 1 G, 2 B) at row y, column x is at float index (c*H + y)*W + x.
    # Values are (u8/255 - 0.5)/0.5 in f32, so in [-1, 1], after the stb/libwebp decode (alpha
    # dropped) and the Pillow-exact bicubic resize. In ggml terms this is inp_raw, ne=[W, H, 3, 1].
    # For a still image the patch embedding applies both temporal Conv3D slices
    # (v.patch_embd.weight and v.patch_embd.weight.1) to this same image and adds them.
    def preprocess(bytes) = @mutex.synchronize { @context.preprocess(bytes) }

    # mtmd's own grid for a width x height image (placeholder bitmap, no pixels). For tests.
    def mtmd_grid(width, height) = @mutex.synchronize { @context.mtmd_grid(width, height) }

    # Whether Citron's guarded decode equals libmtmd's (llama.cpp's) for png, jpeg, gif or bmp
    # bytes: same pixels and id. For tests.
    def same_decode_as_mtmd?(bytes) = @mutex.synchronize { @context.same_decode_as_mtmd?(bytes) }

    def embedding_size = @context.embedding_size

    def close = @mutex.synchronize { @context.close }
  end
end
