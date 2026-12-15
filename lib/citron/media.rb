# frozen_string_literal: true

module Citron
  # Special tokens that frame an image in a Qwen4 prompt.
  VISION_START = 248053
  VISION_END = 248054
  IMAGE_PAD = 248056

  # One image in a prompt. The prompt ids hold <|vision_start|>, then rows image rows
  # (each id IMAGE_PAD), then <|vision_end|>. slot is the index of the first image row.
  # embeddings is a binary String of rows * 2048 little-endian float32 values in raster
  # order (row-major over the ny x nx merged grid), or nil when not needed (for example
  # when the whole image lies inside a reused prompt-cache prefix).
  # digest is the SHA-256 hex digest of the encoded image file bytes.
  Media = Struct.new(:slot, :nx, :ny, :digest, :embeddings, keyword_init: true) do
    def rows = nx * ny
    # M-RoPE position advance of the image: text after it continues at P + advance.
    def advance = [nx, ny].max
    def range = slot...(slot + rows)
  end
end
