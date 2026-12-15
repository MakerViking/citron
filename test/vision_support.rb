require 'base64'
require 'digest'
require 'tempfile'
require_relative '../lib/citron'
require_relative '../lib/citron/chat'

# Test doubles for the image path: an encoder with a fixed grid per image and fake
# embeddings, and a tokenizer that keeps special tokens whole and maps every other
# byte to its value, so whole-string and piecewise tokenization can be compared.
module VisionSupport
  PNG = "\x89PNG\r\n\x1a\n".b
  SPECIAL = {'<|endoftext|>' => 248044, '<|im_start|>' => 248045, '<|im_end|>' => 248046,
             '<|vision_start|>' => 248053, '<|vision_end|>' => 248054, '<|vision_pad|>' => 248055,
             '<|image_pad|>' => 248056, '<|video_pad|>' => 248057, '<think>' => 248068, '</think>' => 248069}.freeze

  def self.tokens(text)
    text.b.scan(/<\|[a-z_]+\|>|<\/?think>|./mn).flat_map { |t| SPECIAL[t] || t.bytes }
  end

  # An "image" whose header says its merged grid; tag makes the digest unique.
  def self.image(nx, ny, tag = '')
    PNG + "grid=#{nx}x#{ny};#{tag}".b
  end

  def self.data_uri(bytes, type = 'png') = "data:image/#{type};base64,#{Base64.strict_encode64(bytes)}"

  def self.part(bytes) = {'type' => 'image_url', 'image_url' => {'url' => data_uri(bytes)}}

  class Vision
    attr_reader :layouts, :encodes
    attr_accessor :width, :grid_override

    def initialize(width = 4)
      @width = width
      @layouts = @encodes = 0
    end

    def layout(bytes)
      @layouts += 1
      grid(bytes)
    end

    def backend(_nx, _ny) = 'cpu'
    def last_backend = 'cpu'

    def encode(bytes)
      @encodes += 1
      nx, ny = @grid_override || grid(bytes)
      seed = Digest::SHA256.digest(bytes).unpack1('L<') % 1000
      data = Array.new(nx * ny * @width) { |k| seed + k }.pack('e*')
      Citron::Media.new(nx: nx, ny: ny, digest: Digest::SHA256.hexdigest(bytes), embeddings: data)
    end

    private def grid(bytes)
      m = bytes.match(/grid=(\d+)x(\d+);/n) or raise ArgumentError, 'could not read the image header'
      [m[1].to_i, m[2].to_i]
    end
  end
end
