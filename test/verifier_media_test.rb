require 'minitest/autorun'
require_relative '../lib/citron/generation'

# The server engine's sequence state for images, without a GPU: a parked
# session's images are restored with media= before its rewind, which rebuilds
# the penalty history from the token history without image rows, and
# prefill([], media:) checks and adopts a request's list without dispatching.
class VerifierMediaTest < Minitest::Test
  Embedding = Struct.new(:restored) do
    def restore(history) = self.restored = history
  end

  def verifier(tokens)
    v = Citron::Qwen4Verifier.allocate
    # One (head) group: rewind restores no group state, prefill reads its tails.
    v.instance_variable_set(:@active, [[Struct.new(:tail_modes).new([]), nil, nil]])
    v.instance_variable_set(:@batch, 1024)
    v.instance_variable_set(:@chain, [])
    v.instance_variable_set(:@embedding, Embedding.new)
    v.instance_variable_set(:@layout, Citron::MRoPE::Layout.new([]))
    v.instance_variable_set(:@images, true)
    v.instance_variable_set(:@capacity, 4096)
    v.instance_variable_set(:@tokens, tokens.dup)
    v.instance_variable_set(:@position, tokens.size)
    v.instance_variable_set(:@penalty_history, [])
    v
  end

  # 3 text ids, <|vision_start|>, a 4x3 image, <|vision_end|>, 60 text ids.
  def prompt
    ids = [1, 2, 3, Citron::VISION_START] + [Citron::IMAGE_PAD] * 12 + [Citron::VISION_END] + (100...160).to_a
    [ids, [Citron::Media.new(slot: 4, nx: 4, ny: 3, digest: 'X')]]
  end

  def test_restored_images_keep_image_rows_out_of_the_penalty_history
    ids, media = prompt
    v = verifier(ids)
    Citron::Compute.stub(:run_chain, 0) do
      v.media = media
      v.rewind(ids.size, [nil, :history])
    end
    history = v.instance_variable_get(:@penalty_history)
    assert_equal 64, history.size
    refute_includes history, Citron::IMAGE_PAD
    assert_equal [2, 3, Citron::VISION_START, Citron::VISION_END, 100], history.first(5)
    assert_equal ['X'], v.media.map(&:digest)
  end

  def test_empty_prefill_checks_and_adopts_the_request_images
    ids, media = prompt
    v = verifier(ids)
    v.media = media
    other = [Citron::Media.new(slot: 4, nx: 4, ny: 3, digest: 'Y')]
    assert_raises(ArgumentError) { v.prefill([], media: other) }
    assert_raises(ArgumentError) { v.prefill([], media: []) }
    v.prefill([], media: media)
    assert_equal ['X'], v.media.map(&:digest)
  end

  # The engine keeps no references to the embeddings of written images (the
  # embedding cache may have evicted them), and never mutates the caller's list.
  def test_prefill_drops_written_image_embeddings
    ids, media = prompt
    rows = 'e'.b * (12 * 2048 * 4)
    media = [Citron::Media.new(**media.first.to_h, embeddings: rows)]
    v = verifier(ids)
    v.media = media.map { |m| Citron::Media.new(**m.to_h, embeddings: nil) }
    v.prefill([], media: media)
    assert_nil v.media.first.embeddings
    assert_equal ['X'], v.media.map(&:digest)
    assert_same rows, media.first.embeddings
    # An image at or after the position keeps its rows until they are written.
    early = verifier(ids.first(3))
    early.prefill([], media: media)
    assert_same rows, early.media.first.embeddings
  end
end
