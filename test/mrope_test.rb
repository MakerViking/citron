require 'minitest/autorun'
require_relative '../lib/citron/mrope'

class MRoPETest < Minitest::Test
  Media = Citron::Media
  PAD = Citron::IMAGE_PAD

  def image(slot, nx, ny, embeddings: nil) = Media.new(slot: slot, nx: nx, ny: ny, digest: "d#{slot}", embeddings: embeddings)

  # llama.cpp mtmd: text advances n_past by one; an image chunk places row i at
  # (P, P+i/nx, P+i%nx) and advances n_past by max(nx,ny).
  def reference(media, slots)
    positions = []
    n_past = 0
    slot = 0
    media = media.sort_by(&:slot)
    while slot < slots
      m = media.find { |x| x.slot == slot }
      if m
        m.rows.times { |i| positions << [n_past, n_past + i / m.nx, n_past + i % m.nx] }
        n_past += [m.nx, m.ny].max
        slot += m.rows
      else
        positions << [n_past] * 3
        n_past += 1
        slot += 1
      end
    end
    positions.first(slots)
  end

  def test_worked_example_from_spec
    layout = Citron::MRoPE::Layout.new([image(4, 4, 3)])
    assert_equal [3, 3, 3], layout.position(3)
    assert_equal [4, 4, 4], layout.position(4)
    assert_equal [4, 4, 7], layout.position(7)
    assert_equal [4, 5, 4], layout.position(8)
    assert_equal [4, 6, 7], layout.position(15)
    assert_equal [8, 8, 8], layout.position(16)
    assert_equal [9, 9, 9], layout.position(17)
  end

  def test_rows_match_reference_for_any_window
    media = [image(3, 5, 2), image(20, 3, 7), image(45, 1, 9), image(60, 6, 6)]
    layout = Citron::MRoPE::Layout.new(media)
    ref = reference(media, 200)
    expected = (0...200).map do |s|
      f = s - s % 4
      ref[s].map { |x| x - s } + ref[f].map { |x| x - f }
    end
    [[0, 200], [1, 7], [13, 64], [22, 1], [96, 104], [63, 2], [199, 1]].each do |start, count|
      rows = layout.rows(start, count).unpack('l<*').each_slice(6).to_a
      assert_equal expected[start, count], rows, "window #{start}+#{count}"
    end
    assert expected.flatten.all? { |d| d <= 0 }
  end

  def test_text_only_is_zero
    layout = Citron::MRoPE::Layout.new([])
    assert_equal "\0" * 24 * 37, layout.rows(1000, 37)
    assert_equal [5, 6, 7], layout.recent_text([5, 6, 7], 0, 64)
  end

  def test_penalty_history_skips_image_rows
    layout = Citron::MRoPE::Layout.new([image(2, 2, 2)])
    ids = [10, 11, PAD, PAD, PAD, PAD, 12, 13]
    assert_equal [10, 11, 12, 13], layout.recent_text(ids, 0, 64)
    assert_equal [11, 12, 13], layout.recent_text(ids, 0, 3)
    assert_equal [12, 13], layout.recent_text(ids[4..], 4, 64)
  end

  def test_check_validates_spans
    emb = "\0".b * (4 * 2048 * 4)
    ids = [1, Citron::VISION_START, PAD, PAD, PAD, PAD, Citron::VISION_END, 2]
    layout = Citron::MRoPE::Layout.new([image(2, 2, 2, embeddings: emb)])
    layout.check(ids, 0)
    layout.check(ids[4..], 4)
    assert_raises(ArgumentError) { Citron::MRoPE::Layout.new([image(2, 2, 2)]).check(ids, 0) }
    assert_raises(ArgumentError) { Citron::MRoPE::Layout.new([image(2, 2, 2, embeddings: emb[0, 100])]).check(ids, 0) }
    assert_raises(ArgumentError) { layout.check(ids.dup.tap { |x| x[3] = 5 }, 0) }
    assert_raises(ArgumentError) { layout.check(ids.dup.tap { |x| x[7] = PAD }, 0) }
    assert_raises(ArgumentError) { Citron::MRoPE::Layout.new([image(2, 2, 2), image(4, 1, 1)]) }
    # An image at slot 0 has no room for <|vision_start|>.
    assert_raises(ArgumentError) { Citron::MRoPE::Layout.new([image(0, 2, 2, embeddings: emb)]).check(ids[2..], 0) }
    # Images entirely before the window need no embeddings.
    Citron::MRoPE::Layout.new([image(2, 2, 2)]).check([2, 3], 7)
  end

  # An image that starts or ends exactly at a window boundary has its framing
  # token in the neighbouring window, which must check it.
  def test_check_framing_at_window_boundaries
    emb = "\0".b * (4 * 2048 * 4)
    ids = [1, Citron::VISION_START, PAD, PAD, PAD, PAD, Citron::VISION_END, 2]
    layout = Citron::MRoPE::Layout.new([image(2, 2, 2, embeddings: emb)])
    [1, 2, 6, 7].each { |cut| layout.check(ids[0, cut], 0).check(ids[cut..], cut) }
    bad_start = ids.dup.tap { |x| x[1] = 5 }
    bad_end = ids.dup.tap { |x| x[6] = 5 }
    assert_raises(ArgumentError) { layout.check(bad_start[0, 2], 0) }
    assert_raises(ArgumentError) { layout.check(bad_start[1..], 1) }
    assert_raises(ArgumentError) { layout.check(bad_end[0, 6], 0).check(bad_end[6..], 6) }
    assert_raises(ArgumentError) { layout.check(bad_end[6, 1], 6) }
    # Chunks of one row: every framing token is still checked.
    assert_raises(ArgumentError) { bad_start.each_with_index { |id, i| layout.check([id], i) } }
    assert_raises(ArgumentError) { bad_end.each_with_index { |id, i| layout.check([id], i) } }
    ids.each_with_index { |id, i| layout.check([id], i) }
  end

  def test_before_and_signature
    layout = Citron::MRoPE::Layout.new([image(2, 2, 2), image(10, 3, 1)])
    assert_equal [[2, 2, 2, 'd2']], layout.signature(10)
    assert_equal 2, layout.before(11).media.size
    assert_equal 1, layout.before(10).media.size
  end
end
