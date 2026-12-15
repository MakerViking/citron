require 'minitest/autorun'
require_relative '../lib/citron/vision_gpu'

# The workspace plan of the GPU vision encoder: pure arithmetic, no GPU.
class VisionGPUPlanTest < Minitest::Test
  V = Citron::VisionGPU
  WORKSPACE = 144_243_712 # shared prefill workspace at batch 1024, 16K context

  def regions(plan)
    n = plan.n
    {
      x: [plan.x, 4*V::WIDTH*n], attn: [plan.attn, 4*V::WIDTH*n], stats: [plan.stats, 8*n],
      slot: [plan.slot, V.layer_bytes],
      qkv: [plan.qkv, [12*V::HEAD*plan.heads*n, 4*V::FFN*plan.chunk].max]
    }
  end

  def test_every_grid_up_to_the_token_cap_fits_the_batch_1024_workspace
    [[1, 1], [16, 16], [20, 15], [60, 34], [46, 46], [53, 39], [2116, 1], [1, 2116]].each do |nx, ny|
      plan = V.plan(4*nx*ny, WORKSPACE, rope_positions: 2*[nx, ny].max)
      assert_operator plan.bytes, :<=, WORKSPACE
      assert_includes [16, 8, 4, 2, 1], plan.heads
      assert_operator plan.chunk, :>=, [plan.n, 128].min
    end
  end

  def test_layer_regions_do_not_overlap
    [1024, 2304, 8464].each do |n|
      spans = regions(V.plan(n, WORKSPACE)).values.sort
      spans.each_cons(2) { |(a, size), (b, _)| assert_operator a + size, :<=, b }
    end
  end

  def test_merger_weights_fit_after_the_slot
    plan = V.plan(8464, WORKSPACE)
    assert_equal plan.slot, plan.merger
    assert_operator plan.merger + V.merger_bytes, :<=, plan.bytes
  end

  def test_usable_needs_a_large_enough_shared_workspace
    assert V.usable?(WORKSPACE)
    assert V.usable?(288_472_064)
    refute V.usable?(nil)
    refute V.usable?(0)
    refute V.usable?(64 * 1024**2)
    assert V.usable?(64 * 1024**2, max_tokens: 1)
  end

  def test_too_small_a_workspace_raises
    assert_raises(V::CapacityError) { V.plan(8464, 100_000_000) }
  end
end
