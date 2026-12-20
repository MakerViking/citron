require 'minitest/autorun'
require_relative '../lib/citron'

# select_head after a failed head build: the previous head was freed by
# HeadSlot#open, so the verifier must not keep its context.
class HeadSelectTest < Minitest::Test
  class Heads
    attr_reader :closed
    def initialize(fail_first) = (@fail, @closed = fail_first, 0)
    def close = @closed += 1
    def open(candidates, sampling, previous)
      raise RangeError, 'build failed' if @fail && !(@fail = false)
      [:graph, [:head, candidates], :arena]
    end
  end

  def verifier(heads)
    trunk = Struct.new(:output).new(:out)
    v = Citron::Qwen4Verifier.allocate
    v.instance_variable_set(:@heads, heads)
    v.instance_variable_set(:@active, [[trunk,:trunk_ctx,:a], [:g,:old_head,:a]])
    v.instance_variable_set(:@chain, [:trunk_ctx, :old_head])
    v.instance_variable_set(:@head_key, [1])
    v
  end

  def test_failed_build_forgets_the_freed_head_and_the_next_request_rebuilds
    heads = Heads.new(true)
    v = verifier(heads)
    sampling = Citron::Sampling.new(reasoning: 'high')
    assert_raises(RangeError) { v.select_head(20, sampling) }
    assert_nil v.instance_variable_get(:@chain).last
    assert_nil v.instance_variable_get(:@active).last
    assert_nil v.instance_variable_get(:@head_key)
    v.select_head(20, sampling)
    assert_equal [:head, 20], v.instance_variable_get(:@chain).last
    assert_equal Citron::Qwen4Verifier.head_key(20, sampling), v.instance_variable_get(:@head_key)
  end

  # HeadSlot#open frees the current head first; a failed build must not
  # leave its half-built head (and its lifetime) behind.
  def test_head_slot_closes_a_failed_build
    freed = []
    graph = Object.new
    graph.define_singleton_method(:arena_bytes) { 0 }
    graph.define_singleton_method(:run) do |lifetime:, **|
      lifetime.defer { freed << :new }
      raise RangeError, 'run failed'
    end
    owner = Struct.new(:arena_bytes).new(1)
    slot = Citron::HeadSlot.allocate
    slot.instance_variable_set(:@owner, owner)
    slot.instance_variable_set(:@build, ->(*, **) { graph })
    old = Citron::Compute::Lifetime.new
    old.defer { freed << :old }
    slot.instance_variable_set(:@lifetime, old)
    assert_raises(RangeError) { slot.open(20, nil, nil) }
    assert_equal [:old, :new], freed
    assert_nil slot.instance_variable_get(:@lifetime)
  end
end
