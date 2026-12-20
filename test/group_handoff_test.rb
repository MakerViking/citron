require 'minitest/autorun'
require_relative '../lib/citron/qwen4_verifier'

class GroupHandoffTest < Minitest::Test
  # Exercise the group split without loading model weights or a GPU.
  class Group < Citron::Qwen4CompletionGraph
    attr_reader :layers, :input_at

    def initialize(_model, layers, _capacity, input_at: nil, **_options)
      @layers, @input_at = layers, input_at
      @words = layers.size*16
    end

    def shared_output = (1 << 30) + 0x1000*(@layers.first+1)
    def ple_input = nil
  end

  def test_each_group_takes_its_input_where_the_previous_left_its_output
    model = Struct.new(:metadata).new({})
    groups = Group.groups(model,0...40,1024,1024)
    assert_equal (0...40).to_a, groups.flat_map(&:layers)
    assert_nil groups.first.input_at
    groups.each_cons(2) { |a,b| assert_equal a.shared_output, b.input_at }
  end

  # A preset temporary keeps its offset; interfering ones avoid it and
  # disjoint lifetimes may still share its memory.
  def test_first_fit_places_fixed_temporaries_first
    g = Citron::Graph.allocate
    g.instance_variable_set(:@temporary, {1=>4, 2=>4, 3=>4})
    g.instance_variable_set(:@schedule_spans, [])
    spans = {1=>[0,3], 2=>[2,5], 3=>[6,9]}
    locations,stop = g.send(:first_fit, [2,3], spans, 100, {1=>108})
    assert_equal({1=>108, 2=>100, 3=>100}, locations)
    assert_equal 112, stop
    locations,_ = g.send(:first_fit, [2], spans, 100, {1=>102})
    assert_equal 106, locations[2]
  end
end
