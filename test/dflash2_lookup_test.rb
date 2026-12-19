require 'minitest/autorun'
require 'minitest/mock'
require_relative 'dflash2_exactness_support'
require_relative '../lib/citron/prompt_cache'

class LookupTest < Minitest::Test
  E = Citron::DFlash2Exactness
  LW = Citron::DFlash2::LookupWindow
  ALPHA = 1e-3

  def lookup(ids) = Citron::Lookup.new(ids)

  def test_longest_recent_match_and_its_continuation
    ids = [9, 1, 2, 3, 4, 5, 8, 2, 3, 6, 7, 1, 2, 3]
    tokens, length = lookup(ids).match(3)
    assert_equal [4, 5, 8], tokens, 'the four-token match beats the later three-token one'
    assert_equal 3, length
    tokens, length = lookup(ids+[4]).match(8)
    assert_equal [5, 8, 2, 3, 6, 7, 1, 2], tokens
    assert_equal 4, length
  end

  def test_latest_occurrence_wins_ties
    tokens, = lookup([1, 2, 3, 4, 0, 1, 2, 3, 5, 0, 1, 2, 3]).match(1)
    assert_equal [5], tokens
  end

  def test_periodic_tail_and_bigram_fallback
    tokens, length = lookup([7, 7, 7, 7]).match(5)
    assert_equal [7], tokens, 'the continuation stops at the end of the history'
    assert_equal 3, length
    tokens, length = lookup([4, 1, 2, 9, 1, 2]).match(2)
    assert_equal [9, 1], tokens
    assert_equal 2, length
    assert_nil lookup([1, 2, 3, 4]).match(4)
    assert_nil lookup([1, 2]).match(4)
  end

  def test_incremental_index_equals_a_rebuild
    r = Random.new(4)
    ids = Array.new(400) { r.rand(6) }
    grown = lookup([])
    ids.each_with_index do |id, i|
      grown << id
      assert lookup(ids.first(i+1)).match(7) == grown.match(7), "position #{i}"
    end
    big = [262_143, 0, 262_143, 5, 262_143, 0, 262_143]
    assert_equal [[5, 262_143, 0], 3], lookup(big).match(3)
  end

  def test_policy_copies_long_matches_and_drafts_without_one
    costs = Citron::DFlash2::AdaptiveWindow::RDNA2_RELATIVE_COST
    copy = (20..80).to_a
    window = LW.new(lookup(copy+[0]*40+copy.first(40)), costs)
    assert_equal copy[40, 7], window.propose(7), 'a long match copies the whole width'
    window.observe(7, 7)
    medium = LW.new(lookup(copy+[0]*40+copy.first(8)), costs)
    assert_equal copy[8, 5], medium.propose(7), 'an eight-token match with the prior acceptance copies five'
    assert_nil LW.new(lookup(copy+[0]*40+copy.first(4)), costs).propose(7), 'a four-token match drafts'
    assert_nil LW.new(lookup([1, 2, 3]), costs).propose(7)
    # A short match against a drafter that has been doing well: draft.
    weak = LW.new(lookup([4, 1, 2, 9, 1, 2]), costs)
    20.times { weak.observe_draft(7, 6) }
    assert_nil weak.propose(7)
  end

  def test_policy_learns_from_rejections
    costs = Citron::DFlash2::AdaptiveWindow::RDNA2_RELATIVE_COST
    history = [5, 6, 7, 8, 9, 10, 11, 12]*3
    window = LW.new(lookup(history), costs)
    assert window.propose(7)
    40.times do
      window.propose(7)
      window.observe(7, 0)
    end
    assert_nil window.propose(7), 'a bucket that keeps failing falls back to drafting'
    200.times { window.observe_draft(1, 0) }
    assert window.propose(7), 'drafting that keeps failing makes lookup worth a try again'
  end

  # The point-mass rule on its own: keep x with probability p(x), otherwise
  # draw from p without x. A proposal mislabeled q(x)=0.5 must be caught.
  def test_point_mass_acceptance_is_exact
    sampling = Citron::Sampling.new(temperature: 0.8, top_p: 0.9, top_k: 6, presence_penalty: 0)
    row = [[3, 2.0], [7, 1.4], [1, 1.1], [4, 0.3], [9, -0.2], [2, -1.0]].flatten.pack('L<e'*6)
    p = sampling.target(row)
    [[7, 1.0, :exact], [3, 1.0, :exact], [8, 1.0, :exact], [7, 0.5, :biased]].each do |x, mass, expectation|
      rng = Random.new(x)
      counts = Hash.new(0)
      samples = 60_000
      samples.times do
        good, token, = Citron::DFlash2.accept([[x, {x=>mass}]], [row, row], sampling, rng)
        counts[good == 1 ? x : token] += 1
      end
      r = E::Stats.g_test(counts.transform_keys { |k| [k] }, p.transform_keys { |k| [k] }, samples)
      if expectation == :exact
        assert_operator r[:p], :>=, ALPHA, "x=#{x}: G=#{r[:g].round(1)} df=#{r[:df]}"
      else
        assert_operator r[:p], :<, 1e-6, 'a mislabeled point mass should be detected'
      end
    end
  end

  # A prompt that already contains likely continuations of the anchor after
  # an eight-token match (as when a model rewrites a file it was given), so
  # lookup rounds are frequent and both accepted and rejected.
  def self.world(sampling = Citron::Sampling.new(**E::BRAGI), seed: 7)
    params = {sampling: sampling, seed: seed, draft_noise: 0.3, sharp: 1.3, flat: 0.6, trigram: 0.15, target_scale: 3.0}
    probe = E::World.new(name: 'probe', **params)
    rng = Random.new(seed)
    lead = [9, 8, 5, 6, 7, 1, 2, 3]
    prompt = []
    3.times do |i|
      history = lead.dup
      10.times do
        row = probe.row(history)
        history << (i.zero? ? row.unpack1('L<') : probe.sampling.sample(row, rng))
      end
      prompt.concat(history)
    end
    E::World.new(name: 'lookup', prompt: prompt+lead[0..-2], **params)
  end

  EagerLookup = E::EagerLookup

  def check(world, runner, n)
    law = world.exact(n)
    E.check(world, runner, samples: 12_000, n: n, seed: 3, law: law)
  end

  def test_lookup_rounds_keep_the_target_distribution
    world = LookupTest.world
    costs = E::COSTS
    {
      'eager lookup, cutoff drafter' => E::DecodeRunner.new(world, lookup: ->(prompt) { EagerLookup.new(Citron::Lookup.new(prompt), costs) }),
      'lookup window, sampled window' =>
        E::ClockedDecodeRunner.new(world, lookup: ->(prompt) { LW.new(Citron::Lookup.new(prompt), costs) }),
      'eager lookup, sampled window' =>
        E::ClockedDecodeRunner.new(world, lookup: ->(prompt) { EagerLookup.new(Citron::Lookup.new(prompt), costs) })
    }.each do |label, runner|
      r = check(world, runner, 5)
      assert_operator r[:p], :>=, ALPHA, "#{label}: G=#{r[:g].round(1)} df=#{r[:df]} TV=#{r[:tv].round(4)} stats=#{r[:stats]}"
      assert_operator r[:stats][:lookup_rounds], :>, 2000, "#{label}: lookup should run often: #{r[:stats]}"
    end
  end

  # Negative control: a policy that peeks at the uniform that will accept or
  # reject its first copy (copying only when it will likely be kept) is not a
  # stopping time, and this world must show the bias.
  class Peeking < EagerLookup
    def initialize(index, costs, source) = (super(index, costs); @source = source)
    def propose(limit) = (@source.rng.dup.rand < 0.5 ? super : nil)
  end

  class PeekingRunner < Struct.new(:world, :rng)
    def initialize(world)
      super(world, nil)
      @runner = E::DecodeRunner.new(world, lookup: ->(prompt) { Peeking.new(Citron::Lookup.new(prompt), E::COSTS, self) })
    end

    def stats = @runner.stats

    def sample(n, rng, draft_rng)
      self.rng = rng
      @runner.sample(n, rng, draft_rng)
    end
  end

  def test_the_lookup_world_detects_a_peeking_policy
    world = LookupTest.world
    r = check(world, PeekingRunner.new(world), 5)
    assert_operator r[:p], :<, 1e-6, "peeking bias not detected: G=#{r[:g].round(1)} df=#{r[:df]} stats=#{r[:stats]}"
  end

  # Greedy: every emitted token is the verifier's argmax, whoever proposed it.
  def test_greedy_output_is_unchanged
    world = LookupTest.world(Citron::Sampling.new(temperature: 0, top_k: 20, top_p: 1, presence_penalty: 1.5))
    history = world.prompt+[world.anchor]
    expected = Array.new(60) { history << world.sampling.sample(world.row(history), Random.new(1)); history.last }
    [nil, EagerLookup, LW].each do |kind|
      factory = kind && ->(prompt) { kind.new(Citron::Lookup.new(prompt), E::COSTS) }
      runner = E::DecodeRunner.new(world, adaptive: Citron::DFlash2::AdaptiveWindow.new(E::COSTS), lookup: factory)
      assert_equal expected, runner.sample(60, Random.new(1), Random.new(2)), "lookup #{kind.inspect}"
      assert_operator runner.stats[:lookup_rounds], :>, 0 if kind
    end
  end

  def generate_lookup(**options)
    seen = nil
    capture = ->(*_, lookup:, **) { seen = lookup }
    Citron::Generation.stub(:speculative, capture) do
      Citron::Generation.generate(nil, nil, [1, 2, 3], 4, sampling: Citron::Sampling.new(temperature: 0), capacity: 64,
                                  draft: 'draft.gguf', prefill_batch: 8, **options)
    end
    seen
  end

  def test_cli_enables_lookup_with_the_drafter
    assert_equal true, generate_lookup
    assert_equal true, generate_lookup(lookup: true)
    assert_equal false, generate_lookup(lookup: false)
    error = assert_raises(ArgumentError) do
      Citron::Generation.generate(nil, nil, [1, 2, 3], 4, sampling: Citron::Sampling.new(temperature: 0), capacity: 64, lookup: false)
    end
    assert_match(/require --draft/, error.message)
  end

  class Target < Struct.new(:tokens)
    def position = tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n, _) = tokens.slice!(n..)
    def transfer_kv(n, data = nil) = data ? nil : tokens.first(n)
    def draft_buffers = nil
    def select_head(*) = nil
    def langfix_phase=(_); end
    def prefill(ids, media: [])
      return if ids.empty?
      n = position
      tokens.concat(ids)
      yield n, ids.size if block_given?
    end
    def step(id)
      tokens << id
      [id, 0.0].pack('L<e')
    end
  end

  class Drafter
    def run(**) = yield(self)
    def taps = []
    def flush_injection = nil
    def inject(*, **) = nil
    def rewind(_) = nil
    def snapshot = nil
    def state_bytes = 0
  end

  def test_server_lookup_history_is_the_whole_prompt
    seen = []
    decode = ->(*_, lookup:, &_) { seen << lookup }
    [true, false].each do |enabled|
      cache = Citron::PromptCache.new(nil, nil, 4096, draft: 'draft.gguf', lookup: enabled)
      open = ->(*, **, &ready) { ready.call(Target.new([])) }
      Citron::Qwen4Verifier.stub(:open, open) do
        Citron::DraftGraph.stub(:new, ->(*, **) { Drafter.new }) do
          Citron::DFlash2.stub(:decode, decode) do
            cache.generate([1, 2, 3, 4, 5], 4, sampling: Citron::Sampling.new(temperature: 0), seed: 1, reuse: true) { }
            # The second request reuses the cached prefix; lookup still sees all of it.
            cache.generate([1, 2, 3, 4, 5, 6, 7], 4, sampling: Citron::Sampling.new(temperature: 0), seed: 1, reuse: true) { }
          end
        end
      end
    ensure
      cache&.close
    end
    assert_equal [1, 2, 3, 4, 5], seen[0].instance_variable_get(:@index).tokens
    assert_equal [1, 2, 3, 4, 5, 6, 7], seen[1].instance_variable_get(:@index).tokens
    assert_equal [nil, nil], seen[2..]
  end
end
