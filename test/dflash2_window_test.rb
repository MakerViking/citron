require 'minitest/autorun'
require_relative '../lib/citron/prompt_cache'

class DFlash2WindowTest < Minitest::Test
  COST = Citron::DFlash2::AdaptiveWindow::RDNA2_RELATIVE_COST

  # Draft rows over tokens 0 and 1. Row 0 is uniform; a later row is confident
  # (0.95 on token 0) after token 0 and uniform after token 1, so the next
  # row's confidence reveals the previous draw. The target is uniform.
  def lattice(width)
    ids = (0...16).to_a
    # 16 ids, then 16 logits for each predecessor slot (row 0 uses slot 0).
    uniform, confident = [0.0, 0.0] + [-40.0]*14, [3.0, 0.0] + [-40.0]*14
    first = (ids + uniform*16).pack('e*')
    later = (ids + confident + uniform*15).pack('e*')
    raw = first + later*(width-2)
    handle = Object.new
    handle.define_singleton_method(:lattice) { |_, _| raw }
    handle
  end

  def uniform_row = [0, 0.0, 1, 0.0].pack('L<eL<e')

  def setup
    @sampling = Citron::Sampling.new(temperature: 1, top_p: 1, presence_penalty: 0)
  end

  # Run rounds until two tokens follow the anchor; return them.
  def two_tokens(handle, policy, rng, draft_rng)
    out = []
    while out.size < 2
      proposals = Citron::DFlash2.propose(handle, 0, 0, 8, @sampling, draft_rng, 0.35, policy)
      rows = [uniform_row]*(proposals.size+1)
      good, token, = Citron::DFlash2.accept(proposals, rows, @sampling, rng)
      policy.observe(good, 0.001*COST[proposals.size]) if policy.respond_to?(:observe)
      @drafted << proposals.size if @drafted
      out.concat(proposals.first(good).map(&:first) << token)
    end
    out.first(2)
  end

  def joint(policy, trials: 4000)
    rng, draft_rng = Random.new(3), Random.new(4)
    counts = Hash.new(0)
    trials.times { counts[two_tokens(lattice(8), policy, rng, draft_rng)] += 1 }
    counts.transform_values { |n| n.fdiv(trials) }
  end

  def test_sampled_window_keeps_the_target_distribution
    @drafted = []
    freq = joint(Citron::DFlash2::SampledWindow.new(COST))
    [[0,0],[0,1],[1,0],[1,1]].each { |pair| assert_in_delta 0.25, freq.fetch(pair, 0), 0.03, pair.inspect }
    # Not vacuous: the policy drafts, and the window length varies.
    assert_operator @drafted.count(&:positive?), :>, @drafted.size/2
    assert_operator @drafted.uniq.size, :>, 2
  end

  # The same harness detects the bias of a window chosen after the draws:
  # keeping the first draft only when the next row is confident keeps it only
  # when it is token 0.
  def test_post_draw_choice_would_bias_sampling
    post = Object.new
    post.define_singleton_method(:choose) { |confidences, _| confidences[1] > 0.9 ? 1 : 0 }
    freq = joint(post, trials: 2000)
    assert_in_delta 0.75, freq.fetch([0,0], 0) + freq.fetch([0,1], 0), 0.04
  end

  class Spy < Citron::DFlash2::SampledWindow
    attr_reader :calls
    attr_accessor :rng
    def draw?(confidence, cutoff, remaining)
      (@calls ||= []) << [@rng.count, confidence, remaining]
      super
    end
  end

  class CountingRandom
    attr_reader :count
    def initialize(seed) = (@random, @count = Random.new(seed), 0)
    def rand
      @count += 1
      @random.rand
    end
  end

  def test_each_decision_precedes_its_draw_and_sees_only_its_own_q
    spy = Spy.new(COST)
    20.times do |round|
      spy.rng = CountingRandom.new(round)
      proposals = Citron::DFlash2.propose(lattice(8), 0, 0, 8, @sampling, spy.rng, 0.35, spy)
      calls = spy.calls.shift(spy.calls.size)
      # Row i is decided after exactly i draws, with the confidence of the q
      # that follows the previous draw.
      assert_equal calls.size, proposals.size < 7 ? proposals.size+1 : 7
      calls.each_with_index do |(draws, confidence, remaining), i|
        assert_equal [i, 7-i], [draws, remaining]
        expected = i.zero? || proposals[i-1][0] == 1 ? 0.5 : Math.exp(3)/(Math.exp(3)+1)
        assert_in_delta expected, confidence, 1e-6
      end
      spy.observe(proposals.size, 0.001*COST[proposals.size])
    end
  end

  def test_warm_up_follows_the_cutoff_rule
    window = Citron::DFlash2::SampledWindow.new(COST)
    phase = Citron::Sampling.new(temperature: 0.7, top_p: 1, presence_penalty: 0)
    handle = lattice(8)
    Citron::DFlash2::SampledWindow::WARMUP.times do |round|
      cutoff = round.even? ? 0.35 : 0.6
      expected = Citron::DFlash2.propose(handle, 0, 0, 8, phase, Random.new(round), cutoff)
      got = Citron::DFlash2.propose(handle, 0, 0, 8, phase, Random.new(round), cutoff, window)
      assert_equal expected, got
      window.observe(0, 0.001*COST[got.size])
    end
    assert_equal [0, 0], [window.shortened, window.lengthened]
  end

  def trained(cost = COST)
    window = Citron::DFlash2::SampledWindow.new(cost)
    Citron::DFlash2::SampledWindow::WARMUP.times do
      window.start_round
      # Cutoff 0: the warm-up draws both rows. 0.95 is accepted, 0.15 never.
      assert window.draw?(0.95, 0, 7)
      assert window.draw?(0.15, 0, 6)
      window.observe(1, 0.001*cost[2])
    end
    window
  end

  def test_learned_acceptance_drives_the_decision
    window = trained
    window.start_round
    assert window.draw?(0.95, 0.35, 7)
    refute window.draw?(0.15, 0, 6), 'a row that is never accepted is not worth its cost'
    # Above the cutoff and still stopped: counted as a shorter window.
    window.start_round
    assert window.draw?(0.95, 0.35, 7)
    shortened = window.shortened
    refute window.draw?(0.16, 0.1, 6)
    assert_equal shortened+1, window.shortened
  end

  def test_looks_past_an_expensive_width
    cost = [1.0, 1.1, 2.0, 2.0, 2.0, 2.0, 2.05, 2.1]
    window = trained(cost)
    window.start_round
    assert window.draw?(0.95, 0, 7)
    assert window.draw?(0.95, 0, 6), 'six more likely rows pay for the jump at width two'
    window.start_round
    assert window.draw?(0.95, 0, 2)
    refute window.draw?(0.95, 0, 1), 'one more row does not'
  end

  def test_observe_learns_only_up_to_the_first_rejection
    window = Citron::DFlash2::SampledWindow.new(COST)
    window.start_round
    [0.95, 0.15, 0.6].each { |p| assert window.draw?(p, 0, 7) }
    window.observe(1, 0.003)
    seen, hits = window.instance_variable_get(:@seen), window.instance_variable_get(:@hits)
    assert_equal [1.0, 1.0, 0.0], [seen[7], seen[1], seen[4]]
    assert_equal [1.0, 0.0], [hits[7], hits[1]]
    assert_in_delta 0.003, window.send(:cost, 3), 1e-12
    window.start_round
    3.times { window.draw?(0.95, 0, 7) }
    window.observe(3, 0.005)
    assert_in_delta 0.8*0.003+0.2*0.005, window.send(:cost, 3), 1e-12
  end

  def test_plain_fallback_runs_backs_off_and_probes
    window = Citron::DFlash2::SampledWindow.new(COST)
    poor = lambda do
      window.start_round
      window.observe(0, 0.010)
    end
    # Drafting yields 100 tokens/s; a plain step is assumed at 0.72 of a
    # width-one round (139 tokens/s) until one is measured.
    Citron::DFlash2::SampledWindow::FALLBACK_ROUNDS.times do
      refute window.plain?
      poor.call
    end
    16.times { assert window.plain? }
    16.times { refute window.plain?; poor.call }
    32.times { assert window.plain? }
    assert_equal 2, window.fallbacks
    # A new request measures drafting before any plain run.
    window.restart
    16.times { refute window.plain?; poor.call }
    assert window.plain?
    # Measured plain steps that are slower than drafting end the fallback.
    15.times { assert window.plain?; window.observe_plain(0.05) }
    16.times { refute window.plain?; poor.call }
    refute window.plain?
  end

  class Verifier
    attr_reader :position
    def initialize(row) = (@row, @position = row, 10)
    def step(_) = (@position += 1; @row)
    def verify(block, minimum_keep:) = [@row]*block.size
    def commit(n, defer:) = @position += n
  end

  def decode_tokens(adaptive, capacity)
    handle = lattice(8)
    handle.define_singleton_method(:flush_injection) { }
    handle.define_singleton_method(:inject) { |*, **| }
    out = []
    Citron::Vocab.stub(:eog?, false) do
      Citron::DFlash2.decode(Verifier.new(uniform_row), handle, nil, 0, 24, capacity, 8, @sampling,
                             Random.new(5), Random.new(6), 0.35, adaptive) { |id| out << id }
    end
    out
  end

  # --no-dflash2-adaptive passes false: the cutoff rule, with no policy object,
  # on both the drafting and the near-capacity paths.
  def test_decode_without_a_policy
    [1000, 30].each do |capacity|
      expected = decode_tokens(nil, capacity)
      assert_equal 24, expected.size
      assert_equal expected, decode_tokens(false, capacity)
    end
  end

  def test_greedy_window_never_falls_back
    refute Citron::DFlash2::AdaptiveWindow.new(COST).plain?
  end

  def test_policy_follows_the_sampling
    assert_instance_of Citron::DFlash2::AdaptiveWindow, Citron::DFlash2.window(Citron::Sampling.new(temperature: 0))
    assert_instance_of Citron::DFlash2::SampledWindow, Citron::DFlash2.window(Citron::Sampling.new(temperature: 0.7))
    thinking = Citron::Sampling.new(temperature: 0, reasoning_temperature: 1)
    Citron::Vocab.stub(:tokens, ->(_, text) { {'<think>' => [90], '</think>' => [91]}.fetch(text) }) do
      thinking = thinking.for_generation(nil, [90])
    end
    assert_instance_of Citron::DFlash2::SampledWindow, Citron::DFlash2.window(thinking)
  end

  def generate_options(sampling, **options)
    seen = nil
    capture = ->(*_, adaptive:, **) { seen = adaptive }
    Citron::Generation.stub(:speculative, capture) do
      Citron::Generation.generate(nil, nil, [1, 2, 3], 4, sampling: sampling, capacity: 64, draft: 'draft.gguf',
                                  prefill_batch: 8, **options)
    end
    seen
  end

  def test_cli_defaults_to_the_adaptive_window_for_sampling_too
    assert_equal true, generate_options(Citron::Sampling.new(temperature: 0.7))
    assert_equal true, generate_options(Citron::Sampling.new(temperature: 0))
    assert_equal true, generate_options(Citron::Sampling.new(temperature: 0.7), dflash2_adaptive: true)
    assert_equal false, generate_options(Citron::Sampling.new(temperature: 0.7), dflash2_adaptive: false)
  end

  class Target < Struct.new(:tokens)
    def position = tokens.size
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n, _) = tokens.slice!(n..)
    def transfer_kv(n, data = nil) = data ? nil : tokens.first(n)
    def draft_buffers = nil
    def select_head(_candidates, _sampling) = nil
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

  # Greedy choices on the 6900 XT table, with a normal or a slow first round
  # (the slow start that used to lock the window on one width).
  def greedy_choices(cost, first_seconds, **options)
    rounds = Random.new(3).then { |r| Array.new(300) { [Array.new(7) { r.rand }, r.rand(8)] } }
    jitter = Random.new(5)
    window = Citron::DFlash2::AdaptiveWindow.new(cost, **options)
    rounds.each_with_index.map do |(confidences, match), i|
      n = window.choose(confidences, 0.35)
      window.observe([n, match].min, i.zero? ? first_seconds : 0.01*cost[n]*(0.5+jitter.rand))
      n
    end
  end

  def test_greedy_choice_ignores_round_seconds_on_the_rdna2_table
    assert_equal greedy_choices(COST, 0.01), greedy_choices(COST, 0.045)
    # The clock-learned costs (kept for the 7900 XTX table) do see the slow start.
    refute_equal greedy_choices(COST, 0.01, clock: true), greedy_choices(COST, 0.045, clock: true)
    xtx = Citron::DFlash2::AdaptiveWindow::RELATIVE_COST
    refute_equal greedy_choices(xtx, 0.01), greedy_choices(xtx, 0.045)
  end

  def test_server_passes_the_policy_of_the_request
    policies = []
    decode = ->(*args, &_) { policies << args[11] }
    cache = Citron::PromptCache.new(nil, nil, 4096, draft: 'draft.gguf')
    open = ->(*, **, &ready) { ready.call(Target.new([])) }
    Citron::Qwen4Verifier.stub(:open, open) do
      Citron::DraftGraph.stub(:new, ->(*, **) { Drafter.new }) do
        Citron::DFlash2.stub(:decode, decode) do
          sampled = Citron::Sampling.new(temperature: 0.7, top_p: 1, presence_penalty: 0)
          cache.generate([1, 2, 3], 4, sampling: sampled, seed: 1, reuse: false) { }
          cache.generate([1, 2, 3], 4, sampling: sampled, seed: 1, reuse: false) { }
          cache.generate([1, 2, 3], 4, sampling: Citron::Sampling.new(temperature: 0), seed: 1, reuse: false) { }
        end
      end
    end
    assert_instance_of Citron::DFlash2::SampledWindow, policies[0]
    assert_same policies[0], policies[1], 'the sampled policy keeps learning across requests on one graph'
    assert_instance_of Citron::DFlash2::AdaptiveWindow, policies[2]
  ensure
    cache&.close
  end
end
