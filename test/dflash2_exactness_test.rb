require 'minitest/autorun'
require_relative 'dflash2_exactness_support'

# Fast version of diagnostics/check-dflash2-exactness (Bragi settings only).
# A candidate pre-draw policy can be added without editing this file:
#   DFLASH2_POLICY='Citron::DFlash2::Foo.new' [DFLASH2_POLICY_REQUIRE=file.rb]
#   [DFLASH2_PROPOSER=direct] ruby -Ilib test/dflash2_exactness_test.rb
class DFlash2ExactnessTest < Minitest::Test
  E = Citron::DFlash2Exactness
  SAMPLES = 12_000
  ALPHA = 1e-3

  def setup
    @world, @n = E.worlds.fetch('bragi')
    @law = @world.exact(@n)
  end

  def check(runner, samples: SAMPLES, seed: 1) = E.check(@world, runner, samples: samples, n: @n, seed: seed, law: @law)

  def assert_exact(runner, label)
    r = check(runner)
    assert_operator r[:p], :>=, ALPHA, "#{label}: G=#{r[:g].round(1)} df=#{r[:df]} TV=#{r[:tv].round(4)} stats=#{r[:stats]}"
    r
  end

  def test_g_test_p_values
    assert_in_delta 0.05, E::Stats.chi2_sf(3.841459, 1), 1e-6
    assert_in_delta 0.05, E::Stats.chi2_sf(18.307038, 10), 1e-6
    assert_in_delta 0.5, E::Stats.chi2_sf(99.334129, 100), 1e-6
    assert_in_delta 1.0, @law.values.sum, 1e-12
  end

  # The fake lattice must be read the way propose reads it: proposal i+1's
  # q follows from the logits stored after proposal i's slot.
  def test_lattice_layout_matches_propose
    proposals = Citron::DFlash2.propose(E::Handle.new(@world), 0, @world.anchor, E::WIDTH, @world.sampling, Random.new(3), 0)
    assert_equal E::WIDTH-1, proposals.size
    raw = @world.lattice(0, @world.anchor)
    proposals.each_cons(2).with_index do |((id, _), (_, q)), i|
      ids = raw.byteslice((i+1)*E::ROW_BYTES, 64).unpack('e16').map(&:to_i)
      previous = raw.byteslice(i*E::ROW_BYTES, 64).unpack('e16').map(&:to_i)
      logits = raw.byteslice((i+1)*E::ROW_BYTES+64*(1+previous.index(id)), 64).unpack('e16')
      assert_equal Citron::Sampling.distribution(ids, logits, @world.sampling.temperature), q
    end
  end

  def test_plain_sampling_matches_the_exact_law
    assert_exact E::Runner.new(@world, :plain), 'plain'
  end

  def test_fixed_cutoff_is_exact_and_matches_decode_and_the_policy_gate
    reference = assert_exact(E::Runner.new(@world, :cutoff), 'cutoff')
    assert_operator reference[:stats][:proposed], :>, 3*reference[:stats][:rounds], 'the world should draft several tokens per round'
    assert_equal reference[:trace], check(E::DecodeRunner.new(@world))[:trace], 'DFlash2.decode differs from the harness loop'
    assert_equal reference[:trace], check(E::Runner.new(@world, :pre_draw, policy: E::Cutoff.new))[:trace],
                 'the pre-draw gate does not reproduce the cutoff'
  end

  # Negative control: choosing the window after the draws must be caught,
  # otherwise the passes above prove nothing.
  def test_post_draw_window_is_detected
    r = check(E::Runner.new(@world, :post_draw, policy: E::Lookahead.new))
    assert_operator r[:p], :<, 1e-6, "lookahead bias not detected: G=#{r[:g]} df=#{r[:df]}"
  end

  def test_pre_draw_policies_are_exact
    r = assert_exact(E::Runner.new(@world, :pre_draw, policy: E::StandIn.new), 'stand-in')
    assert_operator r[:stats][:rounds], :>, 0
    assert_exact E::Runner.new(@world, :pre_draw, policy: E::Erratic.new), 'erratic'
  end

  # The real sampled policy, through the real propose and with plain? asked
  # before each round, emits the target law; the real DFlash2.decode loop
  # (virtual clock) reproduces that run draw for draw, fallback included.
  def test_sampled_window_is_exact_and_matches_decode
    r = assert_exact(E::Runner.new(@world, :window, policy: E::SW.new(E::COSTS)), 'SampledWindow')
    assert_operator r[:stats][:proposed], :>, 2*r[:stats][:rounds], 'the window should draft'
    assert_equal r[:trace], check(E::ClockedDecodeRunner.new(@world))[:trace], 'DFlash2.decode differs from the harness loop'
    r = assert_exact(E::Runner.new(@world, :window, policy: E::SW.new(E::COSTS), timing: E::TOKEN_TIMING), 'token timing')
    assert_operator r[:stats][:rounds], :>, 0
  end

  def test_sampled_window_fallback_is_exact
    world, n = E.adversarial_worlds.fetch('disjoint')
    law = world.exact(n)
    runner = E::Runner.new(world, :window, policy: E::SW.new(E::COSTS))
    r = E.check(world, runner, samples: 6000, n: n, seed: 2, law: law)
    assert_operator r[:p], :>=, ALPHA, "fallback: G=#{r[:g].round(1)} df=#{r[:df]} stats=#{r[:stats]}"
    assert_operator r[:stats][:plain], :>, r[:stats][:rounds], 'the fallback should run plain steps'
    decode = E.check(world, E::ClockedDecodeRunner.new(world), samples: 6000, n: n, seed: 2, law: law)
    assert_equal r[:trace], decode[:trace], 'DFlash2.decode fallback differs from the harness loop'
    world, n = E.worlds.fetch('bragi')
    border = E::SW.new(E::COSTS).tap { |w| w.observe_plain(E::BORDERLINE_PLAIN) }
    r = check(E::ClockedDecodeRunner.new(world, policy: border, plain_seconds: E::BORDERLINE_PLAIN, timing: E::TOKEN_TIMING))
    assert_operator r[:p], :>=, ALPHA, "borderline: G=#{r[:g].round(1)} df=#{r[:df]} stats=#{r[:stats]}"
    assert_operator border.fallbacks, :>, 5, 'the borderline policy should switch repeatedly'
  end

  def test_policy_from_environment
    skip 'set DFLASH2_POLICY to check a candidate policy' unless ENV['DFLASH2_POLICY']
    require File.expand_path(ENV['DFLASH2_POLICY_REQUIRE']) if ENV['DFLASH2_POLICY_REQUIRE']
    proposer = E::PROPOSERS.fetch(ENV.fetch('DFLASH2_PROPOSER', 'gate').to_sym)
    policy = TOPLEVEL_BINDING.eval(ENV['DFLASH2_POLICY'])
    r = assert_exact(E::Runner.new(@world, :pre_draw, policy: policy, proposer: proposer), ENV['DFLASH2_POLICY'])
    assert_operator r[:stats][:rounds], :>, 0, 'the policy never drafted'
  end
end
