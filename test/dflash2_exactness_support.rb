require_relative '../lib/citron/dflash2'

module Citron
  # CPU-only Monte Carlo harness that checks whether DFlash2 sampling with a
  # given proposal-stopping policy emits exactly the target distribution.
  #
  # It runs the real DFlash2.propose, DFlash2.accept and Sampling against a
  # synthetic world: a fake drafter whose lattice has the byte layout propose
  # reads, and a fake verifier whose rows are the (id, logit) pairs
  # Sampling#target reads. The target is an order-2 model over a tiny
  # vocabulary with a presence penalty; the drafter is a deliberately wrong
  # order-1 model that only covers 16 of the tokens, is sharp after some
  # predecessors and flat after others, and ignores the penalty.
  #
  # The exact law of the first N emitted tokens follows from the same packed
  # rows and the same Sampling#target, so any deviation is the sampler's.
  #
  # Pre-draw policies (the candidate fix) implement
  #   continue?(confidence, index) -> bool  # before drawing proposal `index`
  #   observe(accepted, seconds)            # after each drafted round
  # and optionally
  #   draft? -> bool                        # before each round; false = plain step
  #   observe_plain(seconds)                # after a plain step
  # Only information available before a draw may reach continue?/draft?,
  # which the interface enforces: the harness never shows a policy a token.
  module DFlash2Exactness
    WIDTH = 8
    LATTICE = 16
    ROW_BYTES = 64*(1+LATTICE)
    # Synthetic round cost: whole round incl. drafting, RDNA2 table.
    UNIT_SECONDS = 9.7e-3
    PLAIN_SECONDS = 6.97e-3
    COSTS = DFlash2::AdaptiveWindow::RDNA2_RELATIVE_COST

    def self.round_seconds(proposals, costs = COSTS) = UNIT_SECONDS*costs.fetch(proposals)

    # DFlash2.decode asks the native Vocab.eog?; the fake vocabulary has none.
    VOCAB = Object.new.freeze
    module NoEog
      def eog?(vocab, id) = vocab.equal?(VOCAB) ? false : super
    end
    Vocab.singleton_class.prepend(NoEog)

    class World
      attr_reader :sampling, :vocab_size, :prompt, :anchor, :name

      def initialize(name:, sampling:, seed: 7, vocab_size: 20, prompt: [1, 2], anchor: 3,
                     target_scale: 2.0, draft_noise: 1.5, sharp: 3.0, flat: 0.25, trigram: 0.6)
        @name, @sampling, @vocab_size, @prompt, @anchor = name, sampling, vocab_size, prompt, anchor
        r = Random.new(seed)
        gauss = -> { Math.sqrt(-2*Math.log(1-r.rand))*Math.cos(2*Math::PI*r.rand) }
        @bigram = Array.new(vocab_size) { Array.new(vocab_size) { target_scale*gauss.() } }
        @trigram = Array.new(vocab_size) { Array.new(vocab_size) { trigram*target_scale*gauss.() } }
        # Drafter rows cover the first 16 tokens only, in a different order
        # per lattice row, so predecessor indices really go through the ids.
        covered = (0...vocab_size).to_a.shuffle(random: r).first(LATTICE)
        @row_ids = Array.new(WIDTH-1) { covered.shuffle(random: r) }
        scale = Array.new(vocab_size) { |t| t.even? ? sharp : flat }
        @draft = Array.new(vocab_size) do |prev|
          Array.new(vocab_size) { |t| scale[prev]*(@bigram[prev][t]+draft_noise*gauss.()) }
        end
        @rows = {}
        @lattices = {}
      end

      # Verifier row for the token after `history`: top-k (id, logit) pairs by
      # descending penalized logit, as the GPU selection hands them over.
      def row(history)
        last, prev = history[-1], history[-2]
        seen = history.last(Sampling::HISTORY).uniq
        key = [last, prev, seen.sum { |t| 1 << t }]
        @rows[key] ||= begin
          logits = Array.new(@vocab_size) do |t|
            v = @bigram[last][t]+(prev ? @trigram[prev][t] : 0.0)
            seen.include?(t) ? v-@sampling.presence_penalty : v
          end
          top = (0...@vocab_size).sort_by { |t| [-logits[t], t] }.first(@sampling.top_k)
          top.flat_map { |t| [t, logits[t]] }.pack('L<e'*top.size)
        end
      end

      # Drafter lattice for the round after `anchor`; propose reads row i's
      # ids at i*1088 and the logits after predecessor slot j at i*1088+64*(1+j).
      def lattice(_pos, anchor)
        @lattices[anchor] ||= @row_ids.each_with_index.map do |ids, i|
          predecessors = i.zero? ? [anchor]*LATTICE : @row_ids[i-1]
          ids.pack('e16')+predecessors.map { |prev| ids.map { |t| @draft[prev][t] }.pack('e16') }.join
        end.join
      end

      # Exact law of the first n emitted tokens (after the anchor).
      def exact(n)
        law = {}
        walk = lambda do |history, prefix, prob, sampling|
          if prefix.size == n
            law[prefix] = prob
            return
          end
          sampling.target(row(history)).each do |t, p|
            walk.(history+[t], prefix+[t], prob*p, sampling.after_token(t)) if p.positive?
          end
        end
        walk.(@prompt+[@anchor], [], 1.0, @sampling.after_token(@anchor))
        law
      end
    end

    # Fake drafter handle; propose only calls lattice.
    class Handle
      def initialize(world) = @world = world
      def lattice(pos, anchor) = @world.lattice(pos, anchor)
      def inject(*, **) = nil
      def flush_injection = nil
    end

    # Fake verifier with the interface DFlash2.decode uses.
    class Verifier
      def initialize(world)
        @world, @history = world, world.prompt.dup
      end

      def position = @history.size

      def step(token)
        @history << token
        @world.row(@history)
      end

      def verify(block, minimum_keep: 1)
        @block = block
        Array.new(block.size) { |i| @world.row(@history+block[0..i]) }
      end

      def commit(n, defer: false) = @history.concat(@block.first(n))
    end

    # Plugs a pre-draw policy into the unmodified DFlash2.propose through its
    # min_confidence argument: propose tests `confidence < min_confidence`
    # before Sampling.draw, and Float#< asks coerce, which asks the policy.
    class Gate
      def initialize(policy) = @policy = policy
      def start_round = @index = 0
      def positive? = true

      def coerce(confidence)
        go = @policy.continue?(confidence, @index)
        @index += 1
        go ? [1.0, 0.0] : [0.0, 1.0]
      end
    end

    PROPOSERS = {
      # Works with the current propose signature (no changes needed).
      gate: lambda do |handle, pos, anchor, sampling, rng, policy|
        gate = Gate.new(policy)
        gate.start_round
        DFlash2.propose(handle, pos, anchor, WIDTH, sampling, rng, gate)
      end,
      # For a propose that takes the policy as its eighth argument.
      direct: lambda do |handle, pos, anchor, sampling, rng, policy|
        DFlash2.propose(handle, pos, anchor, WIDTH, sampling, rng, 0.35, policy)
      end
    }.freeze

    # Run one generation and return the first n tokens after the anchor.
    # mode: :plain, :cutoff, :post_draw (policy answers choose/observe and is
    # passed as propose's `adaptive`), :pre_draw (policy as documented above).
    class Runner
      attr_reader :stats

      # costs: relative round cost table of the simulated card, which sets
      # the synthetic seconds handed to observe.
      # mode :window runs the real DFlash2::SampledWindow as propose's
      # `adaptive`, asking plain? before each round as DFlash2.decode does.
      # timing: optional ->(proposals, drafts) { seconds } for drafted rounds.
      def initialize(world, mode, policy: nil, cutoff: 0.35, proposer: PROPOSERS[:gate], costs: COSTS,
                     plain_seconds: PLAIN_SECONDS, timing: nil)
        @world, @mode, @policy, @cutoff, @proposer, @costs = world, mode, policy, cutoff, proposer, costs
        @plain_seconds, @timing = plain_seconds, timing
        @handle = Handle.new(world)
        @stats = Hash.new(0)
      end

      def sample(n, rng, draft_rng)
        history = @world.prompt+[@world.anchor]
        anchor = @world.anchor
        sampling = @world.sampling
        out = []
        while out.size < n
          sampling = sampling.after_token(anchor)
          if @mode == :plain || (@mode == :pre_draw && @policy.respond_to?(:draft?) && !@policy.draft?) ||
             (@mode == :window && @policy.plain?)
            anchor = sampling.sample(@world.row(history), rng)
            @policy.observe_plain(@plain_seconds) if %i[pre_draw window].include?(@mode) && @policy.respond_to?(:observe_plain)
            history << anchor
            out << anchor
            @stats[:plain] += 1
            next
          end
          proposals = propose(history.size, anchor, sampling, draft_rng)
          drafts = proposals.map(&:first)
          rows = Array.new(proposals.size+1) { |i| @world.row(history+drafts.first(i)) }
          good, anchor, sampling = DFlash2.accept(proposals, rows, sampling, rng)
          seconds = @timing ? @timing.(proposals.size, drafts) : DFlash2Exactness.round_seconds(proposals.size, @costs)
          @policy.observe(good, seconds) if @policy
          step = drafts.first(good)+[anchor]
          history.concat(step)
          out.concat(step)
          @stats[:rounds] += 1
          @stats[:proposed] += proposals.size
          @stats[:accepted] += good
        end
        out.first(n)
      end

      private

      def propose(pos, anchor, sampling, rng)
        case @mode
        when :cutoff then DFlash2.propose(@handle, pos, anchor, WIDTH, sampling, rng, @cutoff)
        when :post_draw then DFlash2.propose(@handle, pos, anchor, WIDTH, sampling, rng, @cutoff, @policy)
        when :pre_draw then @proposer.call(@handle, pos, anchor, sampling, rng, @policy)
        when :window then DFlash2.propose(@handle, pos, anchor, WIDTH, sampling, rng, @cutoff, @policy)
        else raise ArgumentError, "unknown mode #{@mode}"
        end
      end
    end

    # The real DFlash2.decode loop over the fake verifier and drafter, with
    # the fixed cutoff or whatever object decode accepts as `adaptive` (it
    # times rounds with the wall clock, so such runs are not reproducible).
    # lookup: optional ->(prompt) { a fresh DFlash2::LookupWindow } per sample.
    class DecodeRunner
      attr_reader :stats

      def initialize(world, confidence: 0.35, adaptive: nil, lookup: nil)
        @world, @confidence, @adaptive, @lookup = world, confidence, adaptive, lookup
        @stats = Hash.new(0)
      end

      def sample(n, rng, draft_rng)
        v = Verifier.new(@world)
        out = []
        lookup = @lookup&.call(@world.prompt)
        rounds, _, proposed, accepted, = DFlash2.decode(v, Handle.new(@world), VOCAB, @world.anchor, n+1, 1 << 20, WIDTH,
                                                        @world.sampling, rng, draft_rng, @confidence, @adaptive,
                                                        lookup: lookup) { |id| out << id }
        @stats[:rounds] += rounds
        @stats[:proposed] += proposed
        @stats[:accepted] += accepted
        if lookup
          @stats[:lookup_rounds] += lookup.rounds
          @stats[:lookup_accepted] += lookup.accepted
        end
        out.drop(1)
      end
    end

    # Negative control: keep draft x_i only if the drafter is confident about
    # the position AFTER it. That confidence depends on x_i itself, so the
    # retained draws no longer follow q and the output must be biased.
    class Lookahead
      def choose(confidences, cutoff)
        (1...confidences.size).find { |j| confidences[j] < cutoff }&.-(1) || confidences.size
      end

      def observe(_accepted, _seconds) = nil
    end

    # Stand-in pre-draw policy: the fixed cutoff during warm-up, then a
    # learned acceptance per confidence bucket against the learned marginal
    # round cost, plus a history-based switch to plain steps.
    class StandIn
      attr_reader :plain_steps, :draft_rounds

      def initialize(cutoff: 0.35, costs: COSTS, warmup: 12, plain_burst: 8)
        @cutoff, @costs, @warmup, @plain_burst = cutoff, costs, warmup, plain_burst
        @hits = Array.new(8, 0.0)
        @seen = Array.new(8, 0.0)
        @cost = Array.new(8)
        @rounds = @plain_left = @plain_steps = @draft_rounds = 0
        @rate = nil
      end

      def draft?
        return true if @rounds < @warmup || @rate.nil? || @rate >= 1.0/PLAIN_SECONDS
        if @plain_left.positive?
          @plain_left -= 1
          return false
        end
        @plain_left = @plain_burst
        true
      end

      def observe_plain(_seconds) = @plain_steps += 1

      def continue?(confidence, index)
        if index.zero?
          @selected = []
          @survival = 1.0
          @expected = 1.0
        end
        go = if @rounds < @warmup
               confidence >= @cutoff
             else
               bin = bucket(confidence)
               a = (@hits[bin]+4*confidence)/(@seen[bin]+4)
               gain = @expected+@survival*a
               gain/cost(index+1) > @expected/cost(index)
             end
        return false unless go
        @selected << confidence
        unless @rounds < @warmup
          @survival *= (@hits[bucket(confidence)]+4*confidence)/(@seen[bucket(confidence)]+4)
          @expected += @survival
        end
        true
      end

      def observe(accepted, seconds)
        n = (@selected ||= []).size
        @cost[n] = @cost[n] ? 0.8*@cost[n]+0.2*seconds : seconds
        rate = (accepted+1)/seconds
        @rate = @rate ? 0.9*@rate+0.1*rate : rate
        @rounds += 1
        @draft_rounds += 1
        @hits.map! { |v| v*0.97 }
        @seen.map! { |v| v*0.97 }
        @selected.first(accepted+1).each_with_index do |p, i|
          @seen[bucket(p)] += 1
          @hits[bucket(p)] += 1 if i < accepted
        end
        @selected = []
      end

      private

      def bucket(p) = [(p*8).to_i, 7].min
      def cost(n) = @cost[n] || UNIT_SECONDS*@costs.fetch(n)
    end

    # Positive control for "any stopping time is fine": an erratic,
    # non-monotone rule with its own randomness and history dependence.
    class Erratic
      def initialize(seed = 99)
        @rng = Random.new(seed)
        @last = 0
      end

      def continue?(confidence, index)
        index.zero? || @rng.rand < (Math.sin(17*confidence+@last).abs*0.9)
      end

      def observe(accepted, _seconds) = @last = accepted
    end

    module Stats
      module_function

      # G-test of observed counts against the exact law; cells with expected
      # count below `min_expected` are pooled. Returns a result hash.
      def g_test(counts, law, samples, min_expected: 5.0)
        impossible = counts.keys.reject { |k| law.key?(k) }
        g = 0.0
        df = -1
        pooled_e = pooled_o = 0.0
        tv = 0.0
        worst = [0.0, nil]
        law.each do |cell, p|
          e = p*samples
          o = counts.fetch(cell, 0)
          tv += (o.to_f/samples-p).abs
          z = (o-e)/Math.sqrt(e*(1-p)) if e.positive?
          worst = [z.abs, cell] if z && z.abs > worst[0]
          if e < min_expected
            pooled_e += e
            pooled_o += o
            next
          end
          g += 2*o*Math.log(o/e) if o.positive?
          df += 1
        end
        if pooled_e.positive?
          g += 2*pooled_o*Math.log(pooled_o/pooled_e) if pooled_o.positive?
          df += 1
        end
        p_value = impossible.empty? ? chi2_sf(g, df) : 0.0
        {g: g, df: df, p: p_value, tv: tv/2, impossible: impossible.size, worst_z: worst[0], worst_cell: worst[1]}
      end

      def chi2_sf(x, k)
        return 1.0 if x <= 0
        gammq(k/2.0, x/2.0)
      end

      # Regularized upper incomplete gamma Q(a, x) (Numerical Recipes).
      def gammq(a, x)
        gln = Math.lgamma(a)[0]
        if x < a+1
          ap, sum = a, 1.0/a
          del = sum
          500.times do
            ap += 1
            del *= x/ap
            sum += del
            break if del.abs < sum.abs*1e-15
          end
          1.0-sum*Math.exp(-x+a*Math.log(x)-gln)
        else
          b = x+1-a
          c = 1.0/1e-300
          d = 1.0/b
          h = d
          (1..500).each do |i|
            an = -i*(i-a)
            b += 2
            d = an*d+b
            d = 1e-300 if d.abs < 1e-300
            c = b+an/c
            c = 1e-300 if c.abs < 1e-300
            d = 1.0/d
            del = d*c
            h *= del
            break if (del-1).abs < 1e-15
          end
          Math.exp(-x+a*Math.log(x)-gln)*h
        end
      end
    end

    # The fixed cutoff written as a pre-draw policy. Through the gate it must
    # reproduce the :cutoff runner draw for draw (a plumbing check).
    class Cutoff
      def initialize(cutoff = 0.35) = @cutoff = cutoff
      def continue?(confidence, _index) = confidence >= @cutoff
      def observe(_accepted, _seconds) = nil
    end

    # Draw `samples` generations and G-test their first n tokens against the
    # exact law. `trace` identifies the exact sample sequence.
    def self.check(world, runner, samples:, n:, seed:, law: world.exact(n))
      rng, draft_rng = Random.new(seed), Random.new(seed ^ 0x85ebca6b)
      counts = Hash.new(0)
      trace = []
      samples.times do
        prefix = runner.sample(n, rng, draft_rng)
        counts[prefix] += 1
        trace << prefix
      end
      Stats.g_test(counts, law, samples).merge(stats: runner.stats.dup, trace: trace.hash)
    end

    BRAGI = {reasoning: 'off', temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5}.freeze

    # name => [World, prefix length]. Bragi settings over a drafter that
    # roughly tracks the target (about 4 proposals and 35-45% acceptance per
    # round); a badly mismatched drafter at temperature 1 with a binding
    # top-k; and a trap: the drafter is very flat after odd tokens (the
    # anchor is odd) and sharp after even ones, so a window chosen after the
    # draws keeps the first draft mostly when it leads into a confident
    # chain. That is where AdaptiveWindow#choose with the 7900 XTX cost table
    # (cheap 2nd-3rd and 6th-7th proposals) shows its bias.
    def self.worlds
      {
        'bragi' => [World.new(name: 'bragi', sampling: Sampling.new(**BRAGI),
                              draft_noise: 0.3, sharp: 1.3, flat: 0.6, trigram: 0.15, target_scale: 3.0), 5],
        'mismatch' => [World.new(name: 'mismatch', seed: 11,
                                 sampling: Sampling.new(temperature: 1.0, top_p: 0.95, top_k: 6, presence_penalty: 0.0),
                                 draft_noise: 0.7, sharp: 2.0, flat: 0.3), 4],
        'trap' => [World.new(name: 'trap', sampling: Sampling.new(**BRAGI, presence_penalty: 0.0),
                             draft_noise: 0.2, sharp: 2.0, flat: 0.15, trigram: 0.1, target_scale: 3.0), 4]
      }
    end

    AW = DFlash2::AdaptiveWindow

    # name => [expectation, runner factory]. :exact must pass the G-test,
    # :biased must fail it, :info is reported only.
    def self.variants(policy: nil, proposer: PROPOSERS[:gate])
      v = {
        'a plain' => [:exact, ->(w) { Runner.new(w, :plain) }],
        'b cutoff' => [:exact, ->(w) { Runner.new(w, :cutoff) }],
        'b cutoff decode' => [:exact, ->(w) { DecodeRunner.new(w) }],
        'b cutoff policy' => [:exact, ->(w) { Runner.new(w, :pre_draw, policy: Cutoff.new) }],
        'c lookahead' => [:biased, ->(w) { Runner.new(w, :post_draw, policy: Lookahead.new) }],
        'c adaptive 7900xtx' => [:info, ->(w) { Runner.new(w, :post_draw, policy: AW.new(AW::RELATIVE_COST), costs: AW::RELATIVE_COST) }],
        'c adaptive rdna2' => [:info, ->(w) { Runner.new(w, :post_draw, policy: AW.new(AW::RDNA2_RELATIVE_COST)) }],
        'd stand-in' => [:exact, ->(w) { Runner.new(w, :pre_draw, policy: StandIn.new) }],
        'd erratic' => [:exact, ->(w) { Runner.new(w, :pre_draw, policy: Erratic.new) }]
      }
      v['d policy'] = [:exact, ->(w) { Runner.new(w, :pre_draw, policy: policy.call, proposer: proposer) }] if policy
      v
    end
  end
end

module Citron
  # Checks of the real sampled policy (DFlash2::SampledWindow) and adversarial
  # worlds for it.
  module DFlash2Exactness
    SW = DFlash2::SampledWindow

    # DFlash2.decode times rounds and plain steps with CLOCK_MONOTONIC. While
    # VirtualClock.now is set, that clock reads the virtual time instead, which
    # the clocked verifier advances by a synthetic cost per forward.
    module VirtualClock
      class << self
        attr_accessor :now
      end

      def clock_gettime(id, *rest)
        now = VirtualClock.now
        now && id == Process::CLOCK_MONOTONIC && rest.empty? ? now : super
      end
    end
    Process.singleton_class.prepend(VirtualClock)

    class ClockedVerifier < Verifier
      def initialize(world, timing, plain_seconds)
        super(world)
        @timing, @plain_seconds = timing, plain_seconds
      end

      def step(token)
        VirtualClock.now += @plain_seconds
        super
      end

      def verify(block, minimum_keep: 1)
        VirtualClock.now += @timing.(block.size-1, block.drop(1))
        super
      end
    end

    # The real DFlash2.decode loop (including its plain-step fallback) with
    # the real SampledWindow, timed by the virtual clock. The policy carries
    # over between samples like the server's per-graph window.
    class ClockedDecodeRunner
      attr_reader :stats, :policy

      def initialize(world, policy: SW.new(COSTS), timing: ->(k, _) { DFlash2Exactness.round_seconds(k) },
                     plain_seconds: PLAIN_SECONDS, restart: false, lookup: nil)
        @world, @policy, @timing, @plain_seconds, @restart, @lookup = world, policy, timing, plain_seconds, restart, lookup
        @stats = Hash.new(0)
        @now = 0.0
      end

      def sample(n, rng, draft_rng)
        v = ClockedVerifier.new(@world, @timing, @plain_seconds)
        out = []
        @policy.restart if @restart
        lookup = @lookup&.call(@world.prompt)
        VirtualClock.now = @now
        rounds, _, proposed, accepted, _, plain, = DFlash2.decode(v, Handle.new(@world), VOCAB, @world.anchor, n+1, 1 << 20, WIDTH,
                                                                  @world.sampling, rng, draft_rng, 0.35, @policy,
                                                                  lookup: lookup) { |id| out << id }
        @stats[:rounds] += rounds
        @stats[:proposed] += proposed
        @stats[:accepted] += accepted
        @stats[:plain] += plain
        @stats[:lookup_rounds] += lookup.rounds if lookup
        out.drop(1)
      ensure
        @now = VirtualClock.now
        VirtualClock.now = nil
      end
    end

    # Negative control built from the real policy: SampledWindow's own draw?
    # rule, but applied after all draws and fed the confidence of the row
    # AFTER each draft (which depends on the draft). Exactly the mistake a
    # post-draw implementation of the policy would make.
    class PostDrawWindow
      def initialize(costs = COSTS) = @window = SW.new(costs)
      def plain? = @window.plain?
      def observe_plain(seconds) = @window.observe_plain(seconds)
      def observe(accepted, seconds) = @window.observe(accepted, seconds)

      def choose(confidences, cutoff)
        @window.start_round
        n = confidences.size
        (0...n).take_while { |i| @window.draw?(confidences[i+1] || confidences[i], cutoff, n-i) }.size
      end
    end

    # Timing that depends on the drafted token values (e.g. MoE routing), so
    # the learned state is strongly correlated with past tokens.
    TOKEN_TIMING = ->(k, drafts) { UNIT_SECONDS*COSTS.fetch(k)*(1+0.6*drafts.count(&:even?)) }
    # Plain steps far cheaper than a round, so the fallback switches often.
    CHEAP_PLAIN = 2.0e-3
    BORDERLINE_PLAIN = 6.0e-3
    # Worlds where a negative control cannot show bias: the output cannot
    # depend on the window (every draft is rejected into the full target, or
    # the target is one-hot), the drafter is confident everywhere so a post-
    # draw rule sees no signal, or (topk2) the lookahead never drafts.
    BLIND = {'c post-draw window' => %w[disjoint topk1 peaked],
             'c lookahead' => %w[disjoint topk1 peaked topk2]}.freeze

    # The target puts its mass on the tokens the drafter never proposes.
    class DisjointWorld < World
      def initialize(**kw)
        super
        @uncovered = (0...@vocab_size).to_a-@row_ids.first
      end

      def row(history)
        @disjoint ||= {}
        @disjoint[history.last(2)+[history.last(Sampling::HISTORY).uniq.sort]] ||= begin
          ids, logits = super.unpack('L<e'*@sampling.top_k).each_slice(2).to_a.transpose
          logits = ids.zip(logits).map { |t, v| @uncovered.include?(t) ? v+12.0 : v }
          ids.zip(logits).sort_by { |t, v| [-v, t] }.flatten.pack('L<e'*ids.size)
        end
      end
    end

    # Sampled thinking phase that switches at `end_token` to an answer phase.
    def self.phased(answer, reasoning_temperature, end_token)
      answer.dup.tap { |s| s.instance_variable_set(:@reasoning_temperature, reasoning_temperature) }
            .send(:start_thinking, answer, end_token)
    end

    def self.adversarial_worlds
      thinking_greedy = phased(Sampling.new(temperature: 0.0, top_p: 0.95, top_k: 20, presence_penalty: 0.0), 1.0, 12)
      thinking_sampled = phased(Sampling.new(temperature: 0.7, top_p: 0.8, top_k: 20, presence_penalty: 1.5), 1.0, 12)
      {
        # Very peaked drafter (confidence near 1 everywhere, long windows).
        'peaked' => [World.new(name: 'peaked', seed: 21, sampling: Sampling.new(**BRAGI),
                               draft_noise: 0.4, sharp: 8.0, flat: 6.0, target_scale: 2.0), 5],
        # Drafter mass disjoint from the target: every draft is rejected.
        'disjoint' => [DisjointWorld.new(name: 'disjoint', seed: 5,
                                         sampling: Sampling.new(temperature: 1.5, top_p: 0.95, top_k: 20, presence_penalty: 0.5),
                                         draft_noise: 0.3, sharp: 3.0, flat: 3.0), 4],
        # top-k 1: the target is one-hot although the temperature is 0.7.
        'topk1' => [World.new(name: 'topk1', seed: 9, sampling: Sampling.new(**BRAGI, top_k: 1),
                              draft_noise: 0.5, sharp: 2.0, flat: 0.5), 6],
        # top-k 2 with tiny top-p: one token most of the time, two sometimes.
        'topk2' => [World.new(name: 'topk2', seed: 13, sampling: Sampling.new(temperature: 1.5, top_p: 0.75, top_k: 2, presence_penalty: 0.0),
                              draft_noise: 0.8, sharp: 1.0, flat: 0.2, target_scale: 1.0), 6],
        # Huge presence penalty: p changes sharply once a token appears, and
        # the drafter ignores it.
        'penalty' => [World.new(name: 'penalty', seed: 17, sampling: Sampling.new(**BRAGI, presence_penalty: 6.0),
                                draft_noise: 0.3, sharp: 2.0, flat: 0.4, target_scale: 2.0), 5],
        # Sampled thinking (T=1) that ends at token 12 into a greedy answer:
        # SampledWindow runs through a temperature-0 phase.
        'phase-greedy' => [World.new(name: 'phase-greedy', seed: 3, sampling: thinking_greedy,
                                     draft_noise: 0.4, sharp: 2.0, flat: 0.3, target_scale: 2.5), 4],
        # Sampled thinking (T=1, top-p .95) into the Bragi answer settings.
        'phase-sampled' => [World.new(name: 'phase-sampled', seed: 3, sampling: thinking_sampled,
                                      draft_noise: 0.4, sharp: 2.0, flat: 0.3, target_scale: 2.5), 4]
      }
    end

    # Copies whatever match Lookup finds, every round it finds one.
    class EagerLookup < DFlash2::LookupWindow
      def propose(limit)
        tokens, = @index.match(limit)
        @bin = 0
        tokens
      end
    end

    # A fixed pseudo-random history before the prompt, so the small worlds
    # find matches (mostly wrong continuations) from the first round.
    LOOKUP_CONTEXT = Random.new(23).then { |r| Array.new(400) { r.rand(20) } }.freeze

    def self.lookup(kind = DFlash2::LookupWindow) = ->(prompt) { kind.new(Lookup.new(LOOKUP_CONTEXT+prompt), COSTS) }

    # Variants of the real policy. :exact must pass, :biased must fail.
    def self.window_variants
      {
        'e window' => [:exact, ->(w) { Runner.new(w, :window, policy: SW.new(COSTS)) }],
        'e window 7900xtx' => [:exact, ->(w) { Runner.new(w, :window, policy: SW.new(AW::RELATIVE_COST), costs: AW::RELATIVE_COST) }],
        'e window token-timing' => [:exact, ->(w) { Runner.new(w, :window, policy: SW.new(COSTS), timing: TOKEN_TIMING) }],
        'e window cheap-plain' => [:exact, ->(w) { Runner.new(w, :window, policy: SW.new(COSTS), plain_seconds: CHEAP_PLAIN) }],
        # Plain steps measured at about the drafting rate, so the fallback
        # keeps switching between plain runs and drafting probes.
        'e window borderline' => [:exact, ->(w) { Runner.new(w, :window, policy: SW.new(COSTS).tap { |p| p.observe_plain(BORDERLINE_PLAIN) },
                                                              plain_seconds: BORDERLINE_PLAIN, timing: TOKEN_TIMING) }],
        'e decode window' => [:exact, ->(w) { ClockedDecodeRunner.new(w) }],
        'e decode borderline' => [:exact, ->(w) { ClockedDecodeRunner.new(w, policy: SW.new(COSTS).tap { |p| p.observe_plain(BORDERLINE_PLAIN) },
                                                                            plain_seconds: BORDERLINE_PLAIN, timing: TOKEN_TIMING) }],
        'e decode cheap-plain restart' => [:exact, ->(w) { ClockedDecodeRunner.new(w, plain_seconds: CHEAP_PLAIN, timing: TOKEN_TIMING, restart: true) }],
        # Prompt lookup rounds (point-mass proposals) mixed into the drafting.
        'e decode lookup' => [:exact, ->(w) { ClockedDecodeRunner.new(w, lookup: lookup) }],
        'e decode eager lookup' => [:exact, ->(w) { ClockedDecodeRunner.new(w, lookup: lookup(EagerLookup)) }],
        'e decode eager lookup cutoff' => [:exact, ->(w) { DecodeRunner.new(w, lookup: lookup(EagerLookup)) }],
        'c post-draw window' => [:biased, ->(w) { Runner.new(w, :post_draw, policy: PostDrawWindow.new) }],
        'c post-draw window 7900xtx' => [:info, ->(w) { Runner.new(w, :post_draw, policy: PostDrawWindow.new(AW::RELATIVE_COST), costs: AW::RELATIVE_COST) }],
        'c lookahead' => [:biased, ->(w) { Runner.new(w, :post_draw, policy: Lookahead.new) }],
        'b cutoff' => [:exact, ->(w) { Runner.new(w, :cutoff) }]
      }
    end
  end
end
