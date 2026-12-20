require_relative 'qwen4_verifier'
require_relative 'draft_graph'
require_relative 'lookup'

module Citron
  module DFlash2
    # For greedy decoding, estimate the chance of reaching each proposal and
    # trade the expected committed prefix against the relative round cost.
    #
    # On the 6900 XT, greedy rounds price widths by the table alone. Learning
    # each width's cost from the clock (as SampledWindow does) locks in: a
    # width's estimate only moves when that width is chosen, so widths first
    # timed during a slow start (the first round after prefill takes 28-45 ms
    # instead of 12 ms in about half of the 64K runs) stay overpriced and are
    # never retried, and the window settles on one width whatever the
    # confidences say (4 proposals in 101 of 112 rounds at 64K English, 8%
    # fewer tokens/s). The table matches the measured 6900 XT rounds within
    # 0.02 at 4K and 64K, and without the clock the window is a function of the
    # draft confidences and the accept history, so a greedy run repeats its
    # rounds exactly. Any other table (the 7900 XTX one, which this card cannot
    # measure) keeps the clock-learned costs unchanged.
    class AdaptiveWindow
      # Relative round costs, including drafting.
      # The matrix-core table is seeded from the 7900 XTX Q4 width replay, where
      # width five interpolates its neighbors. The 6900 XT table is the median
      # round of each width when the window cycles through all widths on the
      # English, code and Python prompts.
      RELATIVE_COST = [1.0,1.20,1.25,1.31,1.52,1.72,1.75,1.69].freeze
      RDNA2_RELATIVE_COST = [1.0,1.08,1.19,1.28,1.39,1.50,1.60,1.68].freeze
      attr_reader :shortened, :lengthened

      # Policy state for CITRON_WINDOW_TRACE.
      def trace_state = {unit: @unit, cost: @cost.dup, hits: @hits.map { |v| v.round(3) }, seen: @seen.map { |v| v.round(3) }}

      # clock: learn each width's whole-round cost from the measured seconds.
      def initialize(relative_cost = Compute.matrix? ? RELATIVE_COST : RDNA2_RELATIVE_COST, clock: relative_cost != RDNA2_RELATIVE_COST)
        @relative_cost, @clock = relative_cost, clock
        @hits = Array.new(8,0.0)
        @seen = Array.new(8,0.0)
        @cost = Array.new(8)
        @rounds = @shortened = @lengthened = 0
      end

      def choose(confidences,cutoff)
        baseline = confidences.index { |p| p < cutoff } || confidences.size
        count = baseline
        if @rounds >= 12
          survival = expected = 1.0
          rates = [1.0 / cost(0)]
          confidences.each_with_index do |p,i|
            survival *= acceptance(p)
            expected += survival
            rates << expected / cost(i+1)
          end
          count = rates.each_index.max_by { |i| rates[i] }
        end
        @shortened += 1 if count < baseline
        @lengthened += 1 if count > baseline
        @selected = confidences.first(count)
        count
      end

      def observe(accepted,seconds)
        if @clock
          n = @selected.size
          unit = seconds/@relative_cost.fetch(n)
          @unit = @unit ? 0.9*@unit+0.1*unit : unit
          @cost[n] = 0.8*cost(n)+0.2*seconds
        end
        @rounds += 1
        @hits.map! { |v| v*0.97 }
        @seen.map! { |v| v*0.97 }
        # After the first rejection, later rows have a different history.
        @selected.first(accepted+1).each_with_index do |p,i|
          bin = bucket(p)
          @seen[bin] += 1
          @hits[bin] += 1 if i < accepted
        end
      end

      # Greedy rounds always verify (the sampled policy may switch to plain steps).
      def plain? = false

      private

      def bucket(p) = [(p*8).to_i,7].min
      def cost(n) = @clock ? @cost[n] || @unit*@relative_cost.fetch(n) : @relative_cost.fetch(n)

      # Learned chance that a reached row of this confidence is accepted; the
      # prior counts the confidence itself as six observations.
      def acceptance(p)
        bin = bucket(p)
        (@hits[bin]+6*p)/(@seen[bin]+6)
      end
    end

    # For sampling, decide before each draw whether to draw it.
    #
    # Rejection sampling accepts draft x_i with probability min(1, p(x_i)/q_i(x_i))
    # and is exact only if x_i ~ q_i. Choosing the window after drawing (as
    # AdaptiveWindow does for greedy drafts, which are argmaxes) would keep x_i
    # depending on x_i itself, e.g. through the confidence of q_{i+1}, and bias
    # the output. Here the decision to draw x_i uses only the confidence of q_i
    # (a function of x_<i), the learned acceptance and costs (functions of past
    # rounds), and wall-clock time, none of which depend on x_i or later draws.
    # The window is therefore a stopping time of the draft process: every
    # verified draft is a fresh draw from its q, each emitted token is
    # distributed as the target's p given its prefix, and the output follows
    # plain sampling. The plain-decode fallback is chosen before a round from
    # past rounds only and samples the target directly, so it is exact too.
    # The learned timings make the text for a fixed seed vary between runs;
    # --no-dflash2-adaptive keeps the reproducible cutoff rule.
    class SampledWindow < AdaptiveWindow
      # One decode step relative to a width-one round (drafting plus one
      # verified row) on the 6900 XT: 6.97 ms against 9.7 ms. Measured plain
      # steps replace it.
      PLAIN_RELATIVE_COST = 0.72
      WARMUP = 12
      # Plain fallback: compare the drafting rate (an EMA over rounds) with the
      # plain rate after FALLBACK_ROUNDS rounds; switch for a run of plain steps
      # that doubles while probes keep losing, and probe PROBE rounds after each.
      FALLBACK_ROUNDS = 24
      RATE_ALPHA = 0.05
      MARGIN = 0.92
      PROBE = 16
      MIN_PLAIN = 16
      MAX_PLAIN = 256
      attr_reader :fallbacks

      # Sampled rounds are weighed against plain steps in seconds, so they always
      # learn round costs from the clock.
      def initialize(relative_cost = Compute.matrix? ? RELATIVE_COST : RDNA2_RELATIVE_COST)
        super(relative_cost, clock: true)
        @selected = []
        @plain_left = @probe_left = @fallbacks = 0
        @backoff = MIN_PLAIN
      end

      # A new request keeps the learned acceptance and costs but measures its
      # own drafting rate before any plain run.
      def restart
        @plain_left = 0
        @backoff = MIN_PLAIN
        @probe_left = PROBE if @draft_tokens
        @draft_tokens = @draft_seconds = nil
        self
      end

      def start_round
        @selected = []
        @expected = @survival = 1.0
        @below = false
      end

      # Called before drawing the next proposal, with the confidence of its q
      # and the number of rows still available (including this one). Draw it
      # if verifying it, possibly with later rows, raises the round's expected
      # tokens per second; later rows are assumed as likely as this one.
      def draw?(confidence,cutoff,remaining)
        baseline = confidence >= cutoff
        a = acceptance(confidence)
        draw = if @rounds < WARMUP
                 baseline
               else
                 k = @selected.size
                 now = @expected/cost(k)
                 term,gain = @survival,0.0
                 (1..remaining).any? do |m|
                   term *= a
                   gain += term
                   (@expected+gain)/cost(k+m) > now
                 end
               end
        if draw
          @lengthened += 1 if !baseline && !@below
          @selected << confidence
          @survival *= a
          @expected += @survival
        elsif baseline && !@below
          @shortened += 1
        end
        @below ||= !baseline
        draw
      end

      def observe(accepted,seconds)
        @draft_tokens = ema(@draft_tokens,accepted+1)
        @draft_seconds = ema(@draft_seconds,seconds)
        @probe_left -= 1 if @probe_left.positive?
        super
      end

      # Called once before each round: true runs a plain decode step instead.
      def plain?
        if @plain_left.positive?
          @plain_left -= 1
          return true
        end
        return false if @rounds < FALLBACK_ROUNDS || @probe_left.positive? || !@draft_tokens
        plain = @plain || @unit*PLAIN_RELATIVE_COST
        if @draft_tokens/@draft_seconds >= MARGIN/plain
          @backoff = MIN_PLAIN
          return false
        end
        @fallbacks += 1
        @plain_left = @backoff-1
        @backoff = [@backoff*2,MAX_PLAIN].min
        @probe_left = PROBE
        true
      end

      def observe_plain(seconds)
        @plain = @plain ? 0.9*@plain+0.1*seconds : seconds
      end

      private

      def ema(old,value) = old ? (1-RATE_ALPHA)*old+RATE_ALPHA*value : value
    end

    # Chooses, before each round and from the history alone, between drafting
    # and verifying the continuation Lookup finds in the context.
    #
    # A lookup proposal is a point mass q = 1{x}: DFlash2.accept keeps it with
    # probability p(x) and otherwise samples the residual max(0, p-q), which is
    # p without x, renormalized; so each emitted token follows p exactly. The
    # tokens and their count are functions of the history, and the choice uses
    # only the history and the outcomes of past rounds, so it precedes every
    # draw of the round (a stopping time, as for SampledWindow) and sampled
    # output keeps the target distribution. Greedy output is unchanged: every
    # emitted token is still the verifier's argmax.
    #
    # The policy compares expected tokens per relative round cost: lookup with
    # the acceptance learned for its match length (k proposals yield
    # 1+a+...+a**k tokens in a round without drafting) against the recent
    # tokens per drafted round. Costs come from the window's table, not the
    # clock, so the choice adds no run-to-run variation for a fixed seed.
    class LookupWindow
      # Lower bounds of the match-length buckets, and the prior acceptance of
      # one proposal in each.
      BOUNDS = [2,3,4,6,8,12,16,24,32].freeze
      PRIOR = [0.2,0.5,0.65,0.75,0.8,0.8,0.85,0.9,0.95].freeze
      PRIOR_WEIGHT = 4
      DECAY = 0.98
      # Share of a width-one round spent drafting (2.2 of 9.7 ms on the 6900 XT).
      DRAFT_SHARE = 0.23
      DRAFT_ALPHA = 0.1
      attr_reader :rounds, :proposed, :accepted

      def initialize(index, relative_cost = Compute.matrix? ? AdaptiveWindow::RELATIVE_COST : AdaptiveWindow::RDNA2_RELATIVE_COST)
        @index, @relative_cost = index, relative_cost
        @hits = Array.new(BOUNDS.size,0.0)
        @seen = Array.new(BOUNDS.size,0.0)
        @rounds = @proposed = @accepted = 0
        # Until drafted rounds are measured, assume 3.5 tokens from five
        # proposals (English to code), so short matches do not displace a
        # drafter that has not been measured yet.
        @draft_tokens, @draft_cost = 3.5, relative_cost.fetch(5)
      end

      def push(id) = @index.push(id)

      # The lookup tokens to verify this round (at most limit), or nil to draft.
      def propose(limit)
        tokens, length = @index.match(limit)
        return unless tokens
        @bin = BOUNDS.rindex { |b| length >= b }
        a = acceptance(@bin)
        best = @draft_tokens/@draft_cost
        count = 0
        expected = survival = 1.0
        tokens.each_index do |i|
          survival *= a
          expected += survival
          rate = expected/(@relative_cost.fetch(i+1)-DRAFT_SHARE)
          best, count = rate, i+1 if rate > best
        end
        tokens.first(count) if count.positive?
      end

      def observe(proposed, accepted)
        decay
        # After the first rejection, later proposals were never tested.
        @seen[@bin] += [accepted+1,proposed].min
        @hits[@bin] += accepted
        @rounds += 1
        @proposed += proposed
        @accepted += accepted
      end

      def observe_draft(proposed, accepted)
        decay
        @draft_tokens += DRAFT_ALPHA*(accepted+1-@draft_tokens)
        @draft_cost += DRAFT_ALPHA*(@relative_cost.fetch(proposed)-@draft_cost)
      end

      private

      # Without fresh lookup rounds a bucket drifts back to its prior.
      def decay
        @hits.map! { |v| v*DECAY }
        @seen.map! { |v| v*DECAY }
      end

      def acceptance(bin) = (@hits[bin]+PRIOR_WEIGHT*PRIOR[bin])/(@seen[bin]+PRIOR_WEIGHT)

      public

      def trace_state = {draft_tokens: @draft_tokens, draft_cost: @draft_cost, bin: @bin}
    end

    # CITRON_WINDOW_TRACE=PATH writes one JSON line per round (opt-in
    # diagnostics). The lines hold token ids, so the file holds the generated
    # text (and copied prompt text); it is truncated at start and not rotated.
    def self.trace
      return @trace if defined?(@trace)
      path = ENV['CITRON_WINDOW_TRACE']
      require 'json' if path
      @trace = path && File.open(path,'w').tap { |f| f.sync = true }
    end

    # JSON has no NaN or infinity; log them as null instead of failing the round.
    def self.finite(v)
      case v
      when Float then v.finite? ? v : nil
      when Array then v.map { finite(_1) }
      when Hash then v.transform_values { finite(_1) }
      else v
      end
    end

    def self.decode(v, handle, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence, adaptive, lookup: nil)
      rounds = emitted = proposed = accepted = plain_steps = 0
      plain_seconds = 0.0
      elapsed = Hash.new(0.0)
      emit = lambda do |id|
        break false if Vocab.eog?(vocab,id)
        yield id
        lookup&.push(id)
        emitted += 1
        emitted<limit
      end
      live = emit.call(anchor)
      while live
        Compute.trace_mark(30) if Compute::TRACE
        sampling = sampling.after_token(anchor)
        pos = v.position
        # Copy from the context when the lookup policy expects it to beat
        # drafting; both choices are made before any draw of the round.
        copied = lookup.propose(width-1) if lookup && pos+width<=capacity
        # Near capacity, or when the sampled policy decides from past rounds
        # that drafting does not pay, sample the target with a decode step.
        # adaptive is false with --no-dflash2-adaptive, so no safe navigation.
        fallback = !copied && pos+width<=capacity && adaptive && adaptive.plain?
        if pos+width>capacity || fallback
          handle.flush_injection
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          anchor = sampling.sample(v.step(anchor),rng)
          handle.inject(pos,1,queue:true)
          seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
          adaptive.observe_plain(seconds) if fallback
          plain_steps += 1
          plain_seconds += seconds
          live = emit.call(anchor)
          next
        end
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        round_start = t if adaptive
        if copied
          # The pending injection reads the tap rows this verification overwrites.
          handle.flush_injection
          proposals = copied.map { |id| [id,{id=>1.0}] }
        else
          # The verifier's deferred restore runs behind the forecast.
          behind = v if v.respond_to?(:restore_queued)
          proposals = DFlash2.propose(handle,pos,anchor,width,sampling,draft_rng,confidence,adaptive,behind:behind)
        end
        elapsed[:inject_and_draft] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        Compute.trace_mark(33) if Compute::TRACE
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        block = [anchor]+proposals.map(&:first)
        rows = v.verify(block,minimum_keep:1)
        Compute.trace_mark(35) if Compute::TRACE
        good,next_id,sampling = DFlash2.accept(proposals,rows,sampling,rng)
        Compute.trace_mark(36) if Compute::TRACE
        elapsed[:verify] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        # The injection runs while the host finishes the round; the queue
        # still orders it after this verification and before the forecast.
        handle.inject(pos,1+good,queue:true)
        v.commit(1+good,defer:true)
        elapsed[:commit] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        Compute.trace_mark(37) if Compute::TRACE
        round_seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC)-round_start if adaptive
        if (tr = DFlash2.trace)
          tr.puts JSON.generate(finite({pos: pos, anchor: anchor, kind: copied ? 'lookup' : 'draft', n: proposals.size, good: good,
            ids: copied || @trace_drafted, conf: copied ? nil : @trace_conf, sec: round_seconds, next: next_id,
            window: (adaptive.trace_state if adaptive), lookup: lookup&.trace_state}))
        end
        if copied
          lookup.observe(proposals.size,good)
        else
          adaptive.observe(good,round_seconds) if adaptive
          lookup&.observe_draft(proposals.size,good)
        end
        rounds += 1
        accepted += good
        proposed += proposals.size
        proposals.first(good).each { |id,_| live=emit.call(id); break unless live }
        anchor = next_id
        live=emit.call(anchor) if live
        Compute.trace_mark(38) if Compute::TRACE
      end
      [rounds,emitted,proposed,accepted,elapsed,plain_steps,plain_seconds]
    end

    # behind: the verifier, whose deferred restore runs during the proposals.
    def self.propose(handle,pos,anchor,width,sampling,rng,min_confidence,adaptive=nil,behind:nil)
      # Only greedy adaptive rounds record their drafts; no other round reuses them.
      @trace_drafted = @trace_conf = nil if trace
      raw = behind ? handle.lattice(pos,anchor,behind:behind) : handle.lattice(pos,anchor)
      Compute.trace_mark(32) if Compute::TRACE
      predecessor = 0
      proposals = []
      # The sampled policy decides before each draw; greedy picks afterwards.
      sampled = adaptive.is_a?(SampledWindow)
      adaptive.start_round if sampled
      confidences = [] if adaptive
      (width-1).times do |i|
        ids = raw.byteslice(i*1088,64).unpack('e16').map(&:to_i)
        logits = raw.byteslice(i*1088+64*(1+predecessor),64).unpack('e16')
        # Stop before drawing the next proposal, so all retained draws still
        # follow the q used by the rejection sampler. In greedy mode use the
        # untempered distribution for the confidence test.
        temp = sampling.temperature
        q = Sampling.distribution(ids,logits,temp)
        if adaptive || min_confidence.positive?
          confidence = temp.zero? ? Sampling.distribution(ids,logits,1.0).values.max : q.values.max
          if sampled
            break unless adaptive.draw?(confidence,min_confidence,width-1-i)
          else
            break if !adaptive && confidence < min_confidence
            confidences << confidence if adaptive
          end
        end
        id = Sampling.draw(q,rng)
        predecessor = ids.index(id)
        proposals << [id,q]
        sampling = sampling.after_token(id)
      end
      return proposals if sampled || !adaptive
      @trace_drafted, @trace_conf = proposals.map(&:first), confidences if trace
      proposals.first(adaptive.choose(confidences,min_confidence))
    end

    # The verification policy for --dflash2-adaptive: greedy generation picks
    # the window after drafting, any sampled phase needs the pre-draw rule.
    def self.window(sampling) = sampling.greedy_throughout? ? AdaptiveWindow.new : SampledWindow.new

    # Return accepted draft tokens plus one correction (or bonus) drawn from
    # the target. On rejection only the positive residual p-q carries mass.
    # Advance the phase only along the accepted prefix. The next round consumes
    # the correction or bonus as its anchor, including when it closes thinking.
    def self.accept(proposals,rows,sampling,rng)
      proposals.each_with_index do |(id,q),i|
        p = sampling.target(rows[i])
        if rng.rand*q.fetch(id)<p.fetch(id,0.0)
          sampling = sampling.after_token(id)
          next
        end
        residual = {}
        p.each { |token,v| residual[token] = [0.0,v-q.fetch(token,0.0)].max }
        return [i,Sampling.draw(residual,rng),sampling]
      end
      [proposals.size,sampling.sample(rows.last,rng),sampling]
    end
  end
end
