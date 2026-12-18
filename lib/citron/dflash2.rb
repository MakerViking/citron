require_relative 'qwen4_verifier'
require_relative 'draft_graph'

module Citron
  module DFlash2
    # For greedy decoding, estimate the chance of reaching each proposal and
    # trade the expected committed prefix against the measured whole-round cost.
    class AdaptiveWindow
      # Relative round costs, including drafting; all widths learn online.
      # The matrix-core table is seeded from the 7900 XTX Q4 width replay, where
      # width five interpolates its neighbors. The 6900 XT table is the median
      # round of each width when the window cycles through all widths on the
      # English, code and Python prompts.
      RELATIVE_COST = [1.0,1.20,1.25,1.31,1.52,1.72,1.75,1.69].freeze
      RDNA2_RELATIVE_COST = [1.0,1.08,1.19,1.28,1.39,1.50,1.60,1.68].freeze
      attr_reader :shortened, :lengthened

      def initialize(relative_cost = Compute.matrix? ? RELATIVE_COST : RDNA2_RELATIVE_COST)
        @relative_cost = relative_cost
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
        n = @selected.size
        unit = seconds/@relative_cost.fetch(n)
        @unit = @unit ? 0.9*@unit+0.1*unit : unit
        @cost[n] = 0.8*cost(n)+0.2*seconds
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
      def cost(n) = @cost[n] || @unit*@relative_cost.fetch(n)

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

      def initialize(*)
        super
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

    def self.decode(v, handle, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence, adaptive)
      rounds = emitted = proposed = accepted = plain_steps = 0
      plain_seconds = 0.0
      elapsed = Hash.new(0.0)
      emit = lambda do |id|
        break false if Vocab.eog?(vocab,id)
        yield id
        emitted += 1
        emitted<limit
      end
      live = emit.call(anchor)
      while live
        sampling = sampling.after_token(anchor)
        pos = v.position
        # Near capacity, or when the sampled policy decides from past rounds
        # that drafting does not pay, sample the target with a decode step.
        # adaptive is false with --no-dflash2-adaptive, so no safe navigation.
        fallback = pos+width<=capacity && adaptive && adaptive.plain?
        if pos+width>capacity || fallback
          handle.flush_injection
          t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
          anchor = sampling.sample(v.step(anchor),rng)
          handle.inject(pos,1)
          seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
          adaptive.observe_plain(seconds) if fallback
          plain_steps += 1
          plain_seconds += seconds
          live = emit.call(anchor)
          next
        end
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        round_start = t if adaptive
        proposals = DFlash2.propose(handle,pos,anchor,width,sampling,draft_rng,confidence,adaptive)
        elapsed[:inject_and_draft] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        block = [anchor]+proposals.map(&:first)
        rows = v.verify(block,minimum_keep:1)
        good,next_id,sampling = DFlash2.accept(proposals,rows,sampling,rng)
        elapsed[:verify] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
        v.commit(1+good,defer:true)
        handle.inject(pos,1+good,defer:true)
        elapsed[:commit] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
        adaptive.observe(good,Process.clock_gettime(Process::CLOCK_MONOTONIC)-round_start) if adaptive
        rounds += 1
        accepted += good
        proposed += proposals.size
        proposals.first(good).each { |id,_| live=emit.call(id); break unless live }
        anchor = next_id
        live=emit.call(anchor) if live
      end
      [rounds,emitted,proposed,accepted,elapsed,plain_steps,plain_seconds]
    end

    def self.propose(handle,pos,anchor,width,sampling,rng,min_confidence,adaptive=nil)
      raw = handle.lattice(pos,anchor)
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
