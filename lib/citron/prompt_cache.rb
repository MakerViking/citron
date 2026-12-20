require 'tmpdir'
require_relative 'generation'
require_relative 'media'

module Citron
  # File-backed checkpoints spill to a file in TMPDIR that is unlinked as soon as
  # it is opened: they cost disk space instead of memory, and the space is
  # freed whenever the process exits. The page cache keeps recent ones warm.
  class SpillFile
    def self.open
      path = File.join(Dir.tmpdir,"citron-#{Process.pid}-#{Random.rand(1<<32).to_s(16)}")
      io = File.open(path,File::RDWR|File::CREAT|File::EXCL,0600)
      File.unlink(path)
      io
    rescue SystemCallError
      io&.close
      raise
    end

    def initialize(slot_bytes)
      @io = self.class.open
      @slot, @free, @refs = slot_bytes, [], []
    end

    # Save each state range directly, without joining a whole checkpoint in RAM.
    def store(parts)
      raise ArgumentError, 'checkpoint larger than its slot' if parts.sum(&:bytesize) > @slot
      index = @free.last || @refs.size
      pos = index*@slot
      parts.each do |data|
        raise IOError, 'short checkpoint write' unless @io.pwrite(data,pos) == data.bytesize
        pos += data.bytesize
      end
      @free.pop
      @refs[index] = 1
      index
    end

    def load(index,sizes)
      pos = index*@slot
      sizes.map do |bytes|
        data = @io.pread(bytes,pos)
        raise IOError, 'short checkpoint read' unless data.bytesize == bytes
        pos += bytes
        data
      end
    end

    # An unkeyed fork may still use a checkpoint held by the parked branch.
    def retain(index) = @refs[index] += 1
    def release(index)
      @refs[index] -= 1
      @free << index if @refs[index].zero?
    end
    def close = @io.close
  end

  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  #
  # Images: a history is its Integer ids (IMAGE_PAD at every image row) plus its
  # media list (Citron::Media with slot, nx, ny and digest; embeddings are never
  # retained here). Two histories only share a prefix up to the first image that
  # starts inside it and differs in identity, so equal runs of IMAGE_PAD from
  # different images never alias. A checkpoint at n belongs to the media of its
  # history that start before n: reuse is clamped before any differing image, so
  # the surviving prefix of a history always has the media it was written with.
  class PromptCache
    class Cancelled < StandardError; end
    SPACING = 8192
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes, :media)
    attr_reader :cached_tokens

    # encoder: the Citron::ImageEncoder (or nil). It is attached to every
    # target graph this cache builds and detached before the graph is freed.
    # sampled_window: false keeps sampled requests on the fixed confidence
    # cutoff, whose output a seed reproduces (--no-dflash2-adaptive).
    # lookup: false never verifies continuations copied from the context (--no-lookup).
    # storage: :file keeps parked sessions and checkpoints in unlinked files.
    # ram_mib bounds parked sessions and checkpoints. Upstream lowered its
    # default to 1 GiB; this fork keeps 8 GiB because the KV of a 100K-token
    # session alone is about 1.1 GiB, and a smaller budget could not park it.
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192,
                   storage: :ram, encoder: nil, sampled_window: true, lookup: true)
      raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
      raise ArgumentError, 'cache-storage must be file or ram' unless [:file,:ram].include?(storage)
      @file_backed = storage == :file
      @encoder = encoder
      @use_sampled_window = sampled_window
      @use_lookup = lookup
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @sampled_windows = {}
      @media = []
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      trim_parked(0,0)
      release_graph
      @spill&.close
    end

    private def release_graph
      @encoder&.detach if @lifetime
      @lifetime&.close
      @lifetime = @target = @drafter = nil
      @sampled_windows = {}
      self.checkpoints = {}
      @media = []
    end

    # Replacing the table returns slots that no checkpoint uses any more.
    private def checkpoints=(table)
      if @spill
        live = table.values.map { |target,_| target.first }
        @checkpoints.each_value { |target,_| @spill.release(target.first) unless live.include?(target.first) }
      end
      @checkpoints = table
    end

    # Position 0 has no checkpoint: nil states reset the target.
    private def saved_state(entry)
      target, draft = entry
      return [target,draft] unless @file_backed && target
      slot, sizes, history = target
      parts = @spill.load(slot,sizes)
      draft = [draft[0],draft[1],parts.pop(draft.last)] if draft
      [[parts,history],draft]
    end

    private def snapshot
      target, draft = @target.snapshot, @drafter&.snapshot
      return [target,draft] unless @file_backed

      # The target and drafter share one slot. Keep the embedding history
      # and draft ring positions with the range lengths in memory.
      parts = target.first
      if draft
        first, next_pos, ranges = draft
        parts += ranges
        draft = [first,next_pos,ranges.size]
      end
      @spill ||= SpillFile.new(state_bytes)
      [[@spill.store(parts),parts.map(&:bytesize),target.last],draft]
    end

    # media lists the prompt's images with absolute slots (see Citron::Media). embed
    # is called as embed.(i) for each media[i] that is not entirely inside the reused
    # prefix and must return its embedding rows; it is not called for the others.
    # Every target prefill gets the whole list as media: (empty for text, which
    # is the engine's default). Decode calls (step, DFlash2) take no media: they
    # use the layout the last prefill adopted.
    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, media: [], embed: nil, &emit)
      sampling = sampling.for_generation(@vocab, ids)
      bind(sampling)
      boundary = ids.size - 1
      media = with_backends(media)
      position = select_session(key,ids,media,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = saved_state(@checkpoints[position])
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        self.checkpoints = @checkpoints.reject { |n,_| n > position }
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      history = media.map { |m| Media.new(slot: m.slot, nx: m.nx, ny: m.ny, digest: m.digest) }
      @media = history.select { |m| m.slot < position }
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      # The device holds a consistent prefix here, so an encoder failure keeps it.
      encoding = true
      # Every encode happens here: after any restore, before any prefill.
      encoder_window do
        media.each_with_index do |m, i|
          next if m.slot + m.rows <= position || m.embeddings
          raise ArgumentError, 'image embeddings are unavailable' unless embed
          m.embeddings = embed.(i)
        end
      end
      encoding = false
      @media = history
      # The engine keeps the image layout as sequence state: prefill adopts the
      # request's full list after checking that the images before the current
      # position are the ones in the KV. This call does that check (and adopts
      # the list) even when the whole prompt is cached and nothing is prefilled,
      # so a step can never use another sequence's images. With no images it
      # dispatches nothing.
      @target.prefill([], media: media)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos), media: media) do |first,n|
          begin
            timings&.advance_prompt(n)
          rescue Cancelled
            # The drafter may have skipped the prefix of this batch in
            # anticipation of a sliding window that will never arrive.
            if @drafter
              @target.rewind(0,nil)
              @drafter.rewind(nil)
              self.checkpoints = {}
              @media = []
            end
            raise
          end
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop)
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      if @drafter
        @drafter.inject(boundary,1,defer:true)
        # The sampled policy keeps what it learned across requests with the
        # same output head (it only shapes later rounds, so the output stays
        # exact).
        adaptive = if sampling.greedy_throughout? then DFlash2::AdaptiveWindow.new
                   elsif @use_sampled_window
                     (@sampled_windows[Qwen4Verifier.head_key(sampling.top_k,sampling)] ||= DFlash2::SampledWindow.new).restart
                   end
        # The whole prompt, cached prefix included, is the lookup history.
        lookup = DFlash2::LookupWindow.new(Lookup.new(ids)) if @use_lookup
        DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                       Random.new(seed ^ 0x85ebca6b),0.35,adaptive,lookup:lookup,&emit)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue Cancelled
      raise
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph unless encoding
      raise
    end

    private

    # The graphs are built once. Each request selects the output head for its
    # sampling configuration, which leaves the target's sequence in place.
    def bind(sampling)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      return @target.select_head(candidates,sampling) if @target
      # Record the long-prompt schedules once, with tails for every remainder
      # (prompt_tokens: :any): a prompt is split the same way whichever
      # request built the graphs.
      batch = Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,8,target:@model) if @draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens: :any) do |target|
        @target = target
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      if @encoder
        parent, bytes = @target.workspace
        @encoder.attach(parent: parent, workspace_bytes: bytes, lifetime: @lifetime, idle: @target.method(:idle?))
      end
    end

    # The GPU and CPU encoders agree only within tolerance, so an image's
    # prompt-cache identity names the encoder that writes its rows: the digest
    # becomes "<sha256>/<backend>". Reuse then stops at an image whose rows
    # another encoder would write (see ImageEncoder#backend), and a restore
    # inside an image never continues it with the other encoder's rows.
    def with_backends(media)
      return media unless @encoder
      media.map { |m| Media.new(slot: m.slot, nx: m.nx, ny: m.ny, digest: "#{m.digest}/#{@encoder.backend(m.nx, m.ny)}",
                                embeddings: m.embeddings) }
    end

    def encoder_window(&block) = @encoder ? @encoder.window(&block) : yield

    def reusable(tokens, history, checkpoints, ids, media, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      n = PromptCache.media_prefix(n, history, media)
      return n if n == tokens.size
      checkpoints.keys.select { |pos| pos <= n }.max || 0
    end

    # Clamp an Integer prefix match n to the first image starting before n that is
    # not identical (slot, grid and digest) in both media lists. An image that
    # straddles n with the same identity stays reusable: restoring inside it only
    # needs that image's embeddings again.
    def self.media_prefix(n, a, b)
      identity = ->(m) { [m.slot, m.nx, m.ny, m.digest] }
      left = a.select { |m| m.slot < n }.map(&identity)
      right = b.select { |m| m.slot < n }.map(&identity)
      ((left - right) + (right - left)).map(&:first).push(n).min
    end

    def select_session(key, ids, media, boundary, reuse)
      live = @target.tokens
      active = reuse && key == @key ? reusable(live,@media,@checkpoints,ids,media,boundary) : 0
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n = reusable(entry.tokens,entry.media,entry.checkpoints,ids,media,boundary)
          next if key.nil? && n*4 < entry.tokens.size
          best, position = entry, n if n > position
        end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        resume(best,position)
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        self.checkpoints = {}
      end
      position
    end

    def resume(entry,position)
      park unless entry.key && entry.key == @key
      @target.transfer_kv(position,entry.kv,entry.tokens.size)
      @target.tokens.replace(entry.tokens.first(position))
      # The KV now holds the parked sequence: give the engine its images
      # before the rewind, which drops those at or after position and
      # rebuilds the penalty history without image rows.
      @target.media = entry.media
      @media = entry.media.select { |m| m.slot < position }
      state = position == entry.tokens.size ? [entry.target,entry.draft] : entry.checkpoints.fetch(position)
      target,draft = saved_state(state)
      @target.rewind(position,target)
      @drafter&.rewind(draft)
      self.checkpoints = {}
      @checkpoints = entry.checkpoints.select { |n,_| n <= position }
      @checkpoints.each_value { |t,_| @spill.retain(t.first) } if @file_backed
    ensure
      discard(entry)
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def discard(entry)
      return unless @file_backed
      entry.kv.close
      @spill.release(entry.target.first)
      entry.checkpoints.each_value { |target,_| @spill.release(target.first) }
    end

    def trim_parked(count, reserved_bytes)
      discard(@parked.shift) while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8 + @media.size*128
      return if bytes > @budget
      if @key && (old = @parked.find { |entry| entry.key == @key })
        @parked.delete(old)
        discard(old)
      end
      points = @checkpoints.dup
      # A prefill-only request already saved the live end of the sequence.
      tip = points.delete(tokens.size)
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      kv = @file_backed ? SpillFile.open : []
      begin
        @target.transfer_kv(tokens.size,kv)
        if tip
          target,draft = tip
          @spill&.retain(target.first)
          points[tokens.size] = tip
        else
          target,draft = snapshot
        end
        points.each_value { |state,_| @spill.retain(state.first) } if @file_backed
      rescue StandardError
        kv.close if @file_backed
        raise
      end
      @parked << Parked.new(@key,tokens.dup,kv,target,draft,points,bytes,@media)
    end

    # The gap between neighboring checkpoints may grow with their distance from
    # the tail: at most max(SPACING, GROWTH*(tail-newer)), with position 0 as an
    # implicit checkpoint. Allowances only grow as the tail advances, so a
    # dropped position is never needed again, and rewinding d tokens re-prefills
    # at most max(SPACING, GROWTH*d) tokens.
    GROWTH = 0.5
    def self.thin_checkpoints(positions, tail)
      kept = [tail]
      older = positions.select { |n| n < tail }.sort.reverse
      older.each_with_index do |n,i|
        kept << n if kept.last - (older[i+1] || 0) > [SPACING, GROWTH*(tail-kept.last)].max
      end
      kept.drop(1)
    end

    def checkpoint(position)
      survivors = PromptCache.thin_checkpoints(@checkpoints.keys,position)
      kept = @checkpoints.select { |n,_| survivors.include?(n) }
      bytes = state_bytes
      if bytes > @budget
        self.checkpoints = kept
        return
      end
      kept.shift while !kept.empty? && (kept.size+1)*bytes + parked_bytes > @budget
      self.checkpoints = kept
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = snapshot
    end
  end
end
