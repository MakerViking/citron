module Citron
  # Prompt lookup drafting: when the text being written repeats text already in
  # the context (an edited file, a quoted tool argument), propose the tokens
  # that followed the latest earlier occurrence of the current suffix.
  #
  # Trigrams index a hash chain (as in LZ77): every position keeps the previous
  # position with the same three tokens, so the longest of the CHAIN latest
  # occurrences is found without scanning the history. Bigrams fall back to
  # their latest occurrence. Ids are below 2**18, so both keys are exact.
  class Lookup
    CHAIN = 8
    # Match lengths beyond this do not change the policy.
    MAX_MATCH = 32
    attr_reader :tokens

    def initialize(ids = [])
      @tokens = []
      @previous = []
      @trigrams = {}
      @bigrams = {}
      concat(ids)
    end

    def size = @tokens.size

    def concat(ids)
      ids.each { |id| push(id) }
      self
    end

    # Position i is indexed as the continuation of the n-grams ending at i-1.
    def push(id)
      t = @tokens
      i = t.size
      t << id
      if i >= 3
        key = t[i-3] | t[i-2] << 18 | t[i-1] << 36
        @previous[i] = @trigrams[key]
        @trigrams[key] = i
      end
      @bigrams[t[i-2] | t[i-1] << 18] = i if i >= 2
      self
    end
    alias << push

    # [continuation, match length] for the longest suffix match (at least two
    # tokens; the latest occurrence wins ties), or nil. The continuation may
    # run into the suffix itself, which repeats a periodic tail.
    def match(count)
      t = @tokens
      n = t.size
      return if n < 3
      best = length = nil
      if n >= 4 && (j = @trigrams[t[n-3] | t[n-2] << 18 | t[n-1] << 36])
        CHAIN.times do
          m = 3
          m += 1 while m < MAX_MATCH && j > m && t[j-1-m] == t[n-1-m]
          best, length = j, m if !length || m > length
          break if m == MAX_MATCH || !(j = @previous[j])
        end
      end
      unless best
        best = @bigrams[t[n-2] | t[n-1] << 18] or return
        length = 2
      end
      [t[best,[count,n-best].min],length]
    end
  end
end
