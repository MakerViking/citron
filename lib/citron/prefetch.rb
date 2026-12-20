require_relative 'compute'

module Citron
  # Infinity-Cache weight prefetch. Decode and short verification windows
  # are chains of short barrier intervals. At the start of each interval, an
  # unjoined grid reads the first BYTES of every dense weight that the next
  # interval reads, so the next interval's first loads hit the 128 MiB cache
  # instead of DRAM. The grid only reads, and the closing barrier of its own
  # interval covers it, so results are unchanged. At 64K this saves 0.16 ms
  # of GPU time per decode token. 0.5 MB and 1 MB per weight saved less, and
  # 1.5 MB or more saved nothing. The DFlash2 forecast gained nothing.
  # Weights under MIN_BYTES (norm vectors, biases) get no grid: at 64K
  # skipping them saves 0.02 ms per token, while skipping weights of 16 to
  # 256 KB saves less. Fewer than GROUPS workgroups per grid was slower.
  # CITRON_PREFETCH=0 disables it; CITRON_PREFETCH=N sets the bytes per weight.
  module Prefetch
    BYTES = 750_000
    GROUPS = 160
    MIN_BYTES = 16_384

    def self.bytes
      @bytes ||= parse(ENV['CITRON_PREFETCH'])
    end

    # Unset: BYTES. "0", "off" or "false": disabled. A decimal byte count of
    # at least 4: that many bytes. Anything else warns and uses BYTES.
    def self.parse(value)
      return BYTES if value.nil?
      text = value.strip.downcase
      return 0 if %w[0 off false].include?(text)
      return text.to_i if text.match?(/\A[0-9]+\z/) && text.to_i >= 4
      warn "CITRON_PREFETCH=#{value.inspect} is not 0, off, false or a byte count of at least 4; using #{BYTES}"
      BYTES
    end

    def self.enabled? = bytes.positive?

    # ops: [[operand words], independent] per dispatch in recording order.
    # sizes: words of each prefetchable weight, by its offset in words.
    # Returns the ranges [offset, words] to read at the first dispatch of
    # each barrier interval: the weights of at least MIN_BYTES that the
    # following interval reads.
    def self.plan(ops, sizes)
      cap = bytes/4
      sizes = sizes.select { |_,words| words*4 >= MIN_BYTES }
      intervals = [[]]
      ops.each_with_index do |(_,independent),i|
        intervals.last << i
        intervals << [] unless independent
      end
      intervals.pop if intervals.last.empty?
      plan = {}
      intervals.each_cons(2) do |current,following|
        offsets = following.flat_map { |j| ops[j][0].select { |word| sizes.key?(word) } }.uniq
        plan[current.first] = offsets.map { |o| [o,[sizes[o],cap].min] } unless offsets.empty?
      end
      plan
    end

    # One unjoined grid per range. Every range must lie inside the bound
    # buffer (limit words): the grid reads [offset, offset+words).
    def self.record(ctx, kernel, ranges, limit)
      ranges.each do |offset,words|
        unless offset >= 0 && words.positive? && offset+words <= limit
          raise RangeError, "prefetch range #{offset}+#{words} words outside a #{limit}-word buffer"
        end
        # Untimed: profiles keep one timestamp slot per listed dispatch.
        Compute.record_helper_grid(ctx,kernel,[offset,words].pack('L2').ljust(64,"\0"),GROUPS)
      end
    end
  end
end
