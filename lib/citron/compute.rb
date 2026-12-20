require_relative 'native'

module Citron
  module Compute
    # The server owns these resources across requests. Release children before their device.
    class Lifetime
      def initialize = @cleanup = []
      def defer(&cleanup) = @cleanup << cleanup
      def close
        @cleanup.pop.call until @cleanup.empty?
      end
    end

    # Host checkpoints use compact staging. Absolute-position target KV stays on the GPU.
    # citron_copy_host flags: read back instead of upload; leave an upload
    # unordered against later dispatches until transfer_join.
    COPY_TO_HOST = 1
    COPY_DEFER = 2

    SAVE_STATE = 22
    LOAD_STATE = 23

    def self.record_state_transfers(ctx, ranges)
      [[SAVE_STATE,:output],[LOAD_STATE,:input]].each do |mode,method|
        check(begin_extra(ctx, mode-2))
        ranges.each { |offset,words| public_send(method,ctx,offset*4,words*4) }
        check(finish(ctx))
      end
    end

    def self.read_state(arena, ranges)
      ranges.map { |offset,words| arena[offset*4,words*4] }
    end

    def self.write_state(arena, ranges, data)
      ranges.each_with_index do |(offset,words),i|
        arena[offset*4,words*4] = data ? data.fetch(i) : "\0" * (words*4)
      end
    end

    class TransferArena
      attr_reader :bytesize

      def initialize(ctx, ranges)
        @ctx = ctx
        spans = []
        ranges.sort.each do |start, length|
          finish = start + length
          if spans.empty? || start > spans.last.last
            spans << [start, finish]
          else
            spans.last[1] = [spans.last.last, finish].max
          end
        end
        bytes = spans.map { |start, finish| [4*start, 4*(finish-start)] }
        @bytesize = bytes.sum(&:last)
        Compute.check(Compute.compact_staging(ctx, bytes.flatten.pack('Q*'), bytes.size))
      end

      def [](offset, length) = pointer(offset,length)[0,length]

      def []=(offset, length, value)
        pointer(offset,length)[0,length] = value
      end

      # Validate the entire transfer span before a native producer writes into it.
      def pointer(offset, length)
        Compute.transfer_address(@ctx, offset, length)
      end
    end

    # The schedule builder runs before any Vulkan context exists, so it asks the
    # selected GPU for its capabilities once. CITRON_MATRIX=0/1 overrides the
    # matrix-core probe, e.g. to run the RDNA2 kernels on an RDNA3 card.
    class << self
      attr_accessor :gpu_index

      def device_info(index = @gpu_index)
        (@device_info ||= {})[index] ||= probe(index)
      end

      def matrix?
        forced = ENV['CITRON_MATRIX']
        %w[0 1].include?(forced) ? forced == '1' : device_info[:matrix]
      end
    end

    # CITRON_PROFILE_HOST=PATH logs a host/device timeline (src/compute.c);
    # mark adds a numbered host timestamp to it.
    TRACE = trace?

    def self.check(status)
      raise "Vulkan returned #{status}" unless status.zero?
    end

    def self.open(bytes, shader, parent: nil, gpu_index: nil, profile_decode: false, host_table_bytes: 0, shared_buffers: 0, workspace_bytes: 0, lifetime: nil)
      raise RangeError unless bytes.between?(1, 2**32 - 1)
      handle = create(bytes, File.binread(shader), parent, profile_decode ? 1 : 0, host_table_bytes, shared_buffers, workspace_bytes, gpu_index)
      lifetime&.defer { free(handle) }
      begin
        yield handle, mapped(handle)
      ensure
        free(handle) unless lifetime
      end
    end
  end
end
