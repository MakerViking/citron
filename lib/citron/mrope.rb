# frozen_string_literal: true

require_relative 'media'

module Citron
  # Qwen4 rotates with interleaved M-RoPE (ggml IMROPE, sections [11,11,10,0]).
  # Each row has a (t,h,w) position; rotary pair k takes h when k%3==1, w when
  # k%3==2 and t otherwise. A text token at position p uses (p,p,p), which is
  # plain 1-D RoPE. Image row i of an image whose rope base is P uses
  # (P, P+i/nx, P+i%nx), and the text after the image continues at
  # P+max(nx,ny) (llama.cpp mtmd, Qwen3-VL get_rope_index).
  #
  # KV slots, causal order, DeltaNet, PLE and the indexer pools stay indexed
  # by slot, so the GPU takes each row's slot as before plus six signed rope
  # deltas against it: [dt,dh,dw] of the row itself and [dt,dh,dw] of the
  # first member of the four-slot indexer pool the row belongs to (slot
  # s - s%4, read only when s%4 == 3). The words are int32 two's complement;
  # the shaders add them to the slot as uint, which wraps exactly. With no
  # images every word is zero and the arithmetic equals 1-D RoPE bit for bit.
  #
  # The rope position of slot s is s - D(s) outside images, where
  # D(s) = sum over images that end at or before s of (rows - advance).
  module MRoPE
    WORDS = 6
    ROW_BYTES = WORDS * 4
    SECTIONS = [11, 11, 10, 0].freeze
    ROTARY_DIMS = 64

    # Diagnostic only: CITRON_DIAGNOSTIC_ZERO_MROPE=1 gives every row zero
    # deltas (1-D positions by slot), which is WRONG for images. It exists to
    # show that the image positions matter.
    def self.disabled? = ENV['CITRON_DIAGNOSTIC_ZERO_MROPE'] == '1'

    # The shaders hard-code the [11,11,10,0] interleave over 64 rotary dims.
    def self.supports?(model)
      model.metadata['qwen4exp.rope.dimension_sections'] == SECTIONS &&
        model.metadata['qwen4exp.rope.dimension_count'] == ROTARY_DIMS
    end

    def self.check_model(model)
      return if supports?(model)
      raise ArgumentError, "images need M-RoPE sections #{SECTIONS} over #{ROTARY_DIMS} rotary dims"
    end

    ZERO_ROW = ("\0" * ROW_BYTES).b.freeze

    # Packed deltas for slots start...start+count.
    def self.rows(media, start, count) = Layout.new(media).rows(start, count)

    # The images of one sequence, sorted by slot, with absolute slots.
    class Layout
      attr_reader :media

      def initialize(media)
        @media = media.sort_by(&:slot).freeze
        @starts = []
        @ends = []
        @bases = [] # D at each image's first row
        shift = 0
        last = 0
        @media.each do |m|
          raise ArgumentError, 'image has no slot' unless m.slot.is_a?(Integer)
          unless m.nx.is_a?(Integer) && m.ny.is_a?(Integer) && m.nx.positive? && m.ny.positive?
            raise ArgumentError, 'image grid must be positive'
          end
          raise ArgumentError, 'image slots overlap or are negative' if m.slot < last
          @starts << m.slot
          @ends << m.slot + m.rows
          @bases << shift
          shift += m.rows - m.advance
          last = m.slot + m.rows
        end
        @zero = @media.empty? || MRoPE.disabled?
      end

      def empty? = @media.empty?
      def zero? = @zero

      # (t,h,w) rope position of a slot.
      def position(slot)
        return [slot, slot, slot] if @zero
        j = image_before(slot)
        return [slot, slot, slot] unless j
        if slot < @ends[j]
          m = @media[j]
          base = @starts[j] - @bases[j]
          i = slot - @starts[j]
          [base, base + i / m.nx, base + i % m.nx]
        else
          p = slot - (@bases[j] + @media[j].rows - @media[j].advance)
          [p, p, p]
        end
      end

      # [dt,dh,dw,pdt,pdh,pdw] of a slot.
      def deltas(slot)
        first = slot - slot % 4
        position(slot).map { |x| x - slot } + position(first).map { |x| x - first }
      end

      def row(slot) = deltas(slot).pack('l<6')

      # Packed little-endian rows for slots start...start+count. Text runs
      # share one row, so long prompts cost a string repetition.
      def rows(start, count)
        return ZERO_ROW * count if @zero
        out = String.new(capacity: count * ROW_BYTES, encoding: Encoding::BINARY)
        slot = start
        stop = start + count
        while slot < stop
          j = image_before(slot)
          if j && slot < @ends[j]
            finish = [stop, @ends[j]].min
            slot.upto(finish - 1) { |s| out << row(s) }
            slot = finish
            next
          end
          # Text from the end of image j (or slot 0) to the next image.
          text_start = j ? @ends[j] : 0
          finish = [stop, j ? @starts[j + 1] || stop : (@starts.first || stop)].min
          # Rows whose pool starts inside the preceding image.
          while slot < finish && slot - slot % 4 < text_start
            out << row(slot)
            slot += 1
          end
          out << row(slot) * (finish - slot) if slot < finish
          slot = finish
        end
        out
      end

      # Whether a slot holds an image row.
      def image?(slot)
        j = image_before(slot)
        !j.nil? && slot < @ends[j]
      end

      # The last count ids at slots start...start+ids.size that are text, not
      # image rows (the penalty history skips images like llama-server does).
      def recent_text(ids, start, count)
        return ids.last(count) if @media.empty?
        out = []
        i = ids.size - 1
        while i >= 0 && out.size < count
          out << ids[i] unless image?(start + i)
          i -= 1
        end
        out.reverse!
      end

      # The images that start before a slot (a rewound or restored sequence).
      def before(slot) = Layout.new(@media.select { |m| m.slot < slot })

      # The same layout without the embeddings of images that end at or before
      # a slot: their rows are written, and the caller's list (or the
      # embedding cache) owns the data, so a live sequence need not pin it.
      def written(slot)
        return self unless @media.any? { |m| m.embeddings && m.slot + m.rows <= slot }
        Layout.new(@media.map { |m| m.embeddings && m.slot + m.rows <= slot ? Media.new(**m.to_h, embeddings: nil) : m })
      end

      # Identity of the images before a slot, to compare two sequences.
      def signature(slot) = @media.select { |m| m.slot < slot }.map { |m| [m.slot, m.nx, m.ny, m.digest] }

      # Validate the images that overlap slots start...start+ids.size against
      # the ids, and require embeddings for the rows written there (unless
      # embeddings is false: a structural check before the images are encoded).
      # The framing tokens are checked by whichever window holds them, so an
      # image that starts or ends exactly at a window boundary is still framed.
      def check(ids, start, width: 2048, embeddings: true)
        stop = start + ids.size
        window = start...stop
        @media.each_with_index do |m, j|
          if @starts[j].zero? && window.cover?(0)
            raise ArgumentError, "image at slot #{m.slot} does not follow <|vision_start|>"
          end
          if window.cover?(@starts[j] - 1) && ids[@starts[j] - 1 - start] != VISION_START
            raise ArgumentError, "image at slot #{m.slot} does not follow <|vision_start|>"
          end
          if window.cover?(@ends[j]) && ids[@ends[j] - start] != VISION_END
            raise ArgumentError, "image at slot #{m.slot} is not followed by <|vision_end|>"
          end
          first, last = [@starts[j], start].max, [@ends[j], stop].min
          next if first >= last
          unless ids[(first - start)...(last - start)].all?(IMAGE_PAD)
            raise ArgumentError, "image at slot #{m.slot} does not match <|image_pad|> ids"
          end
          next unless embeddings
          raise ArgumentError, "image at slot #{m.slot} has no embeddings" unless m.embeddings
          unless m.embeddings.bytesize == m.rows * width * 4
            raise ArgumentError, "image at slot #{m.slot} has #{m.embeddings.bytesize} embedding bytes, expected #{m.rows * width * 4}"
          end
        end
        # An <|image_pad|> outside every image would be embedded as a token.
        return self if @media.empty?
        ids.each_with_index do |id, i|
          raise ArgumentError, "<|image_pad|> at slot #{start + i} outside an image" if id == IMAGE_PAD && !image?(start + i)
        end
        self
      end

      private

      # Index of the last image starting at or before slot.
      def image_before(slot)
        i = @starts.bsearch_index { |s| s > slot }
        i = @starts.size if i.nil?
        i.zero? ? nil : i - 1
      end
    end
  end
end
