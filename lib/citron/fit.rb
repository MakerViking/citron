require_relative 'compute'
require_relative 'qwen4_prompt_graph'
require_relative 'qwen4_verifier'
require_relative 'draft_graph'

module Citron
  # Upstream assumed a 24 GiB RX 7900 XTX and a 262,144-token default. Smaller
  # cards (e.g. a 16 GiB RX 6900 XT whose desktop also uses VRAM) need the
  # context sized to the VRAM the driver can still give this process.
  module Fit
    DEFAULT_CONTEXT = 262_144
    STEP = 4096
    # Command buffers, descriptor pools and driver bookkeeping measured under
    # 10 MiB on RADV. Keep headroom for desktop growth during a session.
    MARGIN = 320 * 1024**2

    module_function

    # Device bytes for the ordinary target (all trunk groups, the output head
    # and the shared prefill workspace) at this capacity and prefill batch.
    # With a DFlash2 drafter (a path or a DraftGraph), the target is the
    # verifier, whose groups add per-row prefix states and verification
    # schedules, plus the drafter's device arena (about 450 MiB in all at
    # batch 1024 for the Q8_0 drafter at width eight).
    def target_bytes(model, capacity, batch, draft: nil)
      layers = model.metadata.fetch('qwen4exp.block_count') - model.metadata.fetch('qwen4exp.nextn_predict_layers')
      if draft
        draft = DraftGraph.new(draft, 8, target: model) unless draft.is_a?(DraftGraph)
        groups = Qwen4VerifierGraph.groups(model, 0...layers, capacity, batch, taps: draft.taps, device_features: true,
                                           prompt_cache_layer: layers-1)
        head = Qwen4VerifierGraph.new(model, [], capacity, batch: 8, logits: true)
        extra = draft.device_bytes
      else
        groups = Qwen4CompletionGraph.groups(model, 0...layers, capacity, batch, prompt_cache_layer: layers-1)
        head = Qwen4.new(model, [], capacity, logits: true)
        extra = 0
      end
      groups.sum(&:resident_arena_bytes) + head.resident_arena_bytes + groups.first.workspace_bytes.to_i + extra
    end

    def budget_bytes(gpu_index = Compute.gpu_index)
      if (mib = ENV['CITRON_VRAM_BUDGET_MIB'])
        return Integer(mib) * 1024**2
      end
      info = Compute.device_info(gpu_index)
      info.fetch(:vram_budget) - MARGIN
    end

    # Largest multiple of STEP up to the requested context whose target layout
    # fits the budget. Returns [capacity, bytes, budget].
    def context(model, batch, requested: DEFAULT_CONTEXT, gpu_index: Compute.gpu_index, draft: nil)
      draft = DraftGraph.new(draft, 8, target: model) if draft && !draft.is_a?(DraftGraph)
      sizes = {}
      bytes_at = ->(capacity) { sizes[capacity] ||= target_bytes(model, capacity, batch, draft: draft) }
      limit = [requested, model.metadata.fetch('qwen4exp.context_length')].min
      budget = budget_bytes(gpu_index)
      bytes = bytes_at.(limit)
      return [limit, bytes, budget] if bytes <= budget
      low, high = STEP, (limit / STEP) * STEP
      low_bytes = bytes_at.(low)
      raise ArgumentError, format('the model needs %.2f GiB of VRAM but only %.2f GiB is available',
                                  low_bytes / 1024.0**3, budget / 1024.0**3) if low_bytes > budget
      # Device bytes grow linearly with capacity (K/V, pooled keys, scores), so
      # interpolate, then confirm against the exact layout.
      slope = (bytes_at.(low + STEP) - low_bytes).to_f / STEP
      guess = (low + ((budget - low_bytes) / slope).floor / STEP * STEP).clamp(low, high)
      guess -= STEP while guess > low && bytes_at.(guess) > budget
      guess += STEP while guess + STEP <= high && bytes_at.(guess + STEP) <= budget
      [guess, bytes_at.(guess), budget]
    end
  end
end
