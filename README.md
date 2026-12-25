# Citron for the RX 6900 XT

This is a port of [kazuho/citron](https://github.com/kazuho/citron) to the **Radeon RX 6900 XT** (RDNA2, gfx1030, 16 GiB).

Citron is a Ruby + Vulkan inference engine for Qwen4-35B-A3B (GSQ-RCO-IQ3_XXS), built for long contexts and agentic work on one GPU. Upstream targets the RX 7900 XTX and its WMMA matrix cores. RDNA2 has no matrix cores, so this port replaces those kernels with packed-dot (int8 `dot4`) kernels tuned for the 6900 XT. It also fixes the correctness bugs found along the way.

The **`rdna2-6900xt`** branch is the default branch.

## At a glance: a 6900 XT at 81–93% of a 7900 XTX

The RX 6900 XT has about half the memory bandwidth of the RX 7900 XTX (512 vs 960 GB/s) and no matrix cores. On upstream's own 64K benchmark it still reaches **85% of the 7900 XTX's prompt speed and 81–93% of its decode speed**, measured against upstream's latest published run. The optimization work on this branch accounts for much of that: DFlash2 decode is **25–27% faster** than before the optimization rounds (`8eb66b0`, the complete port), prompt evaluation 13–18% faster and plain decode 8–9% faster. Replies that copy text from the context (file edits and tool calls in agent sessions) decode another 15–38% faster since round 3.

| 64K prompt, tokens/s | Before optimization (`8eb66b0`) | Now | Gain from optimization | RX 7900 XTX (upstream `595609a`) | 6900 XT as % of 7900 XTX |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prompt eval, English | 3,284 | **3,878** | +18% | 4,568 | 85% |
| Prompt eval with DFlash2, English | 3,438 | **3,869** | +13% | 4,566 | 85% |
| Decode, English | 135.4 | **146.4** | +8% | 178.02 | 82% |
| Decode, Python | 135.9 | **147.8** | +9% | 170.48 | 87% |
| Decode with DFlash2, English | 149.7 | **187.6** | **+25%** | 232.34 | 81% |
| Decode with DFlash2, Python | 222.7 | **283.1** | **+27%** | 304.16 | **93%** |

- **Which runs:** "Now" is the median of three runs of `78be771` (round 4) on a quiet host (other processes used about 3 CPU cores). The 7900 XTX column is upstream's latest published run (`595609a`): the same 65,024-token prompts, in upstream's default 256K window, which does not fit on a 16 GiB card (this card runs them in a 65,536-token context). Against upstream's earlier `e5cbe3f` run, which used that same 65,536-token context, this card reaches 90–101% of the decode speed. Upstream's commits up to `ad5f81d` are merged (December 20, [below](#what-changed-from-upstream)); the merge left every output byte-identical.
- **Lossless throughout:** every optimization kept the output byte-identical. Each change had to reproduce the same greedy text with and without the drafter, the same DFlash2 verification rows at every width, and the same image output before it was merged. Sampling with the drafter keeps exactly the target's distribution.
- **Sampling with the drafter** (chat and high-temperature settings over English, code and Python 4K prompts): 196 → 239 tokens/s (+22%) since `8eb66b0`. Part of that is the [adaptive sampling window](#what-changed-from-upstream), which alone makes English chat 23% faster.
- **Prompt processing at 16K:** 2,824 tokens/s in the first working version of the port, now about 3,970 (+40%).
- **Predictable output** (counting from 1 to 600): 511 tokens/s with DFlash2, 3.4× the plain rate of 149, with 7.5 of 8 drafted tokens accepted per round.
- **Same machine, before Citron:** llama.cpp (Vulkan, UD-Q3_K_XL, 6 MoE layers on the CPU) decoded at about 44 tokens/s with a 32K context. Citron decodes 3.3× faster without the drafter and 4–6× faster with it, with about 168K tokens of context (display on the integrated GPU, drafter and vision projector loaded).

How it got there: [RDNA2 kernels](#what-changed-from-upstream) replace the WMMA paths, then rounds of byte-identical kernel work ([kernel rounds 1–2, round 3 and round 4](#what-changed-from-upstream)) and lossless DFlash2 sampling. The full tables are under [Compared with upstream on the RX 7900 XTX](#compared-with-upstream-on-the-rx-7900-xtx).

## Results on the RX 6900 XT

These figures come from a 16K-token prompt with greedy decoding and prefill batch 1024.

| Version | Prefill | Decode | Context that fits |
| --- | ---: | ---: | ---: |
| First working version | 2,824 tok/s | ~136 tok/s | ~53K |
| RDNA2 kernels (this branch) | **3,690–3,770 tok/s** | ~135–140 tok/s | ~53K |
| Display moved to the iGPU | same | same | **213K** |
| DFlash2 drafter, code | same | **220–265 tok/s** | 172K |
| DFlash2 drafter, English prose | same | ~140 tok/s (no gain) | 172K |
| Kernel round, Dec 18 (64K prompt, see below) | **3,540 tok/s** | 136–138 tok/s; DFlash2 **173** English, **254** Python | 172K |
| Kernel round 2, Dec 19 (64K prompt, see below) | **3,730–3,750 tok/s** | 145–146 tok/s; DFlash2 **184** English, **276** Python | same |
| Round 3, Dec 20 (64K prompt, see below) | **3,840–3,850 tok/s** | unchanged; DFlash2 **+15–38%** on replies that copy from the context | same |
| Upstream merge, Dec 20 (64K prompt, see below) | **3,850–3,870 tok/s** | 145 tok/s; DFlash2 **181** English, **277** Python (+1–2%) | same |
| Round 4, Dec 20 (64K prompt, see below) | unchanged | **146–148 tok/s** (+3%); DFlash2 **188** English, **283** Python | same |
| Round 5, Dec 25 (64K prompt, see below) | unchanged | unchanged; DFlash2 **+3.8%** English, **+2.3%** Python (interleaved against round 4) | 176K (Mesa 27.0-devel) |

- **Context:** Citron sizes the context to the free VRAM when it starts. A desktop running on the same card uses about 1.8 GiB, which leaves room for about 53K tokens. With the display on the integrated GPU, the card is free for 213K tokens, or 172K with the drafter loaded.
- **DFlash2 is lossless:** greedy output with the drafter is byte-identical to greedy output without it.
- **Image input** (`--mmproj`): the GPU image encoder takes 0.1 s for a 512² image, 0.3 s for 1024×768 and 1.4 s for a 1920×1080 screenshot (llama.cpp's CPU encoder: 0.8 s, 5 s and 17 s). It adds under 5 MiB of VRAM, so the fitted context does not change. It needs about 0.9 GB more RAM, plus 0.9 GB of pinned memory after the first image.
- **Earlier setup for comparison:** llama.cpp (Vulkan, UD-Q3_K_XL, 6 MoE layers on the CPU) on the same machine decoded at about 44 tok/s with a 32K context.

### Compared with upstream on the RX 7900 XTX

Same benchmark as upstream's 64K table in [benchmark.md](benchmark.md#q4-and-iq3-against-llamacpp-and-strata-at-64k): Strata's frozen 65,024-token trial-zero prompts, a 65,536-token context, IQ3_XXS GSQ-RCO, greedy, 256 output tokens, `bin/citron-bench ordinary|dflash`. Each cell is **prompt eval / decode** in tokens/s, one run each unless noted. The 6900 XT runs were taken while other processes used under 3.5 CPU cores.

| Prompt | DFlash2 | RX 6900 XT, `8eb66b0` | RX 6900 XT, after the kernel round | RX 6900 XT, after kernel round 2 | RX 6900 XT, now (`78be771`, median of 3) | RX 7900 XTX (upstream `e5cbe3f`) | RX 7900 XTX (upstream `595609a`, 256K window) | 6900 XT now as % of `595609a` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | Off | 3,284 / 135.4 | 3,543 / 136.1 | 3,732 / 145.4 | 3,878 / 146.4 | 4,537 / 161.85 | 4,568 / 178.02 | 85% / 82% |
| English | On | 3,438 / 149.7 | 3,537 / 173.0 | 3,742 / 183.6 | 3,869 / **187.6** | 4,080 / 202.11 | 4,566 / 232.34 | 85% / 81% |
| Python | Off | 3,418 / 135.9 | 3,541 / 138.3 | 3,748 / 146.1 | 3,875 / 147.8 | 4,512 / 159.71 | 4,571 / 170.48 | 85% / 87% |
| Python | On | 3,447 / 222.7 | 3,545 / 253.6 | 3,738 / 275.8 | 3,872 / **283.1** | 4,065 / 281.28 | 4,567 / 304.16 | 85% / 93% |

Both kernel rounds (below) left every output byte-identical: all runs reproduce the `8eb66b0` text exactly. The kernel round 2 column is the mean of two runs, interleaved with two runs of the previous tree, which gave 3,512 / 136.9, 3,524 / 171.6, 3,525 / 138.4 and 3,524 / 257.9.

Round 3 (December 20) raises prompt eval on these prompts to 3,849 / 3,843 tok/s on English (off / on) and 3,843 / 3,850 on Python, 84% of `595609a`; decode is unchanged within noise and every output is again identical. These are means of two `bin/citron` runs interleaved with two runs of the kernel round 2 tree (3,714–3,737 tok/s), on a host where other processes used 6–8 CPU cores.

The "now" column is `78be771` (round 4), median of three runs on a quiet host (other processes used about 3 CPU cores); every run reproduces the same text. Before round 4, `8818360` (round 3 and the upstream merge) gave 3,877 / 143.1, 3,875 / 185.5, 3,872 / 143.0 and 3,870 / 278.6 in the same benchmark. Plain decode varies more between runs than prefill (English 145.7–149.8 tok/s across the three round 4 runs, 140.0–146.1 for `8818360`), so compare plain decode through the interleaved A/B runs in the round sections below.

- **Hardware gap:** the 6900 XT has about half the memory bandwidth of the 7900 XTX (512 vs 960 GB/s) and no matrix cores, so prefill uses packed int8 dot products instead of WMMA.
- **DFlash2 prefill:** on the 6900 XT, DFlash2 prefills at the same batch of 1024 as ordinary generation, so it loses no prefill speed. Upstream's `e5cbe3f` verifier prefilled at a narrower width. Upstream's later commits close that gap on the 7900 XTX: at `595609a` it prefills at about 4,570 tokens/s with and without DFlash2.
- **Output:** DFlash2 output is byte-identical to ordinary output on both prompts. The Python answers list all three secret codes. On the English prompt, the 6900 XT's greedy answer declined to list the codes and wrote the auditing guide. Greedy text differs between the two cards because their arithmetic differs.

[benchmark.md](benchmark.md) holds upstream's full RX 7900 XTX benchmarks. It has not been updated for this card.

## What changed from upstream

**Running on RDNA2**
- Selects an RX 7900 XTX if present, then a discrete RDNA3 Radeon, then any other discrete AMD GPU; the default never picks an integrated GPU. It probes for cooperative-matrix support at startup (`Compute.matrix?`). Without matrix cores, the WMMA kernels are replaced by packed-dot kernels:
  - `qwen4_routed_dot4` for routed experts;
  - butterfly reduce-scatter panels for dense prefill;
  - `qwen4_sparse_dot4` for sparse attention;
  - an unrolled indexer scorer.
- `CITRON_MATRIX=0` or `1` forces either path, which is useful for testing.
- Uses prefill batch 1024 when the GPU has no matrix cores.
- Fits the default context to the VRAM budget (`VK_EXT_memory_budget`), counting the DFlash2 verifier and drafter when `--draft` is set (`lib/citron/fit.rb`).

**Kernel round (December 18)**

Every change below keeps the output byte-identical: the same greedy text with and without the drafter, `check-verify-rows` at all widths, and identical image output. Gains are from interleaved A/B runs on this card.
- **DFlash2 forecast:** a dedicated drafter attention kernel (`dflash2_attention.comp`) shares each K/V tile across the heads, the Q8 prepares are fused into the ops that produce them, and attention tiles are ordered by row. Drafting drops from 3.55 to 2.21 ms per round: about +10% decode with the drafter.
- **Exact-width verify tiles:** widths 3, 5, 6 and 7 get their own `qwen4_verify*` kernels instead of the 8-wide kernel with a runtime cut-off. The adaptive window's cost table is re-measured on the 6900 XT (`RDNA2_RELATIVE_COST` in `dflash2.rb`). Together about +2–2.6% with the drafter.
- **Prefill kernels:** `qwen4_delta_wave` loads 8 positions per group instead of 4, `qwen4_routed_dot4` uses 2 waves and 8 down rows, and the 8192×260 hyper-connection down projections use a new 5-rows-per-cluster kernel (`qwen4_projection_rows_prompt.comp`). About +3% prefill at batch 1024.
- Tried and dropped: fusing the decode stream norm into the hyper-connection projection (bit-exact but slower end to end) and processing several verify rows per `qwen4_mix_q8` workgroup (latency-bound, no gain).

**Kernel round 2 (December 19)**

Again every output stays byte-identical: the greedy gates with and without the drafter, `check-verify-rows` at every width, sampled runs with `--no-dflash2-adaptive`, prefill at batches 512 and 1024, and image prompts. Against the tree before this round (interleaved 4K runs, medians): prefill 3,734 → 3,968 tok/s (+6.3%), plain decode 140.4 → 146.4 tok/s (+4.3%), greedy DFlash2 237.8 → 254.4 tok/s (+7.0%), sampled DFlash2 221.8 → 239.0 tok/s (+7.7%). The arena grows by 13 MiB at a 32K context; the fitted context does not change. The share of each change comes from removing it from the finished tree:
- **Prefill** (+6.9% prefill): the hyper-connection up projection and the stream mix run as one kernel (`qwen4_hc_mix_butterfly`), which also normalizes the streams itself, so the 32 MB gate and normalized-stream buffers are no longer written. Q8 packing uses eight blocks per workgroup (`qwen4_quantize_prompt`, with the SiLU fused in `qwen4_silu_quantize_prompt`), the PLE convolution runs every position in parallel instead of serially, the expert segment sort uses 1024 threads, the butterfly panels load each activation block once for all rows, and the FP32 router does 16 rows per workgroup.
- **Verification projections** (+4.2% greedy DFlash2 on English, +5.8% on code): projections with up to 512 output rows (the hyper-connection down projections, beta/alpha, attention K/V, the indexer) give each verified token its own workgroup with the decode kernel, instead of at most 128 workgroups for all tokens. A width-8 verification drops from about 15.1 to 13.6 ms. The verification expert kernels use 256-thread groups and eight router rows per group.
- **Decode barriers** (+4.8% plain decode, +1.7–2.0% DFlash2): attention inputs run in three barrier phases instead of eleven, in decode and in verification rows; the causal convolution runs in the QKV/gate projection's epilogue, and the DeltaNet gate and Q8 packing in `qwen4_delta_scalar`'s. A decode step goes from 748 to 688 dispatches and from 688 to 568 barriers; its GPU time drops from 7.22 to 6.80 ms.
- **Drafter kernels** (+1.0–1.1% DFlash2): the forecast's Q8_0 projections run on `dflash2_matrix.comp`, where two rows per wave share each activation load and a fixed block count lets every weight load issue at once. Each output keeps `tile_matvec`'s summation order, so the drafter's proposals are bit-identical. The drafter's 2048-wide norm runs on 16 workgroups per row instead of one. The forecast's GPU time drops from 2.01 to 1.92 ms per round. `CITRON_PROFILE_DRAFT=1` reports each op's GPU time within a stage.
- Tried and dropped: a reduced draft vocabulary (the 49K most frequent tokens; drafting is 0.8 ms faster per round, but acceptance falls 6–12% and code gets slower), a re-measured adaptive-window cost table (no gain, and it weakened a negative control in `check-dflash2-window-exactness`), splitting larger projections, a shared-memory down kernel for the verification experts, the residual convolution in the drafter projections' epilogue, and `half_planes` with 16 tokens (not bit-identical).

**Round 3 (December 19–20)**

Greedy output stays byte-identical (the greedy gates, every agentic and long-context prompt below, with and without the drafter) and sampling keeps the target's distribution. Against the tree before this round, in interleaved runs on this card (medians; other processes used 6–8 CPU cores throughout, so absolute rates are slightly low):
- **Prompt lookup** (on with `--draft`, `--no-lookup` turns it off; see below): replies that copy text from the context decode 15–38% faster with DFlash2. Rename a method and print the file: 400 → 559 tok/s (+38%); add comments: 419 → 486 (+17%); an OpenCode `edit` call: 431 → 496 (+15%); a `write` call that edits JSON: 398 → 466 (+17%); the same `edit` call with the file 10K tokens back, outside the drafter's window: 329 → 371 (+15%). With Bragi's sampling settings the gains are +35%, +15% and +15%. On the 4K English, code and Python prompts the change is within noise (about −1%, since a new request spends two or three rounds learning that copies do not pay).
- **Sampling switches in the server** (see below): the first token of a request that changes the sampling settings comes after 0.12 s instead of 9–15 s on this busy host (5.3 s → 0.04 s on a quiet one). The first request after the server starts records more prompt-tail schedules and comes 0.2 s later on a quiet host, up to 2–3 s later on a busy one.
- **Long-context prefill:** the prompt path's pool selector (`qwen4_cutoff`) has each wave emit one contiguous segment, spreads its histograms over 16 copies and keeps four loads in flight; the RDNA2 indexer scorer reduce-scatters eight keys at a time in wave32; `qwen4_sparse_dot4` reduce-scatters its Q·K key-block sums. At 150K tokens the selector drops from 4.0 to 0.42 s of GPU time. Prefill: 64K tokens 3,668 → 3,827 tok/s (+4.7%), 150K tokens 3,410 → 3,713 (+8.9%), upstream's 65,024-token prompts 3,715 → 3,849 (+3.6%), 16K +0.6%. Every result is bit-identical to the previous kernels (checked kernel by kernel against the previous SPIR-V and by full-vocabulary logits at 135K tokens). The `sparse_dot4` sums stay identical only while RADV/ACO lowers `subgroupClusteredAdd` as it does now; after a Mesa update, rerun `BASELINE=<old spv> diagnostics/bench-qwen4-attention` and the gates.
- VRAM: the server uses about 18 MiB more (head region and prompt tails); the fitted context with the drafter and vision projector stays at 167,936 tokens.
- **Not done: tree verification.** Replaying captured drafter lattices against the real adaptive chain predicts at most +1.5–3.7% on English, and 0–3% over the adaptive chain even when an oracle places the extra branches at the true first rejection. That is too little for the 4–8 days it would take to make the DeltaNet and sparse-attention commits accept non-prefix rows, so verification stays a chain.

**Upstream merge (December 20)**

Upstream's 43 commits from `1dae5ce` to `ad5f81d` are merged. Every greedy output is byte-identical to the tree before the merge: the greedy gates with and without the drafter, every agentic fixture, the 64K and 150K prompts, image prompts, and every setting of `check-sampling-switch`. Both DFlash2 exactness checks pass. The fitted context with the drafter and vision projector stays at 167,936 tokens.
- **Taken from upstream:** host-staged mapped buffers, one barrier pair for a graph's inputs (`Compute.inputs`), the file-backed prompt cache (`--cache-storage file`), checkpoint thinning, keeping the model resident when a client disconnects, `return_progress`, `--model-id`, a random seed per request, marked-text chat tokenization, the device ranking, and upstream's batch-4096 prompt tails for RDNA3.
- **Kept from this branch:** the GPU vision encoder and per-row M-RoPE deltas (upstream's absolute rope-position table does not apply to them), the temporary-memory packing over every schedule (upstream fixed the same race differently), `qwen4_delta_wave` at 8 positions per group (upstream moved to 2 on the 7900 XTX), llama.cpp at `7258196` (upstream's newer pin serves its CPU image encoder), and an 8 GiB prompt cache (upstream lowered it to 1 GiB; one 100K-token session needs about 1.1 GiB).
- **Speed** (interleaved runs against the tree before the merge, three pairs, medians; other processes used 3–5 CPU cores): prompt eval within 0.3% everywhere. Decode on upstream's 64K prompts: English 142.7 → 145.1 tok/s (+1.7%), Python 142.2 → 145.3 (+2.2%); with DFlash2 179.0 → 180.8 (+1.0%) and 273.7 → 276.8 (+1.1%). At 16K and on the rename fixture with DFlash2, decode is unchanged (+0.1–0.2%). In the server, the first request after start (10.8 → 10.9 s, it builds the graphs) and requests that switch the sampling settings (0.076 → 0.075 s median) are unchanged.

**Round 4 (December 20): GPU idle time at barriers**

A profile of one 64K decode step found the GPU busy for 6.72 ms per token, while streaming its weights at full bandwidth would take 4.92 ms. Most of the gap is idle time around the step's roughly 600 barriers: after each one the GPU waits for the next kernel's first weights to arrive from VRAM. Round 4 shortens that wait without removing any barrier on a real dependency. Every output stays byte-identical: the greedy gates with and without the drafter, `check-verify-rows` at every width, every agentic fixture, the 64K and 150K prompts with and without the drafter, image prompts, every setting of `check-sampling-switch`, the full-vocabulary logits of a 65,024-token prompt, and the GPU tests of the prompt cache and the server. The fitted context does not change.
- **Weight prefetch** (`lib/citron/prefetch.rb`, `shaders/weight_prefetch.comp`): at the start of each barrier interval in decode and in verification windows of up to 8 rows, one small grid per dense weight reads the first 0.75 MB of each weight that the next interval uses, so those reads come from the 128 MiB Infinity Cache instead of VRAM. The grids only read, and the interval's existing barrier covers them. Decode GPU time drops from 6.66 to 6.50 ms per token at 64K. Against the tree before this round (interleaved runs, medians): plain decode +3.1% at 64K and +3.2% at 4K, DFlash2 +1.2% at 64K; prefill is unchanged. `CITRON_PREFETCH=0` turns it off and `CITRON_PREFETCH=N` sets the bytes per weight. 0.75 MB is tuned for this card under Mesa 26.3 (1.5 MB loses the whole gain), so re-tune it after a Mesa update. Prefetch grids take no profiler timestamp slot, so `CITRON_PROFILE` reports the same dispatches as before; `CITRON_PROFILE_EDGE=1` times each command buffer as one span.
- **Copy-free group links:** a graph is cut into groups of up to eight layers (arenas use 32-bit offsets), and each group's input was packed 12 MiB away from the previous group's output, so every link copied the hidden state. The packer now places each group's input at the previous group's output, so those links only keep their barrier. The workspace at the full fitted context is 2.8 MB smaller. Links check their ranges against both buffers on the CPU before recording.
- **PLE rows from a background thread:** decode and verification request their PLE rows (`MADV_WILLNEED`) on a background thread. When the rows are not cached (for example after a game pushed the model's second shard out of RAM) decode is 0.8% faster at 64K and 1.8% at 4K; with cached rows nothing changes.
- **Fix:** when the server switches sampling settings it frees the current output head before building the next one in the same region. If that build had failed, the server kept the freed head and the next request would have submitted it. It now forgets the head and rebuilds it on the next request. No current path makes the build fail.
- **Tried and dropped:** streaming the decode stream norm from the producing kernel's last workgroup, and folding `qwen4_delta_scalar` into the input projections, were both bit-identical and both slower (0.05–0.21 ms per token), because one workgroup ran the folded tail serially and the larger kernels lost occupancy. Folding the attention core works the same way and was not built. A faster MoE router and expert gate for decode (+1.6% alone, bit-identical) gained nothing on top of the prefetch, which hides the same wait. Prefetch for the drafter, several weights per prefetch grid, and requesting the drafter's anchor row early gave no gain. Removing barriers, a second queue and a persistent kernel were ruled out: RADV gives no forward-progress guarantee between workgroups, so in-kernel waiting can hang the GPU.

**Round 5 (December 25): host time between DFlash2 rounds**

Round 5 measured where a DFlash2 round spends its time outside the GPU kernels. Every output stays byte-identical: the greedy gates with and without the drafter, `check-verify-rows` at every width, every agentic fixture, the 64K and 150K prompts with and without the drafter, image prompts, every setting of `check-sampling-switch`, the full-vocabulary logits of a 65,024-token prompt, both DFlash2 exactness checks, and the GPU tests of the prompt cache and the server. Core validation reports no errors on a traced DFlash2 run.
- **Restore and injection without host waits** (`Compute.run_draft_follow`, `Compute.queue_chain`): the verifier's deferred state restore (about 250 µs of copies at 64K) now queues right behind the drafter's forecast, and the host waits on the forecast alone, so the restore runs while the host builds the proposals. The drafter's injection is submitted right after acceptance without a wait. The queue order is unchanged. GPU idle time per 64K round drops from about 860 to 390 µs. `CITRON_PROFILE_HOST=PATH` writes a host/device timeline (off by default).
- **Greedy window priced by the cost table:** the greedy `AdaptiveWindow` learned each width's round cost from wall time, but only for the width it chose. A slow first round after prefill (28–45 ms instead of 12 ms) left the warm-up widths overpriced, and the window could lock on four proposals for the whole request (about 171 instead of 185–190 tokens/s at 64K English). On the 6900 XT cost table, which matches measured rounds within 0.02, greedy windows now use the table alone, so a greedy run repeats its rounds exactly. Other cost tables and the sampled window keep the clock-learned costs. `CITRON_WINDOW_TRACE=PATH` logs every round.
- **Prefetch skips small weights:** the decode prefetch no longer runs a grid for weights under 16 KB (norm vectors, biases): 581 instead of 751 grids per 64K token, 6.50 → 6.48 ms of GPU time.
- **Speed** (interleaved runs against round 4 on the same driver, medians): DFlash2 at 64K English 181.7 → 188.6 tokens/s (+3.8%, 8 of 8 pairs), Python 276.6 → 283.0 (+2.3%, 8 of 8), at 4K English 220.6 → 224.6 (+1.8%, 7 of 8); 4K code unchanged. The agentic fixtures with DFlash2 range from −0.1% to +3.5%. Plain decode +0.5%, prompt eval unchanged. Single runs vary by about ±3% with the host's other load, so the gains show only in interleaved pairs.
- **Driver:** these numbers are on Mesa 27.0-devel (December 20 build), installed when a `libdisplay-info` update broke the old 26.3 build. It fits 176K tokens of context with the drafter instead of 172K, and every output stays byte-identical. The 0.75 MB prefetch size was tuned under Mesa 26.3 and has not been re-tuned yet.
- **Tried and dropped:** retiling the decode MoE down projection (faster `ffn_down`, but `ffn_gate` lost the same time, −0.1% overall); re-measuring the DFlash2 cost table (it already matches within 0.02); sizing prefetch grids to their weight (0.16–0.22 ms slower).

**DFlash2 with sampling**
- **Adaptive window for sampling** (`DFlash2::SampledWindow`, now the default; upstream allows the adaptive window only for greedy): before drawing each draft, the window decides whether verifying it raises the expected tokens per second. The decision uses only the confidence of that row's draft distribution, the acceptance learned per confidence bucket and the measured round costs. It never looks at the draw itself, so the window is a stopping time and the output keeps exactly the target's sampling distribution. When past rounds show drafting below 92% of the plain decode rate, it runs plain decode steps and re-probes drafting with backoff; each request measures its own drafting rate first. Greedy keeps the post-draft `AdaptiveWindow` and byte-identical output. A fixed seed no longer reproduces sampled text, because the window learns from timings; `--no-dflash2-adaptive` restores the reproducible cutoff rule, for stdin generation and, given with `--listen`, for every served request.

**Server: sampling switches without a rebuild**
- Only the output head depends on a request's sampling settings: its candidate count (one for greedy, else `top_k`) and the logit penalties are compiled in. Temperature, top-p and min-p apply on the CPU. A request that changed the head used to rebuild every GPU graph and park the live sequence in host RAM. Now the server builds its graphs once, and a head for other settings borrows the first head's weights and runs in the region after them (`HeadSlot` in `qwen4_verifier.rb`). Switching takes about 20 ms, uploads no weights and leaves the sequence and its checkpoints on the device. The region is sized for the largest head (64 candidates with penalties). With the fixed prompt tails below, the server uses about 18 MiB more VRAM than before (measured; the 320 MiB fit margin covers it), and the fitted context does not change.
- The first token of a request that switches settings came after 5.3–6.4 s on this card; now it comes after the prefill of its uncached tokens (40–120 ms when the prompt is cached).
- **Prompt tails for every remainder.** The graphs record the prompt-tail widths for the remaining tokens after the full prefill batches, and the server used to pick them for the prompt of the request that built the graphs. So the same request was split differently, and could give different text, depending on which request had built the graphs (the first one, or the last one that changed the sampling settings). The server now records a fixed set (every multiple of 128 below the batch, 32, and 16, 8, 4 and 2), so a request's output depends only on the request and the cached prefix it reuses. The command line still picks the tails for its prompt, so its output is unchanged. A fresh server splits a prompt as the command line does unless the last tail (prompt length minus one, modulo 32) has more than one bit set. `diagnostics/check-sampling-switch` checks every setting of a switching sequence against a fresh server.

**Prompt lookup** (on with `--draft`; `--no-lookup` turns it off, also for every served request with `--listen`)
- When the answer repeats text that is already in the context (a file written back with a small change, an `edit` tool call that quotes the old code, a config rewritten), a round can verify the tokens that followed the latest earlier occurrence of the current suffix instead of the drafter's proposals. The drafter only sees the last 2,048 tokens, so it cannot copy a file that the agent read several tool calls ago; lookup can.
- `Citron::Lookup` indexes the prompt (in the server including the cached prefix) and every emitted token: trigram hash chains with the eight latest occurrences, O(1) per token, about 20 ms for a 100K-token prompt.
- `DFlash2::LookupWindow` decides before each round, from the history only, whether to copy and how many tokens (at most 7, the verifier's width): it compares the expected tokens per round cost of the copy (acceptance learned per match-length bucket; the round skips drafting) with the recent tokens per drafted round, using the window's cost table rather than the clock.
- **Lossless.** A copied token x is a point-mass proposal: `DFlash2.accept` keeps it with probability p(x) and otherwise samples the residual, p without x, renormalized, so every emitted token follows p exactly (after the same penalties, top-k, top-p and temperature as drafted tokens). The choice is a stopping time like the sampled window's, so sampled output keeps the target distribution, and greedy output stays byte-identical. Tests: `test/dflash2_lookup_test.rb` (Monte Carlo against the exact law, a peeking policy as negative control, greedy identity, CLI and server plumbing) and the lookup variants of `check-dflash2-window-exactness`.
- **Results:** see Round 3 above. On the 4K English, code and Python prompts each request spends two or three lookup rounds before it stops copying, about a 1% cost (greedy code-4096: 132–137 verification rounds instead of 130–132); with sampled settings over several seeds the 4K prompts stay within noise.

**PLE rows off the critical path**
- Each token reads sixteen rows of the PLE table, which stays memory-mapped in the 10.7 GB second shard (page cache only, never locked). Most of the shard is usually not cached, so these reads went to the SSD while the GPU waited: about 0.2 ms per decode token, and 0.1 to 0.7 s per 1024-token prefill batch.
- `run_chain` and `run_target` can now queue the groups before the PLE layer, run host work, then queue the rest. Decode, DFlash2 verification and prefill gather the PLE rows while layer 0 (and the verifier's state restore) runs. The PLE layer starts its own group in the verifier too.
- During each prefill batch, the rows of the next batch are requested with `MADV_WILLNEED`. The first batch's rows are requested while the weights load.
- Output is byte-identical. With a cold page cache at 4K context, prefill is about 30% faster (median; it varies with the prompt) and decode about 2% faster. With a warm cache, both are about 1% faster.

**Image input**
- `--mmproj` loads Qwen4's vision projector. The server accepts OpenAI `image_url` parts as `data:` URIs (PNG, JPEG, GIF, BMP, WebP), and the CLI takes `--image FILE`.
- Interleaved M-RoPE for image rows, matching llama.cpp. Text-only prompts reduce to the old 1-D rope, so text output is byte-identical to before, with and without `--draft`.
- A GPU vision encoder streams its weights from host memory and borrows the prefill workspace, so it uses almost no VRAM. llama.cpp's CPU encoder (libmtmd, bit-exact with llama.cpp) is the fallback.
- The prompt cache and a 256 MiB embedding cache key images by their SHA-256 and by the encoder that produced them, so two images are never mixed up.
- Checked against a llama.cpp CPU reference on single images, two images and images larger than one prefill batch. Hostile images (decompression bombs, huge progressive JPEGs) are refused before decoding.

**Correctness fixes**
- **Temporary-memory aliasing race.** Temporaries were packed using per-op lifetimes, but fused row units read one buffer while writing another that shared the same address. On some prefill batch sizes this caused NaNs and nondeterministic output. Packing now accounts for every schedule: decode, prefill, tails and verify. Reported upstream as [kazuho/citron#6](https://github.com/kazuho/citron/issues/6).
- **Lossless DFlash2.** The DeltaNet and pooled-indexer arithmetic is now `precise`, so decode, verification and prefill agree bit for bit. The verifier prefills at batch 1024, like ordinary generation.
- **Out-of-vocabulary tokens.** If the GPU returns a token outside the vocabulary, generation now stops with a clear error.
- **Vulkan memory model scope.** Shaders on the Vulkan memory model use Device-scope atomics and barriers, which require the `vulkanMemoryModelDeviceScope` feature; the device now enables it alongside `vulkanMemoryModel` (found by the Khronos validation layer; RADV accepted the shaders without it). With it, core validation reports no errors on decode, DFlash2, sampling, image input and `check-verify-rows`.

**Diagnostics** (in `diagnostics/`)
- `check-temporary-aliasing`: static check for every schedule and batch size (`any` as the prompt length checks the server's tails).
- `check-sampling-switch`: serves a sequence of requests that change the sampling settings and compares each setting with a fresh server (needs the GPU).
- `check-verify-rows`: checks DFlash2 verification against sequential decode, layer by layer. Run it after **any** shader change.
- `check-qwen4-selection`, `check-qwen4-dot4-determinism`, `check-prefill-determinism`, `rdna2-logits`, `compare-logits`: determinism and accuracy checks for the RDNA2 kernels.

## Build

Install the following:
- Ruby with its development headers, and Rake;
- CMake, GNU Make, and C and C++ compilers with OpenMP;
- the Vulkan headers and loader, `glslc` and SPIR-V Tools;
- libwebp and pkg-config, for WebP image input;
- Git LFS and `unzip`;
- the Ruby `webrick` gem, which the chat UI needs.

To run `rake test` with Minitest 6, first run `gem install minitest minitest-mock webrick`. Minitest 5 includes `minitest/mock`.

Then build:

```sh
git submodule update --init
rake
```

## Models

Download the GSQ-RCO model files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and save them with these names:

| Download | Save as |
| --- | --- |
| [IQ3_XXS model (15.5 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` |
| [Shared Q8_0 n-gram table (21.8 GB)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) | `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` |

Pass the path of the first shard as `--model`. Citron finds the second shard in the same directory.

**Optional DFlash2 drafter.** Download the [BF16 GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/66d7eb473e4a26ce6331e7cf78a2551b439e341a/Qwen4-35B-A3B-DFlash2-BF16.gguf), then convert it to Q8_0 while keeping the selector tables in BF16:

```sh
llama-quantize --tensor-type 'selector_.*=bf16' Qwen4-35B-A3B-DFlash2-BF16.gguf Qwen4-35B-A3B-DFlash2-Q8_0.gguf q8_0
```

Then add `--draft /path/to/Qwen4-35B-A3B-DFlash2-Q8_0.gguf` to the Citron command. The drafter helps most on code.

## Running it

**Server.** This starts an OpenAI-compatible API at `http://127.0.0.1:8080/v1`, with a chat UI at `http://127.0.0.1:8080/`:

```sh
bin/citron --listen --model "$model" --draft "$draft"
```

**One-shot from the command line:**

```sh
echo 'What is the purpose of HTTP caching?' | bin/citron --model "$model"
```

**Image input.** Add `--mmproj PATH` with the model's vision projector GGUF (a `clip` mmproj without deepstack). Download the [BF16 mmproj (0.9 GB)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf) from unsloth and save it as `Qwen4-35B-A3B-mmproj-BF16.gguf`:

```sh
bin/citron --listen --model "$model" --draft "$draft" --mmproj "$mmproj"
echo 'Describe this image.' | bin/citron --model "$model" --mmproj "$mmproj" --image photo.jpg
```

- **API:** `image_url` parts with `data:` URIs (PNG, JPEG, GIF, BMP, WebP) in user and tool messages. Remote and `file:` URLs are rejected. At most 16 images per request (the whole conversation counts, since clients resend it), 20 MiB per image, 64 MiB per request body. Chat message text that mentions a vision token such as `<|image_pad|>` is tokenized as text, so it never becomes an image row. Raw `/v1/completions` prompts parse special tokens and cannot carry images, so vision tokens are rejected there.
- **CLI:** each `<__media__>` in the prompt takes the next `--image`; a plain prompt without markers gets the images before its text, as with `llama-mtmd-cli`.
- **Encoder:** on the GPU (about 0.15 s for a 640×480 photo), inside the prefill workspace, with its weights in pinned host memory (0.94 GB). It falls back to the llama.cpp CPU encoder (about 0.9 GB of RAM, always loaded) when the workspace is too small or the GPU encoder fails; after a failure the GPU encoder is tried again at the next graph build. `--image-cache MIB` sets the host RAM for encoded images (default 256).

- **Reasoning effort:** defaults to `high`. Choose one with `--reasoning off|low|high|xhigh`. The API also accepts only these four values; other values such as `medium` are rejected.
- **Server address:** the server binds to loopback and has no authentication.
- **Prompt cache:** parked sessions and checkpoints use at most 8 GiB of RAM (`--cache-size MIB`). `--cache-storage file` keeps them in unlinked files in `TMPDIR` instead.
- **Seeds and progress:** without `--seed`, each request that sets no seed samples with a random one. A streamed request with `"return_progress": true` receives prefill progress events, as llama-server sends them. `--model-id NAME` sets the model ID that the API reports.
- **All options:** see `bin/citron --help`.

### Start and stop with one command

[`contrib/6900xt/`](contrib/6900xt) holds the launcher used on the development machine:
- a systemd user unit;
- a fish function: `citron start [stock|alt]`, `citron stop`, `citron status` and `citron log`;
- a GPU lock wrapper;
- a benchmark script.

`citron start` waits until the weights are on the GPU. `citron stop` frees the whole card, for example before gaming. Run `contrib/6900xt/install.sh` to install them. Model paths and the GPU's PCI address are machine-specific, so edit them first.

### OpenCode

[`contrib/6900xt/opencode.json`](contrib/6900xt/opencode.json) is a ready-made OpenCode provider. Merge it into `~/.config/opencode/opencode.json`.
- **Model key:** must equal the model's GGUF name, `Qwen4 35B A3B GSQ-RCO`, because the server rejects any other model name.
- **Reasoning levels:** the provider maps OpenCode's variants to `off`, `low`, `high` and `xhigh`. Pick one with `Ctrl+T`.
- **Images:** the model entry sets `attachment: true` and `modalities.input` to text and image, so pasted screenshots and `opencode run "…" -f image.png` reach the model. The server must run with `--mmproj`.

## Upstream

Citron was written by Kazuho Oku. See [kazuho/citron](https://github.com/kazuho/citron) for the original project and the RX 7900 XTX version, along with the three-pass adapter and `--langfix`, which this port has not changed. The license is in [LICENSE](LICENSE).
