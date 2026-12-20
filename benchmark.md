# Citron benchmarks

## IQ3_XXS with 65,024 input tokens in a 256K window

At `595609a`, Citron processed each 65,024-token prompt from an empty cache in a 262,144-token window on one RX 7900 XTX. Rates are tokens/s from unprofiled greedy runs. Prefill covers the full prompt (`prompt eval`). Decode covers the 255 output tokens after the first. Ordinary cells are medians of four runs, DFlash2 cells one run each.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,568.3 | 178.02 | 4,565.9 | 232.34 |
| Python | 4,571.2 | 170.48 | 4,567.3 | 304.16 |

All responses returned the three requested codes, and every response was identical to the one at `96819db`. Ordinary decode runs gave 172.7–182.5 tokens/s on English and 167.8–181.1 on Python, within the two groups described below; DFlash2 runs vary by a few percent (other Python runs on these fixes gave 294.72 and 306.41). Image support (`33e70db`) had slowed greedy DFlash2 to 214–223 tokens/s on English: its rotary positions were one more input per graph group, and each input cost a pipeline barrier per round. Since `36db7c0`, a run uploads all its inputs between one pair of barriers, and `d21ecfb` no longer copies the rotary positions at each round's commit. Prefill remains about 1% below the commit before image support (4,611–4,620 tokens/s for `5e44c20` in alternating English runs): `595609a` builds text-only rotary positions from one range, but about 60 ms of the remaining difference is still spent computing them, and the rest is spread over the GPU kernels.

### Q4_K_S

At `ee2e7d6`, the same runs on GSQ-RCO Q4_K_S, the 4.50-bpw K build, gave these rates. Ordinary cells are again medians of four runs, DFlash2 cells one run each.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 3,906.9 | 151.66 | 3,416.0 | 210.93 |
| Python | 3,893.6 | 151.65 | 3,407.7 | 262.41 |

Its 18.09 GiB of resident weights, against 13.06 GiB for IQ3_XXS, peak the board at 22.02 GiB instead of 16.51 GiB. With less memory free, Citron's automatic prefill batch falls from 4,096 to 768, and to 512 for DFlash2. Decode reads more expert weight per token. All responses returned the three requested codes. A 261,673-token prompt also completed at the full 262,144-token window, in both modes.

### Changes at `96819db`

At `96819db`, the same runs gave 4,556.2, 180.27, 4,558.2 and 234.54 on English, and 4,554.2, 176.85, 4,542.9 and 303.25 on Python. Both modes used prefill batch 4,096; DFlash2 used the Q8_0 drafter with adaptive verification. All four responses returned the three requested codes. The previous README figures were measured at `8ecd8fb`. As a same-session control on the same card, `8ecd8fb` gave 4,564.3, 176.31, 4,080.2 and 207.36 on English, and 4,557.7, 171.19, 4,094.8 and 301.38 on Python (ordinary cells again medians of four runs).

Single ordinary decode runs fell into two groups near 168 and 185 tokens/s on both builds: 167.9–184.6 on English and 168.1–179.3 on Python for `8ecd8fb`, and 168.8–185.0 and 167.4–185.1 for `96819db`. The ordinary decode path is unchanged; the medians differ within that spread.

DFlash2 prefill rose 11.7% on English and 10.9% on Python. The verifier now prefills at the ordinary width of 4,096 instead of 512, for 0.1 GiB more peak VRAM (17.06 GiB). This also changed the DFlash2 continuations: DFlash2 output now equals ordinary decode output on both prompts, as it does at any shared prefill width. Greedy DFlash2 decode therefore ran on different texts, with 2.58 instead of 2.30 tokens per round on English and 3.75 instead of 3.70 on Python. With temperature 1, top-k 20, top-p 0.95 and seeds 1 through 4, both builds gave the following emitted rates.

| Workload | `8ecd8fb`, seeds 1–4 | Mean (tokens/round) | `96819db`, seeds 1–4 | Mean (tokens/round) |
| --- | --- | ---: | --- | ---: |
| English | 191.4, 226.4, 167.4, 191.0 | 194.0 (2.24) | 201.9, 201.8, 173.8, 211.8 | 197.3 (2.25) |
| Python | 317.6, 284.6, 278.5, 193.4 | 268.5 (3.45) | 327.6, 279.1, 304.4, 331.1 | 310.6 (4.15) |

The sampled runs add `--temperature 1 --seed N` to the `dflash` command in the reproduction section below. Python's samples accepted more tokens per round on the changed continuations.

To isolate the verifier changes, a control kept both builds at prefill width 512, where they produce identical outputs. Alternating `8ecd8fb` with `b424caa` over two rounds, greedy DFlash2 rose 5.7% on English and 3.4% on Python, and sampled DFlash2 with seeds 1 through 6 rose 4.9–5.5% on English and 2.2–7.3% on Python. On the 2,019-token prompt of `diagnostics/bench-qwen4-verifier`, width-8 verification fell from 10.86 ms at `8ecd8fb` to 9.82 ms at `96819db`. The changes: the DeltaNet state is recomputed for the accepted rows at commit instead of snapshotting every verification row, which also frees 420 MiB of snapshot buffers; DeltaNet coefficients, pooled index-key rings and DeltaNet output reductions are computed for all verification rows at once; and decode and verification kernels are declared as row units where the graph records them. DFlash2 output equals ordinary decode at the same prefill width, and all 29 accepted-prefix cases of `diagnostics/bench-qwen4-verifier` match sequential decoding.

### DFlash2 verifier profile

GPU timestamps at `087f61f` and `da9006a` cover the same draft tokens and verification widths. Each time is the mean across 85 width-four English rounds or 36 width-eight Python rounds, summed over 40 target layers. Effective bandwidth counts the compact weights used by each stage once per distinct expert or shared tensor per round. Physical VRAM traffic can differ due to cache hits and repeated loads.

| Stage | English ms, before → after | English GB/s | Python ms, before → after | Python GB/s |
| --- | ---: | ---: | ---: | ---: |
| Router and input packing | 0.511 → 0.195 | 165 → 431 | 0.557 → 0.244 | 151 → 346 |
| Expert selection and grouping | included in gate/up → 0.131 | — | included in gate/up → 0.131 | — |
| Expert gate/up | 1.486 → 1.256 | 454 → 537 | 2.617 → 1.826 | 400 → 574 |
| Expert down and residual update | 0.868 → 0.813 | 436 → 465 | 1.340 → 1.264 | 438 → 464 |
| **Router and experts combined** | **2.865 → 2.396** | | **4.514 → 3.465** | |
| All verifier dispatches | 9.986 → 9.600 | | 13.901 → 12.851 | |

The verifier shares router rows across positions and reuses decoded gate/up weights in registers when several positions select an expert. The down projection visits the same output rows across positions and accumulates each token’s routed, shared, and residual contributions in one dispatch. Grouping down by expert in a separate experiment took 1.41 ms on width-eight Python before the merge and residual update.

## Returning to a cached conversation

At `e5cbe3f`, a single RX 7900 XTX served the IQ3_XXS Python prompt with 65,024 input tokens in a 262,144-token window. The client requested up to 20 tokens with greedy decoding. Each time is one end-to-end HTTP measurement, including the complete response. The full-prefill control kept weights resident. Within each mode, the restored and full-prefill responses matched byte for byte.

| Decoder | Full prefill and decode | Restore session and decode | Input tokens reused |
| --- | ---: | ---: | ---: |
| Ordinary | 14.808 s | 0.319 s | 65,023 |
| Adaptive DFlash2 (Q8_0) | 16.706 s | 0.294 s | 65,023 |

To reproduce, start `bin/citron --listen 8080 --model "$model"`, adding `--draft "$draft_gguf"` for DFlash2. POST the frozen Python prompt from `build/verifier/strata-code.prompt` verbatim to `/v1/completions` with `prompt_cache_key` set to `A`, `temperature` and `presence_penalty` set to zero, and `max_tokens` set to 20. Send three short prompts with keys `B`, `C`, and `D` to park A. Time the original A request again, then repeat it with `cache_prompt` set to `false` for the full-prefill control. The default session count and host memory budget were used in both modes.

## IQ3_XXS with 261,673 input tokens in a 256K window

At `e5cbe3f`, both trial-zero prompts contained 261,673 tokens in a 262,144-token window. Each row represents one ordinary run and one adaptive DFlash2 run on a single RX 7900 XTX. Each run generated 256 tokens with greedy decoding. Prefill uses the full `prompt eval` timer. Decode counts the 255 tokens emitted after the first. Rates are in tokens/s.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 4,131.6 | 140.29 | 3,716.2 | 162.27 |
| Python | 4,082.1 | 141.43 | 3,685.6 | 221.39 |

Both prompts ask for the same three codes from inventory records, then request either an English guide or a Python module. The Python DFlash2 response returned all three codes with their correct record numbers before starting the module. The other three responses declined to list the codes. DFlash2 emitted 2.22 tokens per verification round on English and 3.64 on Python.

## Reproduce the IQ3_XXS results

Build Citron and download the two IQ3_XXS model shards as described in the [README](README.md#build). From the repository root, set `model` to the first shard and `draft_gguf` to the Q8_0 DFlash2 drafter. The README uses Strata’s frozen 65,024-token trial-zero prompts in the default 262,144-token window. Run each mode sequentially. The `english` and `python` presets use greedy decoding, a 256-token output limit and the automatic prefill batch.

```sh
prompts=https://raw.githubusercontent.com/nicejunjie/Strata-rdna3/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/benchmarks/prompts/Qwen4
mkdir -p build/verifier
for kind in english code; do
    curl -fsSL "$prompts/$kind/65024-r0.json" -o "build/verifier/$kind-r0.json" || exit 1
    ruby -rjson -Ilib -rcitron/sampling -e '
      text = JSON.parse(File.read(ARGV.fetch(0))).fetch("text")
      print Citron::Sampling.new(reasoning: "off").format_prompt(text)
    ' "build/verifier/$kind-r0.json" > "build/verifier/strata-$kind.prompt" || exit 1
done
target=iq3
context=262144
for prompt in english python; do
    bin/citron-bench ordinary --model "$model" --prompt "$prompt" --context-size "$context" --label "$target-$context-$prompt-ordinary"
    bin/citron-bench dflash --model "$model" --draft "$draft_gguf" --prompt "$prompt" --context-size "$context" --label "$target-$context-$prompt-dflash"
done
```

For the 64K-window comparison, set `context=65536` and repeat the generation loop. For Q4, also set `target=q4` and point `model` to the first UD-Q4_K_M shard. Both targets use the same Q8_0 drafter. Each label saves a response and timing log under `build/iterate/`.

For the near-full-window runs, start with the 262,144-token fixtures. Omit records 1 through 24 to leave room for generation while preserving all three retrieval codes and the final instruction.

```sh
for kind in english code; do
    curl -fsSL "$prompts/$kind/262144-r0.json" -o "build/verifier/$kind-256k.json" || exit 1
    ruby -rjson -Ilib -rcitron/sampling -e '
      lines = JSON.parse(File.read(ARGV.fetch(0))).fetch("text").lines
      lines.slice!(2, 24) # Keep the introduction and record zero, then resume at record 25.
      print Citron::Sampling.new(reasoning: "off").format_prompt(lines.join)
    ' "build/verifier/$kind-256k.json" > "build/verifier/strata-$kind-256k.prompt" || exit 1
done
```

Use the same decoding settings on the longer prompts.

```sh
for kind in english code; do
    prompt=build/verifier/strata-$kind-256k.prompt
    bin/citron-bench ordinary --model "$model" --prompt "$prompt" --context-size 262144 --temperature 0 --limit 256 --label "iq3-$kind-256k-ordinary"
    bin/citron-bench dflash --model "$model" --draft "$draft_gguf" --prompt "$prompt" --context-size 262144 --temperature 0 --limit 256 --label "iq3-$kind-256k-dflash"
done
```

For a quick run with a prompt shipped in the checkout, use `bin/citron-bench ordinary --model "$model" --prompt examples/summary-prompt.txt --limit 96`.

## Citron on `09eaf05` and `dac59b9`

Each row is one run per revision on the same RX 7900 XTX. The frozen trial-zero English and Python prompts each contain 65,024 tokens in a 65,536-token context. Each process generated 256 tokens with greedy sampling and Q8 target K/V. DFlash2 used the Q8 drafter, adaptive verification, a maximum width of eight, and the default confidence cutoff of 0.35. Runs used the production prefill batch for each model and decoder and ran sequentially.

All rates are tokens/s. **Prefill** covers the first 65,023 positions and matches the boundary in the Strata comparison. **PP** is the `prompt eval` rate over all 65,024 positions, including the final target output head, for comparison with llama.cpp. **TG** counts the 255 tokens emitted after the first. Model loading and tokenization are outside both prompt timers. DFlash2 prompt processing includes drafter feature injection.

| Target | Prompt | DFlash2 | Batch | Prefill (09eaf05) | PP (09eaf05) | TG (09eaf05) | Prefill (dac59b9) | PP (dac59b9) | TG (dac59b9) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Q4 | Python | Off | 4,096 | 4,381.9 | 4,379.0 | 106.14 | 4,389.7 | 4,386.9 | 109.85 |
| Q4 | Python | Adaptive | 4,096 | 4,377.8 | 4,374.9 | 206.17 | 4,369.6 | 4,366.8 | 208.02 |
| Q4 | English | Off | 4,096 | 4,368.4 | 4,365.3 | 106.94 | 4,369.2 | 4,366.3 | 109.23 |
| Q4 | English | Adaptive | 4,096 | 4,381.2 | 4,378.2 | 153.55 | 4,367.6 | 4,364.7 | 150.22 |
| IQ3 | Python | Off | 768 | 3,659.1 | 3,657.6 | 143.06 | 3,665.7 | 3,664.2 | 148.41 |
| IQ3 | Python | Adaptive | 512 | 3,446.3 | 3,445.0 | 239.38 | 3,440.1 | 3,438.7 | 240.68 |
| IQ3 | English | Off | 768 | 3,672.9 | 3,671.4 | 142.93 | 3,662.2 | 3,660.7 | 148.89 |
| IQ3 | English | Adaptive | 512 | 3,446.8 | 3,445.4 | 169.58 | 3,441.1 | 3,439.7 | 171.45 |

All 16 runs matched their saved 256-token controls byte for byte. For every model, prompt, and mode, full-prompt PP on the two revisions agreed within 0.4%. Each cell is a single measurement. The llama.cpp and upstream Strata figures in the comparison below are from earlier runs on the same card.

## Q4 and IQ3 against llama.cpp and Strata at 64K

Each cell gives **PP / TG** in tokens per second. PP measures fresh prompt processing. TG measures emitted output, including accepted proposals when DFlash2 is on. Each engine read the same frozen 65,024-token trial-zero prompt at a 65,536-token context, with greedy generation, Q8 target K/V and a 256-token output limit. Q4 is UD-Q4_K_M. IQ3 is GSQ-RCO-IQ3_XXS.

| Target | Prompt | DFlash2 | Citron (Dec 10) | Citron (`e5cbe3f`) | llama.cpp Vulkan | Upstream Strata |
|---|---|---|---:|---:|---:|---:|
| Q4 | Python | Off | 4,393 / 108.99 | 4,580 / 137.17 | 2,063 / 77.46 | 4,669 / 61.80 |
| Q4 | Python | On | 4,397 / 194.19 | 4,611 / 209.95 | 1,255 / 48.90 | 4,480 / 119.69 |
| Q4 | English | Off | 4,386 / 105.85 | 4,641 / 136.82 | 2,055 / 77.15 | 4,702 / 62.11 |
| Q4 | English | On | 4,387 / 141.26 | 4,629 / 165.95 | 1,294 / 37.21 | 4,383 / 103.38 |
| IQ3 | Python | Off | 3,661 / 145.78 | 4,512 / 159.71 | 1,905 / 81.43 | 3,370 / 73.50 |
| IQ3 | Python | On | 3,441 / 228.62 | 4,065 / 281.28 | 1,801 / 72.21 | 3,411 / 143.77 |
| IQ3 | English | Off | 3,658 / 142.40 | 4,537 / 161.85 | 1,913 / 81.25 | 3,333 / 73.59 |
| IQ3 | English | On | 3,441 / 155.74 | 4,080 / 202.11 | 1,801 / 51.38 | 3,341 / 104.83 |

Citron at `e5cbe3f` used prefill batch 4,096 for Q4 and ordinary IQ3, and 512 for IQ3 with DFlash2. Its PP column uses the full `prompt eval` timer. The December 10 Citron runs used batch 768 for ordinary IQ3. Their ordinary PP used time from readiness to first output on both models. The llama.cpp and Strata figures are the December 10 comparison measurements on this card. Strata’s Q4 Python DFlash2 rate is the median of three runs. Other cells are single runs.

Upstream Strata used its official RX 7900 engine 0.1.76, release 0.2.28, with prompt chunks of 8,192. The target-only control used one-token verification with zero proposals. llama.cpp used revision `7258196bf` with its default 2,048 logical and 512 physical batch slots. Prior ordinary IQ3 runs with 8,192 slots reached 2,488 PP on Python and 2,483 on English. [llama.cpp batch sweep](#same-card-comparison-with-llamacpp-vulkan)

For new ordinary and DFlash2 runs, compare Citron's `prefill` line against Strata's `prefill` line (65,023 positions here). Compare `prompt eval` against llama.cpp's prompt evaluation (all 65,024 positions, including the final target output head). Both Citron timers begin after model readiness and tokenization and include host input gathering. DFlash2 includes prompt feature injection. First-token latency is reported separately.

For example, the ordinary Q4 Python run at `e5cbe3f` reported 4,582.4 tok/s for 65,023 prefill positions and 4,579.7 tok/s for all 65,024 prompt positions.

At `e5cbe3f`, Citron returned the three requested codes in all eight runs. In the December 10 comparison, all three engines returned them on Q4 and on IQ3 Python and declined on IQ3 English.

### Did speculative generation regress after the prefill changes?

The following Python runs used the same card, prompt, greedy sampler, Q8 drafter, prompt batch of 512 and maximum verification width of eight. The older version was rebuilt from `e39e321`. Each older run reproduced its archived 256-token answer byte for byte. The current build produced a different continuation for both checkpoints.

| Target | Citron revision | Time to first token | TG | Verification rounds | Emitted tokens/round | Draft ms/round | Target verify ms/round |
|---|---|---:|---:|---:|---:|---:|---:|
| IQ3 | Earlier | 22.199 s | 246.85 | 61 | 4.180 | 2.444 | 14.426 |
| IQ3 | Current | 18.932 s | 231.02 | 70 | 3.643 | 2.358 | 13.354 |
| Q4 | Earlier | 24.071 s | 165.41 | 59 | 4.322 | 2.499 | 23.555 |
| Q4 | Current | 20.392 s | 117.90 | 64 | 3.984 | 2.659 | 31.055 |

Both current runs reached the first token sooner and needed more target rounds to emit the same number of tokens. Earlier native runs reached 261.87 on IQ3 and 250.91 on Q4 with the same respective answers and round counts as the rebuilt earlier version. The current Q4 run at 512 repeated at 231.62 TG, with the same output and 64 rounds, averaging 14.66 ms in verification. The 117.90 TG run alone overstates the effect of changing revisions.

`--batch` sets the maximum number of known prompt tokens per prefill pass. During TG the target verifies the anchor plus the proposals actually made in that round. With four proposals, the verifier selects its five-position schedule even if prefill used 512 or 4,096 positions. [Prompt batch selection](lib/citron/qwen4.rb) · [Verification width selection](lib/citron/qwen4_verifier.rb)

Two Q4 Python controls isolated the continuation and timing effects.

* **Change prefill while keeping current generation code.** At batch 512, the earlier prefill schedules on the current engine reproduced all 256 older output tokens and all 59 rounds at 248.95 TG. Switching only sparse prompt attention to its matrix implementation changed the continuation and used 76 rounds. With the full current schedules the target's very first greedy token changed from ID 939 to 19170. This prediction precedes the drafter's first forecast.
* **Hold the generation workload fixed.** A diagnostic captured each anchor, proposal ID, accepted length and next token from the older run. Forcing that trace through each target held the 59 windows and their lengths fixed, including 199 accepted proposals. Average target verification was 14.70 ms on the older build at 512, 14.75 ms on the current build at 512 and 16.79 ms on the current build at 4,096. The median eight-position windows took 15.58, 15.59 and 17.79 ms respectively. The target states still came from each run's own prefill.

GPU timestamps over the same 20 eight-position windows put pooled-key scoring at 0.441 ms with the private batch-512 layout and 1.006 ms with the shared batch-4,096 layout. Attention rose from 0.954 to 1.304 ms and backbone tile projections from 4.479 to 4.759 ms. Routed gate/up stayed near 3.33 ms. A short-window scoring kernel now loads a key tile once for up to eight queries and reads persistent keys directly from the layer's private storage. On the wide layout this cut median scoring time to 0.712 ms. The scalar and tiled kernels matched on every score and unwritten causal tail. Three complete Q4 Python runs reproduced the 256-token control and its 70 rounds at 152.54, 196.29 and 195.72 TG.

A fresh-process repeat on frozen Q4 Python trial one measured host input gathering separately from the GPU submission and wait. Both runs returned identical text in 72 rounds. The first gather incurred 1,083 major page faults, read 136,097,792 bytes from storage and took 287 ms. The repeat incurred zero major faults, read zero bytes and took 27 ms. GPU submission and wait took 1,218 and 1,160 ms respectively. TG rose from 148.76 to 184.36. The additional host time accounted for about 79% of the generation-time difference on this pair. These are file-backed input embeddings, including the host PLE table. The earlier 117.90 TG run did not record page faults.

The input gather now issues Linux read-ahead advice for the exact rows in a short block before dequantizing them. This lets storage service multiple pending reads. The model layout and GPU allocations stay the same. A controlled Q4 trial-zero run used the real checkpoint and prompt, ran prefill normally, and replaced only the PLE file mapping for generation with a private sparse file containing byte-identical pages for the recorded windows. Each process started with those pages cold. All 70 rounds, their commit lengths and all 256 output tokens matched ordinary production generation.

| Q4 Python DFlash2, batch 4,096 | Storage read during input gather | Major faults during gather | Total gather time | TG |
|---|---:|---:|---:|---:|
| Cold PLE pages, demand reads | 23,724,032 bytes | 5,487 | 691 ms | 120.35 |
| Cold PLE pages, block read-ahead | 23,724,032 bytes | 0 | 74 ms | 186.92 |
| Original model files, warm gather, block read-ahead | 0 bytes | 0 | 28 ms | 194.19 |

With both fixes and warm embedding rows, Q4 Python at batch 512 reached its first token in 20.399 s and generated at 223.98 TG. At batch 4,096 it took 14.799 s and generated at 194.19 TG. Time from readiness through the 256th token was 21.54 s at 512 and 16.11 s at 4,096. The two batches continued to produce different texts in 64 and 70 rounds respectively.

An independent host-only replay gathered the PLE rows from the earlier 59-round trace in alternating order with read-ahead off, on, on and off. Dropping only the private test file's cached pages before each pair yielded 473–480 ms for cold demand reads and 41 ms for cold block read-ahead. Warm gathers took 12–17 ms, and all eight output digests matched.

### Why IQ3 Python fell from 261.87 to 228.62 TG

In the historical peak run, generating 255 more tokens after the first took 61 rounds averaging 15.96 ms. The later run needed 70 rounds averaging 15.93 ms. The lower yield (4.180 to 3.643 tokens per round) accounts for the throughput change on this prompt.

Four consecutive GPU controls used the current engine, the same native Q8 drafter, the same verification schedules, batch 512 and the same frozen 65,024-token Python input. The controls substituted the prefill schedules from `e39e321` and varied the sparse attention implementation independently.

| Other prefill schedules | Sparse prompt attention | First token (s) | Rounds | Accepted / proposed | TG |
|---|---|---:|---:|---:|---:|
| Earlier | Earlier | 21.835 | 61 | 196 / 363 | 258.96 |
| Earlier | Matrix | 20.486 | 64 | 193 / 381 | 244.12 |
| Current | Earlier | 20.109 | 62 | 200 / 346 | 259.24 |
| Current | Matrix | 18.901 | 70 | 188 / 397 | 227.89 |

The matrix kernel narrows its multiply operands to FP16 and accumulates in FP32. The earlier kernel computes query-key products in FP32 and combines them in a different order. Switching only sparse prompt attention on the current schedules changed the target's first greedy token, before the first forecast. With earlier attention the answer began “The three secret codes are”, and with matrix attention it began “ALPHA-7391”. All four outputs retrieved all three codes. The all-earlier schedules reproduced the historical 256-token output byte for byte. Switching only attention recovered roughly 260 TG on this prompt with a different continuation and 1.21 s longer to first token.

### Adaptive DFlash2 verification length

To reproduce earlier greedy DFlash2 measurements in this document, select `--dflash2 cutoff`.

`bin/citron-bench dflash --prompt python --trial 1` uses adaptive verification by default for greedy generation. For an explicit selection use `--dflash2 adaptive`, `--dflash2 cutoff` or `--dflash2 off` in place of the positional mode. The direct `bin/citron --draft FILE` runner accepts `--no-dflash2-adaptive` to select the cutoff policy. Sampled DFlash2 defaults to cutoff. The drafter computes its usual eight-position block once. Each candidate prefix earns one token for the anchor plus one for each consecutive correct proposal. The controller estimates that yield by multiplying conditional acceptance probabilities along the proposed path, then divides by the measured cost of a complete round at that width. It verifies the prefix with the highest estimated tokens per second.

The first 12 rounds use the baseline confidence cutoff of 0.35. The controller calibrates forecast confidence in eight bins, with six prior observations weighted by forecast confidence and a 0.97 decay per round. It updates acceptance only through the first rejected proposal. Timing estimates start from the earlier Q4 width replay and update from the current request. The policy can extend a prefix past the first low-confidence token or shorten one that passed the cutoff. It allocates no additional GPU buffers.

The held-out comparison used frozen trials one and two for both English and Python, a fresh process and controller per run, 65,024 input tokens, 256 greedy output tokens, and the production prompt batch for each checkpoint. Baseline and adaptive order alternated across prompts and trials. Both modes ran on the same RX 7900 XTX.

| Checkpoint | Prompt | Trial | Baseline TG | Adaptive TG | Change |
|---|---|---:|---:|---:|---:|
| Q4 | English | 1 | 134.73 | 142.78 | +6.0% |
| Q4 | English | 2 | 152.34 | 160.53 | +5.4% |
| Q4 | Python | 1 | 185.36 | 191.47 | +3.3% |
| Q4 | Python | 2 | 180.69 | 188.73 | +4.4% |
| IQ3 | English | 1 | 171.01 | 177.94 | +4.1% |
| IQ3 | English | 2 | 158.55 | 162.73 | +2.6% |
| IQ3 | Python | 1 | 267.31 | 270.68 | +1.3% |
| IQ3 | Python | 2 | 221.45 | 227.61 | +2.8% |

Each adaptive answer matched its baseline byte for byte. Across the eight pairs, time for the 2,040 tokens after first emission fell from 11.558 to 11.120 seconds, a 3.94% increase in aggregate TG. The target checked 2,845 proposals in 719 rounds with adaptation and 3,207 in 718 rounds at the default cutoff. Most of the 65k-input request time was prefill; total time from readiness through final emission was 146.75 seconds across the eight baseline runs and 146.28 seconds across the adaptive runs.

Repeating trial one in the opposite order gave +3.3% on Q4 English, +3.2% on Q4 Python, −1.1% on IQ3 English, and +2.5% on IQ3 Python. Aggregate TG across those four pairs improved 2.0%, and every answer again matched its initial baseline. These timings cover greedy single-sequence decode at 64k context on this card.

## Native DFlash2 on the RX 7900 XTX

Citron uses a Q8_0 drafter with BF16 selector tables. It records the five-layer drafter, the 2,048-position F16 sliding K/V cache, and the learned top-16 selector in Vulkan. It queues accepted-feature injection and the next forecast together. The verifier and drafter share the five tapped feature buffers and the target’s packed vocabulary head. The GPU reads the two sparse selector embedding tables from 242.50 MiB of host-visible memory. The mask embeddings stay on device, and Ruby gathers one anchor embedding per forecast.

| Target and workload | Prompt tokens | Previous emitted tok/s (`ce72d36`) | Native emitted tok/s | Native input tok/s |
|---|---:|---:|---:|---:|
| UD-Q4_K_M, greedy Python, Q8 draft, batch 128 | 65,024 | 216.33–217.15 | 250.90–252.13 | 1,969–1,970 |
| UD-Q4_K_M, greedy Python, Q8 draft, default batch 512 | 65,024 | — | 250.91 | 2,982 |
| GSQ-RCO-IQ3_XXS, greedy Python, Q8 draft, batch 512 | 65,024 | 224.30 | 261.87 | 2,932 |
| GSQ-RCO-IQ3_XXS, sampled RFC code, former BF16 draft, batch 512 | 53,145 | 219.95 | 234.05 | 2,712 |
| GSQ-RCO-IQ3_XXS, sampled RFC code, Q8 draft, batch 512 | 53,145 | — | 233.30 | 2,714 |
| GSQ-RCO-IQ3_XXS, sampled RFC prose, Q8 draft, batch 512 | 53,140 | — | 190.87 | 2,705 |

Both Python checkpoints reproduced their respective 256-token controls byte for byte. The larger Q4 batch cut time to first token from 33.01–33.03 s to 21.80 s with the same acceptance and output. Q4 accepted 199 out of 345 proposals in 59 rounds. Two runs spent 2.39–2.44 ms/round on feature injection and drafting, 14.69–14.72 ms on verification, and 0.012–0.013 ms on the CPU commit. The original upstream Strata comparison on this Q4 prompt measured 120.08 emitted tok/s and 2.28 ms/round for its draft update and forecast. The two engines verified at different speeds and accepted different numbers of tokens. [Upstream comparison](#original-strata-on-the-same-rx-7900-xtx)

In a direct Q8 versus full BF16 native comparison on IQ3, greedy Python emitted identical text at 261.87 and 248.90 tok/s respectively. Sampled RFC prose reached 190.87 and 175.43 tok/s. Sampled RFC code was essentially tied at 233.30 and 234.05 tok/s. Q8 emitted 404 tokens and BF16 emitted 390. Both functions compiled against the H2O header and passed all nine window-accounting cases. The 707-token prose response discussed multiplexing, both flow-control windows, GOAWAY retry semantics and the signed H2O window field. The BF16 candidate-score audit used the same synthetic features and anchor tokens as the old engine. Across 28 predicted positions, 15 or 16 of the 16 candidate IDs matched at every position. On the same synthetic inputs using the Q8 drafter and Q4 target embedding and head, candidate overlap ranged from 4 to 16 out of 16. The native draft uses Citron’s projection arithmetic. The target still verifies each emitted proposal, and sampled output can change at a fixed seed.

At width eight the raw Q8 drafter has 272.35 MiB of device-resident weights in a 298.73 MiB arena including K/V and scratch. The former BF16 drafter had 511.41 MiB of device-resident weights in a 537.79 MiB arena. These figures exclude the target arenas. The Q4 verifier uses 22.831 GiB at batch 128 and 23.212 GiB at batch 512. Keeping a private Q8 vocabulary head cost another 515 MiB on Q4. In an eight-row, 248,320-logit selector benchmark, retaining candidates in wave registers reduced median submit-to-completion time from 0.384 to 0.138 ms. Both selectors matched a CPU sort including cutoff ties. After filling the 2,048-position K/V cache, four injections crossing the ring boundary produced identical candidate prefixes at widths two, four and eight. Repeating a forecast also gave identical scores. A 264-token document exposed a pre-existing difference between ordinary and verifier prefill at a 1,024-token capacity. Using the ordinary matrix attention kernel for full 16-row tiles fixed the first-token discrepancy. The Q8 verifier then reproduced all 32 ordinary greedy tokens at widths two, four and eight.

```sh
q4=build/iterate/official/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
bin/citron-bench dflash --model "$q4" --draft build/iterate/draft-q8.gguf --batch 128 --prompt python
bin/citron-bench dflash --prompt python
bin/citron-bench dflash --prompt rfc-code
```

## Whole-model comparison with Strata

The current RX 7900 XTX baseline is the official upstream Strata engine. Earlier comparisons with the RDNA3 fork below are historical. [Same-card results and output checks](#original-strata-on-the-same-rx-7900-xtx)

The RTX 5090 report used UD-Q4_K_XL and short chat prompts. Its median 232.9 emitted tok/s allowed suffix proposals with the neural drafter disabled. Q8 MTP reached 293.2 emitted tok/s. The published RX 7900 XTX results used UD-Q4_K_M, 65,024 input tokens, int8 K/V and a Q8 DFlash2 model, reaching 227.5 emitted tok/s on English and 269.8 on Python. The respective fresh-prompt rates were 8,452 input tok/s at 32k on the 5090 and 6,916 near 64k on the 7900. [RTX 5090 report](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-03-community-rtx-5090-qwen4-35b-a3b/README.md) · [7900 XTX report](https://github.com/nicejunjie/Strata-rdna3/tree/05397852a) · [One-card configuration](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/docs/qwen4/strata-qwen4-best-1gpu.json)

| Boundary | Strata implementation | Citron implementation |
|---|---|---|
| Ordinary target | The CUDA branch records target work for graph replay. The RDNA3 fork has a persistent HIP worker queue inside its Q4 expert projection. Gate/up completion publishes a counter per expert group, allowing its down tiles to consume the activation. | Ruby records all 40 layers and the output head. One Vulkan queue submission per token includes three FFN dispatches in each layer. Expert selection runs on the GPU. |
| Verification and commit | RDNA3 records recurrent inputs and reconstructs the accepted prefix. | The verifier saves seven full prefix states per recurrent layer and retains the live state after full acceptance. |
| Draft and target resources | With an identity vocabulary, the RDNA3 drafter binds the target output weights directly. | The drafter binds the target’s five feature buffers and packed Q8_0 or Q6_K vocabulary weights on the same Vulkan device. |
| Prefill | The published RDNA3 configuration lends expert-cache space to prefill and uses chunks up to 8,192 on the 24 GiB card. | The target keeps its experts resident and uses a prompt batch of 768 for ordinary generation and 512 for verification on long prompts. |

[CUDA verification graph](https://github.com/zacharyblasczyk/Strata/blob/80f10c765f5be2245b2740b103349a2310dcad93/engine/src/core/verify.cpp) · [HIP expert queue](https://github.com/nicejunjie/Strata-rdna3/blob/05397852a/src/kernels/cuda/iq_kernels.cu#L4558-L4637) · [HIP recurrent commit](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/src/core/verify.cpp#L3550-L3615) · [Draft head binding](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/src/core/dflash2.cpp#L379-L405)

On the 7900 XTX, Citron's ordinary UD-Q4_K_M run on English trial zero reached 3,107 input and 128.36 emitted tok/s. English trials one and two reached 96.33 and 105.67 emitted tok/s. With a Q8 drafter prepared from this target, full recurrent snapshots and prompt batch 512, the corresponding English DFlash2 rates were 33.41, 35.70 and 36.38 emitted tok/s. The target arenas alone used 23.212 GiB. The drafter reported a separate 1,030 MiB device model buffer, 11 MiB of K/V and 31 MiB of compute workspace. The sum exceeds the card's 24 GiB. These figures measure allocation sizes. The driver can place or migrate buffers, and the benchmark does not measure that traffic directly.

English trial zero holds the input, target checkpoint, Q8 drafter and 256 greedy output tokens fixed. Each run accepted 154 of the same 407 proposals in 101 rounds. The target arena sizes come from the graph layout at a 65,536-token capacity. Timings come from individual runs. The compact-update rows record the experiment in commit `61abad9`.

| Prefix storage | Prefill batch | Target arenas (GiB) | Input tok/s | Verify ms/round | Emitted tok/s |
|---|---:|---:|---:|---:|---:|
| Full states | 512 | 23.212 | 1,047 | 69.56 | 33.41 |
| Compact updates | 512 | 22.865 | 2,931 | 21.30 | 91.41 |
| Full states | 128 | 22.831 | 1,946 | 13.14 | 133.57 |
| Compact updates | 128 | 22.484 | 1,943 | 12.69 | 139.59 |

Reducing the prompt scratch alone recovered most of the verification throughput. The compact update records saved a further 356 MiB at either batch width. At width 128 Citron used 12.69 ms for verification, 4.29 ms for drafting and 1.06 ms for commit and feature injection. At this trial's yield of 2.525 emitted tokens/round the published English median would allow 11.10 ms for the entire round. Expert scheduling and rollback both cover only part of that gap.

On the production GSQ-RCO-IQ3_XXS checkpoint with more memory headroom, English trial zero reached 128.31 emitted tok/s with full snapshots and 110.56 with compact updates, with identical output and proposal counts. Verification rose from 10.62 to 13.13 ms/round. The IQ3 regression led to removing the compact path. On the project brief and the 53,145-token RFC code prompt, the compact path passed all 29 rejection and acceptance cases, matching the sequential candidate rows and every next-token logit.

An earlier control ran the locally built Strata-rdna3 HIP verifier at width one with suffix lookup disabled. On English trial zero both the Q4 and IQ3 controls produced 256 rounds, zero proposals and incoherent continuations that diverged from Citron on the first token. The Q4 timing was 103.27 emitted tok/s and the IQ3 timing was 115.69. Numerical parity remains unresolved for this local build.

On a repeat with both UD-Q4_K_M shards checked against their published SHA-256 hashes, ordinary decode on the same RX 7900 XTX gave the following rates. Each engine received the frozen trial-zero token IDs with a 256-token generation limit. The Strata-rdna3 build at `5a2a4d3` used the width-one HIP graph with zero proposals in all 256 rounds.

| Prompt | Citron emitted tok/s | Local Strata-rdna3 emitted tok/s |
|---|---:|---:|
| English | 126.67 | 102.38 |
| Python | 100.28 | 103.17 |

Neither fork run returned any of the three requested codes. The Python DFlash2 run also produced incoherent text and omitted all three codes. We exclude this build from performance comparisons.

### Original Strata on the same RX 7900 XTX

The official upstream Linux RX 7900 engine 0.1.76 from release 0.2.28 ran with its bundled HIP runtime. The package SHA-256 was `ea4cbcc9255c7a905fc7287236ae31ed2946bfc5081fe0283944bc31c72f9c8d`. Both engines received the same 65,024 input token IDs for each trial-zero prompt, the same UD-Q4_K_M checkpoint, int8 target K/V, a 65,536-token capacity and a greedy 256-token output limit. DFlash2 used the Q8 drafter with a 248,320-token head, maximum block width eight and the engines' respective 0.35 confidence cutoffs. Each number below comes from one fresh process. [Upstream RX 7900 package](https://github.com/Niko1221/Strata/releases/download/v0.2.28/strata-q4-lite-0.1.76-linux-x86_64-hip-rx7900.tar.gz)

| Prompt | Citron ordinary | Strata ordinary | Citron DFlash2 | Strata DFlash2 |
|---|---:|---:|---:|---:|
| English, emitted tok/s | 126.67 | 62.11 | 131.32 | 57.86 |
| Python, emitted tok/s | 100.28 | 62.25 | 203.38 | 120.08 |

On Python both engines returned all three hidden codes and began the requested module. On English, Strata returned all three codes and began the guide. Citron declined the request in both modes. Its English throughput therefore measures a different task outcome. Citron's speculative answers matched its own ordinary answers byte for byte on both prompts. Strata's speculative text first diverged from its ordinary text at byte 694 on English and byte 10 on Python. On Python the first difference was the capitalization of “Codes”. Even with the drafter resident in both runs, forcing verification to width one still gave a different continuation from the normal speculative run.

On Python, Citron averaged 4.32 emitted tokens per round versus Strata's reported 3.57. Citron spent 4.84 ms drafting, 15.10 ms verifying and 1.25 ms committing and injecting features. Strata spent 2.28 ms updating and running its drafter. Its verifier reported 20.52 ms per round waiting for the rings. Strata filled 9,168 GPU expert slots out of 10,240 and reported 1.30 CPU-routed experts per layer. Citron kept its experts on the GPU. The counters give a location for the wait and do not isolate its cause.

Forcing both engines to verify eight rows each round gave 166.47 emitted tok/s for Citron and 88.49 for Strata on Python. The respective draft times were 4.75 and 2.24 ms. In separate instrumented runs, Citron's Vulkan timestamp group containing the vocabulary projection averaged 0.730 ms and Strata's corresponding native projection took 0.733 ms. Those timings give little basis for attributing the draft-time gap to the vocabulary weight read. Profiling changes graph execution in both engines.

A separate drafter-only control filled the 2,048-position window with synthetic features, injected four more positions, synchronized, then forecast the same eight rows twice at the same position. Both candidate lattices matched byte for byte. Across 76 warm pairs, llama.cpp's graph-reuse counter stayed flat on every forecast following injection and advanced on every immediate replay. Median times were 3.67 and 2.75 ms. With graph reuse disabled, the two medians were 3.66 and 3.50 ms. This isolates about 0.75 ms on a warm replay. Normal decoding alternates feature injection and prediction, which require different graphs.

At `ce72d36`, Citron kept the eight-row forecast graph allocated while a second workspace wrote the accepted features directly into its existing K/V cache. The two paths use the same model tensors and Vulkan backend. Forecast workspace on the Q4 run fell from 30.91 MiB to 7.95 MiB. The injector used another 1.50 MiB on the GPU when tested with feature batches up to 32 rows. That implementation reused the GGML computation graph. The llama.cpp Vulkan backend walked its nodes and recorded GPU commands during execution. Upstream Strata captures the drafter’s GPU commands and replays them. The timing difference attributable to command recording remains unmeasured.

| 65,024-token Python trial zero | Draft ms/round before | Draft ms/round after | Emitted tok/s before | Emitted tok/s after |
|---|---:|---:|---:|---:|
| UD-Q4_K_M | 4.84 | 3.66 / 3.71 | 203.38 | 217.15 / 216.33 |
| GSQ-RCO-IQ3_XXS, consecutive old/new runs | 4.46 | 3.51 | 211.14 | 224.30 |

On Q4 the two new runs reproduced all 256 tokens, the 59 rounds and the 199 accepted proposals. One spent 3.66 ms forecasting and 1.33 ms committing and injecting per round. Upstream's 2.28 ms covers its feature update and forecast together. On IQ3 the old and new runs reproduced all 256 tokens and accepted 195 proposals in 62 rounds. In an earlier IQ3 Python run the new build measured 100.47 emitted tok/s with 35.54 ms/round in target verification. Consecutive old/new runs had 13.86 and 13.59 ms of verification. The cause of the unusually slow target measurement is undetermined.

An isolated Q8 test injected 2,048 positions, then alternated one through eight accepted features across 80 rounds. Each implementation forecast seven successors after every injection. All 609,280 bytes of candidate IDs and scores matched the previous implementation. After four warm-up rounds the primary graph was reused on 76 of 76 first forecasts, compared with zero of 76 before. Median forecast time in this test fell from 3.65 to 2.79 ms. Alternating forecast widths two, four and eight also preserved every candidate ID and score.

On the sampled 53,145-token RFC code prompt, consecutive old/new runs with the BF16 draft measured 207.31 and 219.95 emitted tok/s. Forecast time fell from 4.82 to 3.77 ms per round. An earlier new-build run measured 195.89 tok/s and spent 14.33 ms verifying versus 12.25 ms in the repeat. All runs generated the same 368 tokens, and the generated C function passed all nine flow-control cases.

Prefill favored upstream. On Python, elapsed time to first token after model readiness was 33.39 s in Citron at batch 128 and 15.14 s in Strata at batch 8,192. The upstream Windows report used a different checkpoint and speculative method. With UD-Q4_K_XL and three-position MTP it reported medians of 3,766 prefill and 112.2 decode tok/s on a 60,944-token document. The 32 GB host held all the experts needed by the prompt scratch area in RAM after tuning. That report measured throughput without a correctness check. [Upstream Windows benchmark](https://github.com/Niko1221/Strata/blob/main/docs/bench-results/2026-12-06-community-rx-7900-xtx-32gb-ram-qwen4-ud-q4-k-xl/README.md)

```sh
q4=build/iterate/official/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
draft=build/iterate/compare-q4-draft-head.gguf
diagnostics/prepare-dflash2 build/iterate/draft-q8.gguf "$q4" "$draft"
bin/citron-bench ordinary --model "$q4" --prompt english --label q4-control
bin/citron-bench dflash --model "$q4" --draft "$draft" --batch 128 \
    --prompt english --label q4-snapshots --expect build/iterate/q4-control.txt
bin/citron-bench strata-target --model "$q4" --prompt english --label q4-width-one
bin/citron-bench strata-dflash --model "$q4" --prompt python --label q4-strata-python
bin/citron-bench dflash --model "$q4" --draft "$draft" --batch 128 --prompt python --label q4-citron-python
```

The Strata modes default to the upstream executable at `build/iterate/upstream-rx7900-qwen4/strata`. Use `--strata-bin FILE` to select another installation, `--fixed-window 8` to measure full verification windows or `--profile draft` to collect drafter GPU timestamps.

### Why the upstream engine prefills the Q4 Python prompt faster

These runs used the 65,024-token Python trial zero on the same RX 7900 XTX, UD-Q4_K_M target, 65,536-token context and Q8 DFlash2 drafter. Effective input throughput divides the full prompt length by time to first token after model readiness. The timing table uses one uninstrumented run per configuration.

| Engine | Tokens per prefill batch | Time to first token | Effective input tok/s |
|---|---:|---:|---:|
| Citron | 512 | 21.80 s | 2,982 |
| Citron | 768 | 21.12 s | 3,079 |
| Upstream Strata | 512 | 30.32 s | 2,144 |
| Upstream Strata | 8,192 | 15.14 s | 4,295 |

Strata borrows expert-cache slots for prompt workspace. Increasing its batch from 512 to 8,192 increased the loan from 0.33 to 2.21 GiB, cut the number of chunks from 127 to eight, and switched all 40 layers from staged expert kernels to fused int8 kernels. With eight routed experts per token and 256 experts per layer, a full chunk supplies an average of 16 routed rows per expert at 512 and 256 at 8,192. Larger groups amortize fetching and preparing each expert's weights over more tokens.

A GPU-only Strata control at 512 recorded 96,677 expert transfers over the prompt and 11.82 s in the GPU timeline's copy-wait category. At 8,192 the default path also ran every expert on the GPU. It recorded 18,216 transfers and 0.01 s in that category. The default 512 run gave 34,950 expert instances to the CPU and streamed 61,457. Those transfer waits explain part of Strata's own sensitivity to batch width. Citron keeps the routed weights resident across chunks. Increasing its batch to 768 gained 3.2% in effective throughput and reproduced the same eight-token output prefix. At width 1,024, its target arenas for this context total an estimated 23.79 GiB, plus 0.29 GiB for the Q8 drafter, exceeding the card’s 24 GiB before driver allocations.

At fixed width 8,192, two instrumented Strata runs measured the effect of its RDNA3 matrix-kernel defaults. With the defaults enabled, the GPU timeline took 13.76 s, including 1.41 s in prompt attention. With `STRATA_GFX11_WMMA_DEFAULTS=0`, it took 53.77 s, including 25.07 s in attention. Both ran eight chunks and used fused int8 expert kernels throughout. The switch changes 11 settings together, the workspace loan rose to 2.97 GiB, and the eight-token output prefixes differed. This measures the effect of the configuration as a whole.

For Citron at 512, GPU timestamps cover 64,512 tokens in complete batches and sum to 20.72 s. The three dense panel projection shaders took 5.50 s, routed gate/up and down projections took 4.89 s, and the sparse attention QK and value shaders took 3.08 s together. The two projection groups account for half the measured GPU time. Both use packed dot products and subgroup reductions. The upstream engine enables RDNA3 matrix-core prompt kernels. Its timing categories group operations differently, so the traces give no direct per-kernel decomposition of the gap between engines.

Use `bin/citron-bench dflash --model "$q4" --batch 512 --prompt python --profile full` for the Citron shader timings and the corresponding `strata-dflash` command with `--batch 8192` for upstream timings. Set `STRATA_PREFILL_CPU_SHARE=0` to repeat the 512-token GPU-only Strata control.

### One model-wide prefill workspace on the 7900 XTX

The `experiment/shared-prefill-workspace` branch at `875ecf9` shares one Vulkan scratch allocation across the 40 layers. The compact weights and the 65,536-position KV cache remain resident. At width 1,024 the target layout shrank from 23.79 to 22.60 GiB. At 8,192 it used 23.64 GiB, including 1,102 MiB of shared scratch, plus 0.29 GiB for the Q8 drafter. These are allocation sizes. The 8,192-token configuration completed both ordinary and DFlash2 generation on the card.

Each row below is one uninstrumented run of Python trial zero with the same 65,024 input tokens and a limit of 256 emitted tokens. First-token timing starts at model readiness.

| Engine and layout | Batch width | Time to first token | Effective input tok/s | Emitted tok/s |
|---|---:|---:|---:|---:|
| Citron DFlash2, production | 512 | 21.802 s | 2,982 | 250.91 |
| Citron DFlash2, production layout on experiment branch | 512 | 21.648 s | 3,004 | 247.05 |
| Citron DFlash2, shared | 1,024 | 24.230 s | 2,684 | 181.49 |
| Citron DFlash2, shared | 2,048 | 24.135 s | 2,694 | 180.75 |
| Citron DFlash2, shared | 4,096 | 23.701 s | 2,744 | 179.41 |
| Citron DFlash2, shared | 8,192 | 23.830 s | 2,729 | 167.20 |
| Citron ordinary, shared | 8,192 | 23.842 s | 2,727 | 101.00 |
| Upstream Strata DFlash2 | 8,192 | 15.140 s | 4,295 | 120.08 |

All four shared-workspace DFlash2 runs returned byte-identical text, including the three codes requested in the prompt. Ordinary greedy decoding at width 8,192 reproduced all 256 emitted tokens. The wide answer first differed from the production answer at byte 175. Production DFlash2 needed 59 rounds, compared with 73 for the wide answer, so the decode rates also reflect differences in the generated sequence.

An intermediate GPU trace compared complete batches only, covering 64,512 tokens at 512 and 57,344 at 8,192. Routed gate/up and down projections fell from 75.7 to 60.3 microseconds per input token. Sparse attention's value accumulation rose from 27.6 to 47.8 microseconds. The three dense panel projections together moved from 85.3 to 83.0 microseconds. The value-accumulation regression alone exceeded the routed-projection saving. These timings exclude the final partial batch and predate the final wide shader changes. They identify two expensive paths but do not assign the entire difference from Strata to either one.

Layer replay on the first 8,192 real prompt embeddings compared one wide dispatch with sixteen 512-token dispatches. Layers 0, 2, 4 and 20 reproduced every output row bit for bit given the same input. In a staged replay of layer 1, the normalized input matched and the BF16 `ple_key` projection differed by up to 4.77e-7 in the first differing row. The replay establishes a batch-sensitive arithmetic difference. Its contribution to the later greedy-token divergence is unresolved.

```sh
bin/citron-bench ordinary --model "$q4" --batch 8192 --prompt python --limit 256 --label wide-target
bin/citron-bench dflash --model "$q4" --batch 8192 --prompt python --limit 256 \
    --label wide-dflash --expect build/iterate/wide-target.txt
```

### Matrix-core prefill on the 7900 XTX

Both engines ran on the same RX 7900 XTX. Each fresh process received the same 65,024 trial-zero input token IDs, UD-Q4_K_M target, 65,536 context slots, int8 target K/V, Q8 DFlash2 and greedy generation of 256 tokens. Effective input throughput divides the full prompt length by time from model readiness to the first token. The prefill column uses each engine's own timer for the first 65,023 positions. Model loading and tokenization precede both timers.

| Prompt and DFlash2 engine | Batch | First token | Effective input tok/s | Reported prefill tok/s | Emitted tok/s |
|---|---:|---:|---:|---:|---:|
| Python, Citron | 4,096 | 14.957 s | 4,347 | 4,350 | 193.49 |
| Python, original Strata | 8,192 | 15.250 s | 4,264 | 4,480 | 119.69 |
| English, Citron | 4,096 | 14.958 s | 4,347 | 4,350 | 141.89 |
| English, original Strata | 8,192 | 15.523 s | 4,189 | 4,383 | 103.38 |

Python entries are medians of three runs per engine. Citron's first-token times were 14.957, 14.909 and 15.001 s at commit `414b0b6`. The 14.909 s run also sampled the VRAM counter. Strata's were 15.428, 15.250 and 15.240 s. English entries are single runs. The engines generated different text and both retrieved all three codes on each prompt. Citron's Python continuation was byte-identical across its three runs.

Citron's old 512-token default took 21.802 s on this prompt. A shared workspace by itself took 23.701 s at batch 4,096. The new kernels unpack compact weights into workgroup memory and reuse those tiles for RDNA3 matrix multiplies with FP32 accumulators. Gate and up share their activation tile and emit the Q8 input for the down projection directly. Sparse attention reuses each selected key across eight query heads and accumulates the associated values before writing partial results. In the 260-output hyperconnection projection, a 64-row tile processes the 256 low-rank channels and a packed-dot kernel computes the four residual gates.

GPU timestamps during development measured 3.58 s for the earlier routed kernel and 2.88 s for its matrix replacement across 61,440 complete-batch positions. Computing pooled index scores on matrix cores cut 0.89 s to 0.34 s on the same number of positions. In a separate 768-wide trace, sparse attention and its reduction went from 3.07 s to 1.73 s over 64,512 positions. These are intermediate timings with different batch sizes. The end-to-end figures above include the final partial batch, embedding gathers and cache updates. The scheduler runs the aligned portion of the final batch through the matrix pipeline and computes just the persistent state in the last layer before processing the final prompt token.

Ordinary greedy decoding took 14.952 s to first token and reproduced all 256 tokens of the speculative Python answer. The ordinary target allocated 22.490 GiB including 21.150 GiB of resident weights. In the DFlash2 target, the 4,096-wide layout allocated 23.070 GiB including 551.2 MiB of shared scratch and the same 21.150 GiB of weights. Its 512-wide layout allocated 23.222 GiB. The Q8 drafter uses another 0.292 GiB. With the old 512-wide DFlash2 path, the first token arrived 6.85 s later and subsequent generation reached 250.91 tok/s on a different continuation. With the new kernels and a 768-token override, the same Python prompt took 18.622 s to first token and subsequent generation reached 228.36 tok/s.

The three Python DFlash2 runs each spent 0.067 s of the prompt phase injecting features into the drafter. Upstream's log places drafter setup and verification graph capture between its reported prefill and first token. In a separate target-only Python run, upstream reported 4,669 prefill tok/s and reached the first token in 14.732 s, versus Citron ordinary's 14.952 s. Moving each two-column recurrent state update into one wave reduced that kernel's time from 1.14 s to 0.95 s over 61,440 positions. Its complete state and all valid output rows matched the 64-lane reference bit for bit on a padded 127-token test. The 5,900 tok/s target remains open.

On the separate 53,145-token RFC 9113 and H2O header prompt, the IQ3_XXS target with 262,144 context slots ran at the default 512-wide batch. It reached 3,361 effective input tok/s and 204.14 emitted tok/s. At batch 4,096 it reached 3,437 and 159.28 respectively. The generated C functions from both runs compiled against H2O and passed all nine window-accounting cases.

The matrix attention check compares nine selected-context lengths against the FP32 split-softmax reference. Maximum absolute output error was 0.0000830. The pooled indexer test covers causal boundaries, a partial 16-row tile and multiple groups of keys. Splitting each FP32 query into high and low components before narrowing to FP16 reduced the maximum absolute score difference from the FP32 reference to 0.0000086.

```sh
bin/citron-bench dflash --model "$q4" --prompt python --limit 256 --label local-python
bin/citron-bench ordinary --model "$q4" --prompt python --limit 256 \
    --label target-python --expect build/iterate/local-python.txt
bin/citron-bench strata-dflash --model "$q4" --batch 8192 --prompt python --limit 256 --label upstream-python
```

### GPU memory and the 256k context

These measurements used greedy Q8 DFlash2 on the same RX 7900 XTX. The AMD driver reported 23.984 GiB of VRAM and 0.026 GiB in use before each run. The peak is the board-wide `mem_info_vram_used` counter sampled every 50 ms across model loading, prefill and generation. Pass `--vram` to `bin/citron-bench` to repeat the measurement.

| Target | Allocated context | Actual input | Batch | Peak board VRAM | Time to first token |
|---|---:|---:|---:|---:|---:|
| UD-Q4_K_M | 65,536 | 65,024 | 4,096 | 23.416 GiB | 14.909 s |
| UD-Q4_K_M | 98,304 | 98,239 | 4,096 | 23.760 GiB | 23.429 s |
| GSQ-RCO-IQ3_XXS | 262,144 | 262,072 | 512 | 17.357 GiB | 91.043 s |

The two longer inputs contained repeated excerpts of RFC 9113 with distinct codes near the beginning, middle and end. Both runs returned all three codes in order. The IQ3 run processed 2,879 input tokens/s to first token. Its target arena occupied 17.020 GiB including 13.060 GiB of resident weights. The native Q8 drafter added 0.292 GiB. On Q4 with 65,536 slots, the corresponding target and drafter allocations totaled 23.362 GiB.

Q4 occupies 21.150 GiB in resident weights. At 262,144 positions, its ten attention layers use 2.65625 GiB for Q8 keys and values, plus 0.15625 GiB for pooled index keys. Recurrent state, scratch and the output head's working buffers also need space. At this capacity the ordinary graph layout totals 24.068 GiB even at batch one. The minimum eight-row DFlash2 target totals 24.855 GiB, plus 0.292 GiB for its drafter. These two Q4 figures come from the graph allocator. The 262k GPU run above used IQ3.

Two independent IQ3 contexts of 262,144 slots each would fit the board's memory budget with one shared copy of the weights. Duplicating the measured target and draft layout gives 34.62 GiB. Counting the 13.060 GiB target weights and 0.266 GiB draft weights only once brings that estimate to **21.30 GiB**. This allows separate scratch, K/V, recurrent state and speculative state for both sequences. The current runner builds its own model arenas per instance and processes one sequence. The two-sequence figure is a layout estimate. Concurrent inference and its throughput have not been tested.

## Same-card comparison with llama.cpp Vulkan

Both engines used the GSQ-RCO-IQ3_XXS target and Q8 K/V on one RX 7900 XTX. Each run started a fresh process with an empty prompt cache. The RFC used a 262,144-token context, temperature 1, top-k 20, top-p 0.95 and seed 42. The English and Python rows below are greedy trial zero at a 65,536-token allocation, with 256 generated tokens. Citron used its default prefill widths of 768 for ordinary generation and 512 for verification. The first table uses llama.cpp’s defaults of 2,048 logical and 512 physical batch slots. The local llama.cpp revision was `7258196bf`. Its completion executable ran ordinary generation. Its server handled DFlash2 through a private Unix socket. Both engines used the same prepared draft for each speculative comparison, BF16 for the RFC and Q8_0 for English and Python.

| Mode and input | Input tokens | Citron input tok/s | llama.cpp input tok/s | Citron emitted tok/s | llama.cpp decode tok/s |
|---|---:|---:|---:|---:|---:|
| Ordinary RFC prose | 53,140 | 2,913 | 1,909 | 139.39 | 82.04 |
| Ordinary RFC code | 53,145 | 2,871 | 1,881 | 143.16 | 81.79 |
| Ordinary English | 65,024 | 3,035 | 1,913 | 136.84 | 81.25 |
| Ordinary Python | 65,024 | 3,037 | 1,905 | 138.36 | 81.43 |
| DFlash2 RFC code | 53,145 | 2,737 | 1,784 | 207.81 | 64.58 |
| DFlash2 English | 65,024 | 2,897 | 1,801 | 128.15 | 51.38 |
| DFlash2 Python | 65,024 | 2,896 | 1,801 | 214.53 | 72.21 |

Citron divides input count by time from model readiness to first emission. Its ordinary first-token times were 18.240, 18.509, 21.425 and 21.408 seconds in table order. llama.cpp reports prompt evaluation separately. Generation rates cover the subsequent output. The RFC prose run emitted 1,209 tokens in Citron. llama.cpp reported 904 single-token evaluations. On RFC code, Citron emitted 302 ordinary and 368 speculative tokens. llama.cpp reported 289 single-token evaluations in ordinary mode and 258 predicted tokens in speculative mode. All four C functions passed the nine window-accounting cases. The two engines produced different greedy continuations on the frozen prompts.

On frozen English, llama.cpp's ordinary prompt rates increased with physical batch width. It reached 1,913, 2,065, 2,202, 2,313, 2,428 and 2,483 input tok/s at 512, 768, 1,024, 2,048, 4,096 and 8,192 slots respectively. Above the default, the logical and physical sizes were set equal. Decode ranged from 81.02 to 81.36 tok/s. Citron's 3,035 input tok/s at width 768 is 22% faster than the fastest llama.cpp configuration measured here.

Using the 8,192-token llama.cpp batch across all four ordinary workloads gives the following comparison. Citron used its 768-token default. On RFC code the new llama.cpp answer compiled against the supplied H2O header and passed the same nine cases.

| Ordinary workload | Citron input tok/s | llama.cpp input tok/s | Citron decode tok/s | llama.cpp decode tok/s |
|---|---:|---:|---:|---:|
| RFC prose | 2,913 | 2,478 | 139.39 | 81.51 |
| RFC code | 2,871 | 2,472 | 143.16 | 81.45 |
| Frozen English | 3,035 | 2,483 | 136.84 | 81.02 |
| Frozen Python | 3,037 | 2,488 | 138.36 | 81.31 |

Applying the same 8,192-token batch to llama.cpp's BF16 DFlash2 server at a 262k allocation triggered pinned-memory allocation warnings. The RFC code run completed at 1,665 input and 20.23 decode tok/s, compared with 1,784 and 64.58 at its defaults. This sampled answer compiled but added a 24-bit payload cap and failed the ninth window-accounting case with a `SIZE_MAX` request. The default-width DFlash2 answer passed all nine.

The six frozen greedy DFlash2 runs used the same Q8_0 draft and emitted 256 tokens apiece. Citron reproduced its scalar output byte for byte in all six runs. The published Strata figures use its UD-Q4_K_M target. At Citron's English trial-zero yield of 2.056 emitted tokens per round, matching 227.5 tok/s would allow 9.04 ms for drafting, verification and commit together. Verification averaged 10.68 ms and drafting averaged 4.35 ms in that run.

| Language | Citron trials 0 / 1 / 2, emitted tok/s | Citron median | llama.cpp trials 0 / 1 / 2, emitted tok/s | llama.cpp median | Published Strata median |
|---|---|---:|---|---:|---:|
| English | 128.15 / 139.55 / 149.15 | 139.55 | 51.38 / 58.00 / 60.25 | 58.00 | 227.5 |
| Python | 214.53 / 199.33 / 211.01 | 211.01 | 72.21 / 78.80 / 74.75 | 74.75 | 269.8 |

The embedding lookup decodes GGUF rows directly into the mapped upload ranges. The Q8 sparse K/V cache packs each head's eight FP16 scales into four words. At 262,144 positions this saves 160 MiB and brings ordinary target arenas down from 16.643 to 16.486 GiB. At 65,536 it saves 40 MiB. All four ordinary answers matched the pre-change outputs byte for byte. At RFC depth the compact cache passed all 29 rollback cases. A scalar step took 6.923 ms for 2.292 GB of active weights, giving 331.1 GB/s of useful weight reads, 48.8% of this card’s measured 678.5 GB/s sequential read rate. This estimate excludes K/V and intermediate traffic. Increasing the prompt batch from 768 to 960 then changed first-token time from 18.509 to 18.447 seconds on RFC code, 21.425 to 21.398 on English and 21.408 to 21.465 on Python, while using more scratch memory. The default remains 768.

Before packing K/V scales, the ordinary RFC code run took 18.528 seconds to first token and emitted 141.92 tok/s. The DFlash2 decode medians were 140.90 on English and 211.82 on Python. The compact cache primarily saves memory. DFlash2 verifies each actual window length from one through eight. Previously it filled out the next power of two with copies of the anchor. At RFC depth, verifying five positions took 11.184 ms compared with 13.875 ms for eight. All 29 rollback cases matched the scalar candidate rows and the next full vocabulary logit vector. Sharing the immutable parameters across window widths reduced the 262k target verifier allocation by 379,072 bytes, from 18,433,547,840 to 18,433,168,768 bytes with the same five taps and 20 candidates. Target weights still occupy 14,022,996,480 bytes.

```sh
bin/citron-bench llama --prompt rfc-code --label llama-rfc
bin/citron-bench llama --prompt english --batch 8192 --label llama-english-b8192
bin/citron-bench llama-dflash --prompt rfc-code --draft build/verifier/dflash2-shared-head.gguf --label llama-dflash-rfc
bin/citron-bench llama-dflash --prompt english --trial 0 --label llama-dflash-english
bin/citron-bench dflash --prompt english --trial 0 --label citron-dflash-english
```

## Lane and stride measurements on the RX 7900 XTX

`bin/citron-bench memory` reads a 512 MiB device-local buffer filled with seeded random words. Each layout consumes every input word once and returns one checksum per 64 KiB of input. Timing covers submission through checksum readback. The driver shuffles the order on each round and reports the median and quartiles from 36 rounds after five warm-ups. It checks sums against the CPU and reads back the subgroup size from every workgroup. GB/s counts useful input bytes.

| Access pattern | Default wave64, GB/s | Requested wave32, GB/s |
|---|---:|---:|
| Contiguous scalar reads | 767 | 748 |
| Eight 64 MiB regions, consecutive lanes rotate between regions | 639 | 673 |
| Eight regions, 16 adjacent lanes read each region | 683 | 747 |
| Eight regions, 32 adjacent lanes read each region | 717 | 744 |
| Four active lanes per wave, adjacent words | 212 | 212 |
| Sixteen active lanes per wave, adjacent words | 545 | 561 |

The region tests keep all lanes active. The active-lane tests mask part of each wave and give those lanes more iterations to cover the same bytes. Adjacent requests can share a memory transaction. How soon another lane or instruction consumes the remaining words also affects effective bandwidth. [AMD memory coalescing guidance](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html#memory-coalescing-theory)

On wave32, a 64-byte lane stride delivered 704 GB/s when the next instructions consumed the intermediate words. Deferring those words until the next pass across 512 MiB reduced throughput to 56 GB/s. At 256-byte stride the corresponding rates were 662 and 25 GB/s. Both layouts used the same number of dispatches at each stride. Each read exactly 512 MiB of useful data. These figures include cache reuse and instruction costs. Physical DRAM transactions were not counted.

On the 65,024-token English prompt, forcing wave32 on the wide quantized projections increased time to first output from 21.399 to 24.350 seconds. GPU timestamps on the first 64,512 tokens put routed projections at 4.547 versus 5.902 seconds. A separate block-7 replay compared 33,554,432 IQ3_S gate/up outputs across layouts. At the production workgroup size of 128 threads, the original subgroup size took 8.62 ms and wave32 took 11.00 ms. Both reproduced the reference digest. All wide prompt projections retain their original subgroup selection.

Scalar decode has fewer token rows. The new down projection keeps each wave32 on two neighboring output channels and visits all eight selected experts in routing order. Each workgroup computes eight channels. Across 32 actual decode steps the down stage fell from 0.349 to 0.321 ms and gate/up from 0.639 to 0.602 ms. Running one 32-lane team on the old two-channel workgroup raised down time to 0.437 ms. The new path also fuses residual-stream RMS and Q8 preparation for short windows. At RFC depth the median scalar step took 6.789 ms, or 337.7 GB/s for one useful read of the 2.292 GB of active weights. All 29 rollback checks passed. In alternating cold RFC prose runs, `ed17b19` emitted 139.90 and 141.27 tok/s and the new build emitted 142.41 and 143.03 tok/s. All four produced the same 1,209-token answer and used 16.486 GiB of target arenas.

```sh
bin/citron-bench memory
bin/citron-bench memory --wave32 --defer-neighbors
bin/citron-bench routes --prompt english --label expert-read-sweep
bin/citron-bench ordinary --prompt rfc-code --profile decode --label decode-stages
```

### How many experts should run together during decode?

The experimental expert schedules in this section (`--expert-group`, `--gate-rows`, `--gate-order`, `--gate-streams`, `--fused-expert-rows`, `--fused-order`, `--serial-grid`, `--all-ups-first`, `--stagger-experts`, `--pack-hidden`, `--overlap-experts` and `--dispatch-control`) were removed after 8531299. Their commands reproduce at that commit.

The following ordinary decode runs used the same 53,140-token RFC prose prompt, compact weights, 262,144-token context and RX 7900 XTX. Each produced the same 1,209-token answer through EOS and used 16.486 GiB of device arenas. Rates exclude the first token. Each row is one uninstrumented run.

| Routed experts per group | Gate rows per workgroup | Execution | Emitted tok/s |
|---:|---:|---|---:|
| 1 | 4 | Finish one expert before starting the next | 116.29 |
| 1 | 4 | Overlap the next gate with earlier quantization and down | 130.37 |
| 4 | 4 | Overlap groups | 138.13 |
| 8 | 4 | All experts in one group | 137.17 |
| 8 | 32 | Default, fused gate/up and activation quantization | 143.59 |

The four-row gate exposes 128 workgroups per expert. All four-row cases select the top eight once per layer. The shared expert runs with the last group. Ruby records the entire graph before generation, so every layout has the same one queue submission per token. Overlapping removes barriers between independent stages. Smaller groups issue more GPU dispatches and store partial down sums between groups. In the default, different gate workgroups can process different experts concurrently. Each down wave reads two neighboring output channels and walks all eight expert IDs in order, keeping its running sum in registers.

With the four-row gate held fixed, GPU timestamps across the first 32 generated steps of the 264-token project brief gave 1.430 ms for gate/up and 1.362 ms for down with strict groups of one, versus 0.552 and 0.450 ms with eight. Counting the selected compact gate/up weights and the shared branch once gives 331.22 MB per token, and down accounts for 180.88 MB. Useful throughput was therefore 232 vs 600 GB/s for gate/up and 133 vs 402 GB/s for down. The timestamps include dispatch synchronization and instrumentation. They do not measure physical DRAM traffic or hardware prefetch activity.

The one-expert pipeline also passed all 29 accepted-prefix and rollback checks against independent sequential logits at 53,145 tokens. A separate down-projection experiment kept the default single dispatch and unpacked two or four compact expert blocks into registers before consuming them in routing order. The same 32 decode steps averaged 0.325 ms with one block, 0.332 ms with two and 0.328 ms with four. All three produced the same 96 output tokens.

#### Reading one expert after another in one dispatch

`bin/citron-bench routes --fetch --prompt english` samples 16 real top-eight router rows from the first 8,192 tokens of the frozen English prompt. Each timed dispatch reads the eight IDs on device and all 10,813,440 bytes of their block-7 IQ3_S gate, up and down tensors in the same compact layout as inference. A separate dispatch streams through a disjoint 256 MiB buffer before each timed fetch. The driver shuffles the configurations and rows together, collects nine timed rounds after two warm-ups, and checks the output against a CPU checksum over every 32-bit word of the selected tensors. The table gives median useful GB/s with eager reads of all eight IDs.

| 64-thread workgroups | One expert at a time | Eight streams |
|---:|---:|---:|
| 192 | 505.3 | 624.3 |
| 384 | 602.1 | 779.1 |
| 440 | 809.4 | 799.8 |
| 768 | 802.2 | 809.4 |

Every lane reads adjacent 16-byte values with its neighbors. In the one-stream case each workgroup walks the eight experts in router order without any inter-expert barrier. With eight streams each workgroup owns a slice of one expert. Independent workgroups may progress at different rates in both cases. At 440 groups, one pass across all lanes exactly covers one 450,560-byte projection per expert. Loading each ID only when needed reduced the one-stream result there to 779.1 GB/s. A second layout assigned 4 KiB contiguous tiles to workgroups and ordered the workgroup IDs by expert or round-robin across eight experts. These reached 687.9 and 693.2 GB/s respectively. The fetch kernels omit router score computation, activation loads, dequantization, matrix products and residual writes.

The full-group inference down projection now resolves all eight compact weight addresses before starting its unrolled loop. It consumes one expert at a time and accumulates in routing order. On the project brief, alternating builds in control, eager, eager, control order took 0.321, 0.311, 0.312 and 0.323 ms per token in the down stage. All four runs matched the 96-token control. On the full RFC, ordinary decode with eager addresses emitted the same 1,209 tokens at 142.82 tok/s. The previous 142.41 and 143.03 tok/s runs bracket that result. At RFC code depth all 29 accepted-prefix cases matched the independent scalar candidate rows and full next-token logits.

```sh
bin/citron-bench ordinary --prompt rfc-prose --label all-eight
bin/citron-bench ordinary --prompt rfc-prose --expert-group 1 --gate-rows 4 --label serial --expect build/iterate/all-eight.txt
bin/citron-bench ordinary --prompt rfc-prose --expert-group 1 --gate-rows 4 --overlap-experts --label pipelined --expect build/iterate/all-eight.txt
```

#### Gate/up with real dot products

`--gate-streams 1|2|4|8` isolates expert order in scalar gate/up. A single dispatch uses 512 wave32 workgroups. Each wave computes eight routed output rows and one shared row, including both compact dot products and SwiGLU. With one stream, a wave computes the same row for all eight experts in routing order. With eight streams, it computes eight rows for one expert. The four configurations use identical grids, per-lane contiguous weight access within each compact plane, router setup, output scratch, activation quantization and down projection. Independent workgroups need no inter-expert barrier.

GPU timestamps from the first 32 generated steps of the 264-token project brief gave the following gate/up times, summed over 40 layers. Useful bandwidth counts one read of the 331.22 MB of active gate and up weights per token. It includes the shared expert. It does not count physical memory transactions.

| Gate/up layout | ms per generated token | Useful weight GB/s |
|---|---:|---:|
| 512 waves, one stream, two runs | 0.747, 0.747 | 443 |
| 512 waves, two streams | 0.755 | 439 |
| 512 waves, four streams | 0.757 | 438 |
| 512 waves, eight streams, two runs | 0.769, 0.765 | 431–433 |
| Fused gate/up and Q8 activation preparation, 256 threads per workgroup | 0.606 | 547 |
| Fused gate/up and Q8 activation preparation, 512 threads per workgroup, two runs | 0.552, 0.553 | 599–600 |

The fused layout assigns 32 hidden rows to one workgroup so it can quantize all 32 activations locally. Each expert supplies 16 such workgroups. Combining the eight independent routed experts and the shared expert supplies 144 workgroups, with contiguous lane reads within each expert. The 512-wave experiment writes intermediate activations to existing scratch and prepares Q8 in a separate dispatch. Its listed gate/up time excludes that dispatch and top-eight selection.

The fused kernel took 0.775, 0.606, 0.552 and 0.600 ms with 128, 256, 512 and 1,024 threads per workgroup respectively. At 512 threads, sixteen waves can work on the compact weights of a single 32-row block and share the local activation quantization. The previous 256-thread layout used eight waves for those same rows.

On the 53,140-token RFC prose prompt, one and eight streams in the 512-wave kernel delivered 134.49 and 136.55 emitted tok/s. The previous and new fused layouts delivered 141.75 and 142.14 tok/s. All four runs produced the same 1,209-token answer and used 16.486 GiB of device arenas, including 13.060 GiB of weights. The 0.39 tok/s difference between the fused layouts is within ordinary whole-run variation.

`bin/citron-bench ordinary --prompt examples/summary-prompt.txt --limit 96 --profile gate-replay` records each scalar gate/up dispatch twice in succession. The second dispatch reads the same compact weights, inputs and tables and overwrites the same output. The new fused kernel took 0.551 and 0.555 ms on its first pass in two runs, and 0.376 and 0.384 ms on immediate replay. With `--gate-streams 1` the first pass and replay took 0.750 and 0.535 ms, and with eight streams they took 0.768 and 0.536 ms. All runs matched the 96-token control. These timings show sensitivity to data reuse. They include the arithmetic, synchronization and cache effects, and provide no individual DRAM stall counters. At RFC depth the new fused kernel also passed all 29 rollback and next-token logit checks.

#### Fusing gate/up and down for one expert at a time

`--fused-expert-rows N` gives each 512-thread workgroup a tile of N of the expert's 512 hidden values. It evaluates both projections, applies SwiGLU, quantizes in groups of 32, and uses those Q8 values directly from workgroup shared memory for down. It writes one partial sum per output row and hidden tile. A final dispatch sums the tiles and weights the expert outputs in router order. The partials use idle prompt scratch. The original residual dispatch is retained if its output overlaps the partials. The default inference layout remains the separate gate/up and down kernels.

In `--fused-order serial` the GPU selects the top eight once per layer. Each workgroup walks those slots in order followed by the shared expert in a single dispatch. Workgroups can advance independently. `strict` enforces device-wide ordering with nine recorded dispatches. `concurrent` makes separate workgroups available for all nine experts and derives each group's expert ID in the projection dispatch. The table uses the 264-token project brief, the first 32 decode steps, and the ordered single dispatch. Times sum the fused projections over the 40 layers and exclude router selection, the final merge and other model stages. GB/s counts the 512.10 MB of useful compact gate, up and down weights per token.

| Hidden values per workgroup | Workgroups in the ordered dispatch | Fused projection ms/token | Useful weight GB/s |
|---:|---:|---:|---:|
| 32 | 16 | 2.764 | 185 |
| 64 | 8 | 4.325 | 118 |
| 128 | 4 | 8.215 | 62 |
| 256 | 2 | 16.103 | 32 |
| 512 | 1 | 31.819 | 16 |

At 64 hidden values per group, making all nine experts available gave 72 groups and 0.982 ms for the fused kernel, plus 0.232 ms for the merge. Enforcing device-wide serial execution gave 6.954 ms in the nine timestamped projection dispatches combined. The production control took 0.553 ms for gate/up and 0.313 ms for down including the residual update. An initial fused prototype used a separate top-eight dispatch and wrote all 16 down contributions per row, reaching 0.993 ms for the 64-value tile before the merge. Holding the first down block in registers ahead of gate/up also matched the output, with no improvement over loading it on consumption in that test.

Increasing the tile from 64 to 128 halves the number of independently scheduled groups per expert. All waves in a workgroup that share local data run on one workgroup processor. The RX 7900 XTX has 48 such processors. Eight groups can occupy at most eight of them, irrespective of the number of active weights across a whole token. [AMD GPUOpen on RDNA workgroup placement](https://gpuopen.com/learn/occupancy-explained/)

The 512-thread fetch control distributes the same contiguous compact bytes across a variable number of groups. It samples 16 block-7 router rows, with a separate 256 MiB eviction before each measurement. The eight-slot loop reads 10,813,440 bytes with no barrier between experts. Each group visits the IDs in order and may advance independently. A second control reads all three tensors of a single selected expert (1,351,680 bytes) per timed dispatch. Every result is checked against the CPU. At eight groups, the eight-slot loop sustained about 239 GB/s. It reached 395 GB/s at 16, 686 GB/s at 32 and about 800 GB/s at 55. A design that locally owns a complete 32-value Q8 block can expose at most 16 groups from one expert along the hidden dimension alone. Spreading one expert further requires partitioning another dimension or exchanging partial results across groups.

In the isolated single-expert control, eight groups and above took about 10.12 µs, equivalent to 134 GB/s including dispatch timing. A checksum-only dispatch reading zero weight bytes took the same 10.12 µs. This places the isolated measurement at the floor of this harness. The eight-slot result measures sustained useful reads and allows different workgroups to cross an expert boundary at different times.

On the 53,140-token RFC prose prompt, ordinary decode produced the same 1,209-token answer at 143.78 tok/s with the production kernels, 136.00 with the concurrent 64-value fused kernel, 92.27 with the ordered single dispatch and 73.07 with strict device-wide ordering. These runs used no per-stage timestamps. The 64-value ordered path also passed all 29 reference prefix and next-token logit checks on the 53,145-token RFC code prompt.

```sh
bin/citron-bench routes --fetch --fetch-threads 512 --prompt english --label serial-fetch
bin/citron-bench ordinary --fused-expert-rows 64 --fused-order serial --prompt rfc-prose --label serial-rfc
bin/citron-bench verify --fused-expert-rows 64 --fused-order serial --prompt rfc-code --label serial-logits
```

#### Spreading one serial expert across the GPU

`--serial-grid N` selects the top eight once per layer, then finishes each routed expert and finally the shared expert. For each slot, N workgroups compute gate/up and write 512 FP32 activations. Another N workgroups each own a subset of the 2,048 down-output rows. Each down group reads the 2 KiB vector and quantizes it in shared memory. The variant with `--pack-hidden` inserts a dispatch to quantize the vector once. Each down group then reads the 640-byte Q8 vector. Both variants use existing FFN scratch, accumulate output rows in router order and record all nine experts ahead of time. In the default serial-grid order, each down dispatch completes before the next gate/up starts.

Mean GPU times over the first 32 decode steps of the 264-token project brief, summed over all 40 layers, are below. The useful bandwidth column counts 512.10 MB of compact weights per token divided by gate/up plus down time. The 96-token outputs matched byte for byte.

| Workgroups per projection | Gate/up ms | Down including local quantization ms | Useful weight GB/s |
|---:|---:|---:|---:|
| 32 | 3.043 | 2.199 | 98 |
| 64 | 2.140 | 1.915 | 126 |
| 128 | 1.735 | 1.725 | 148 |

With 64 groups and separate Q8 packing, gate/up and down took 2.160 and 1.701 ms. Total time attributed to activation preparation rose from 0.260 to 0.820 ms per token. These timestamped results include the cost of issuing many small dispatches. The two-stage serial grid issues 720 projection dispatches per token, versus 80 in the production path.

Router rows are contiguous FP32. A selected expert occupies one contiguous slice of each gate, up and down tensor. Gate/up reads two independent ranges, then down reads the third. The scheduled workgroups can visit tiles in any order. IQ formats also read quantization metadata and use codebook lookups. In block 7, the three routed matrices each hold 1,048,576 IQ3_S weights in 450,560 bytes. Across the 40 target layers and nine active branches, the compact weight volumes per token are 165.61 MB for gate, 165.61 MB for up and 180.88 MB for down.

On the 53,140-token RFC prose prompt, 128 groups with local activation quantization reached 111.32 emitted tok/s. The same grid with a separate Q8 packing dispatch reached 109.67 tok/s. The production control reached 144.46 tok/s in the same session. All three ordinary decode runs emitted the same 1,209 tokens through EOS, used 16.486 GiB of target arenas including 13.060 GiB of compact weights, and ran without per-stage timestamps. The serial 128-group path passed all 29 accepted-prefix and full next-token logit comparisons at a depth of 53,145 tokens.

With the same gate/up and down shaders, `--all-ups-first` runs nine gate/up dispatches serially, followed by nine serial down dispatches. `--stagger-experts` orders the first four dispatches as gate/up 1, gate/up 2, down 1, gate/up 3. Both retain all 18 projection barriers per layer. `--overlap-experts` uses the staggered order and reduces the projection barriers to ten, allowing each gate/up to execute concurrently with its predecessor's down. Each expert has its own 2 KiB of hidden activations at the same scratch address across schedules.

| Matched 128-group order on RFC prose | Projection barriers per layer | Emitted tok/s |
|---|---:|---:|
| Gate/up then down for each expert | 18 | 110.41 |
| All gate/ups serially, then all downs serially | 18 | 112.18, 110.18 |
| Gate/up one expert ahead, every barrier retained | 18 | 110.96 |
| Gate/up one expert ahead, allow independent dispatches to overlap | 10 | 125.86 |

Removing eight barriers from the staggered order improved emitted throughput by 13.4%. Earlier overlap trials using two alternating activation buffers reached 125.24 and 127.65 tok/s. With a separate Q8 packing stage, overlap reached 124.68 tok/s. These runs used ordinary decode, and each answer matched the production control byte for byte.

```sh
bin/citron-bench ordinary --prompt rfc-prose --label spread-control
bin/citron-bench ordinary --serial-grid 128 --prompt rfc-prose --label spread-local --expect build/iterate/spread-control.txt
bin/citron-bench ordinary --serial-grid 128 --pack-hidden --prompt rfc-prose --label spread-packed --expect build/iterate/spread-control.txt
bin/citron-bench ordinary --serial-grid 128 --all-ups-first --prompt rfc-prose --label spread-passes --expect build/iterate/spread-control.txt
bin/citron-bench ordinary --serial-grid 128 --stagger-experts --prompt rfc-prose --label spread-stagger --expect build/iterate/spread-control.txt
bin/citron-bench ordinary --serial-grid 128 --overlap-experts --prompt rfc-prose --label spread-overlap --expect build/iterate/spread-control.txt
bin/citron-bench verify --serial-grid 128 --prompt rfc-code --label spread-logits
```

#### Bandwidth on disjoint halves of the 7900 XTX

The optional HIP diagnostic creates streams with complementary hardware masks. A device-side worker ID check saw all 48 workgroup processors on the full stream, 24 on each half, and zero overlap. Two kernels on the half streams each published a flag and observed the other's flag before exiting. The bandwidth test then ran the same sequential 512 MiB read on each stream individually in randomized order. It used 4,096 workgroups of 256 threads in every case, verified the sum against seeded CPU data, and timed launch through stream completion. Medians over 36 measured rounds were 883.6 GB/s for the full card, 884.0 GB/s for half A and 883.8 GB/s for half B. Two follow-up runs kept 24 workgroups polling a ready flag on the opposite half throughout each timed read. The full-card controls reached 859.2 and 859.8 GB/s. Half A reached 871.5 and 869.4 GB/s with the peer polling, and half B reached 870.6 and 868.7 GB/s. Both halves sustained the full-card rate on this access pattern. Production routing and quantized expert projections also perform arithmetic and reductions. Their throughput under physical partitioning remains unmeasured. [HIP stream masking](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.0/reference/hip_runtime_api/modules/stream_management.html)

```sh
rake hip
bin/citron-bench memory --cu-split
```

#### Where production ordinary decode spends time

The ordinary scalar path now fuses SiLU, Q8 activation packing, the Q8 mixer up projection and the four-stream weighted sum. In the 40-layer sampled graph this removes 240 dispatches, leaving 900 per token. The 80 fused sites took 0.353 ms/token in an RFC GPU profile. The former up projections, SiLU and weighted sums alone took about 0.65 ms/token. All weights retain their packed size.

End-to-end rates varied more than the kernel timings. With the same 65,024-token English prompt and identical 256-token output, the control reached 144.78 tok/s. Fused runs reached 147.20 and 149.03, and the final scalar-only build reached 141.71. On the full RFC, two control runs gave 136.38 and 144.30 tok/s and two fused runs gave 144.00 and 143.18 with identical 1,209-token output. These runs establish the dispatch and mixer-time savings. They leave the size of any sustained generation gain unresolved. Multi-row DFlash2 verification retains its existing mixer after the fusion increased Python verification time.

Before mixer fusion, on the 53,140-token RFC prose prompt, production emitted the reference 1,209 tokens at 143.81 tok/s, or 6.95 ms/token. A separate `--profile weights` run splits the generic projection label by tensor name. The first 32 generated steps averaged 7.23 ms/token in summed GPU timestamps. The table groups those timestamps without double-counting.

| Production stages | Timed ms/token |
|---|---:|
| Four-stream residual normalization, mixing projections, activation, mix and separate residual adds | 1.740 |
| Recurrent QKV/gate, beta/alpha and output projections, convolution and state update | 1.690 |
| Routed and shared expert gate/up and down, including expert selection and the fused residual update | 0.859 |
| Router logits and FFN input preparation | 0.443 |
| Vocabulary projection | 0.460 |
| Remaining stages including sparse attention, other projections, normalization, preparation and output selection | 2.038 |

Expert gate/up processed 331.22 MB of compact weights in 0.548 ms, and down processed 180.88 MB in 0.311 ms. This gives 596 GB/s combined in useful weight bytes. The recurrent QKV/gate projection processed 460.85 MB in 0.660 ms, while the narrow beta/alpha projection processed 7.86 MB in 0.184 ms. The four-stream mixer includes 0.614 ms in RMS normalization and Q8 preparation, 0.728 ms in projections and 0.398 ms in gating, mixing and separate residual adds. Its normalization kernel computes the same 2,048-channel RMS in each of the 16 workgroups assigned to a stream. These timings cover all memory and arithmetic in each dispatch.

During ordinary generation, 76 samples of the RX 7900 XTX's amdgpu sysfs sensors, taken at 100 ms intervals after the first output, had medians of 96% GPU busy and 38% VRAM busy. These are aggregate firmware activity indicators. Per-kernel DRAM bytes and stall cycles were not collected. [Linux kernel documentation for the busy indicators](https://docs.kernel.org/gpu/amdgpu/thermal.html#busy-percent)

As a scheduling control, `--dispatch-control` adds eight pairs of joined dispatches before the production expert projections in every layer. Each launches 128 groups with the corresponding gate or down workgroup size, reads zero weights and writes one scratch word per group. This adds the 640 projection dispatches per token that distinguish the two-stage serial grid from production, while retaining production arithmetic. Two uninstrumented runs reached 132.66 and 132.26 tok/s. Their extra cost was 0.58 and 0.61 ms/token. All runs matched the RFC answer byte for byte. This measures the cost of the added grids and their barriers together.

```sh
bin/citron-bench ordinary --profile weights --prompt rfc-prose --label production-weights
bin/citron-bench ordinary --dispatch-control --prompt rfc-prose --label dispatch-cost --expect build/iterate/production-weights.txt
```

## Same-card comparison with Strata-rdna3

Both engines processed the frozen English trial-zero prompt on this RX 7900 XTX with a 65,536-token allocation and Q8 K/V. Citron used the original GGUF shards, a 768-token prefill batch and ordinary greedy decode. Its time covers 65,024 input tokens through first output. Strata used eight chunks of up to 8,192 tokens and timed the first 65,023 input tokens. Each Citron run generated 256 tokens. The timed Strata runs finished prefill and stopped in verification. A repeat with HIP graph replay completed generation on both quants, but produced incoherent continuations and accepted only 0 of 22 IQ3 or 5 of 92 Q4 proposals. The reference timings in this table establish prompt-path cost only. They do not establish output parity or a local emitted-token target. [Strata-rdna3 revision and published benchmark](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

| Source checkpoint | Citron seconds | Citron input tok/s | Strata seconds | Strata input tok/s |
|---|---:|---:|---:|---:|
| GSQ-RCO-IQ3_XXS | 22.769 | 2,856 | 11.695 / 11.696 | 5,560 / 5,559 |
| UD-Q4_K_M | 25.347 | 2,565 | 9.323 | 6,974 |

The quant changes throughput in opposite directions in the two engines. Strata's Q4 run used its fused int8 prompt expert path. Running the IQ3 source in Strata required adding down-projection instantiations for the checkpoint's expert formats and a BF16 projection fallback. Its split tool rounded 241 small tensors to BF16 in compatibility mode. The experts and the PLE table came from the original checkpoint. The Q4 run used the published Unsloth shards. [Checkpoint revision](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_M)

On IQ3, Citron's first 64,512 input tokens spent 3.25 s scoring selected keys and accumulating values, 1.39 s scoring and selecting pools, and 1.69 s updating recurrent state. Strata reported 1.23, 0.65 and 0.56 s respectively across its 65,023-token prefill. Citron's routed projections took 4.68 s. Strata attributed 3.26 s to routed gate/up and down GEMMs and 0.63 s to dequantization. The engines group preparation and projection work differently. Set `CITRON_PROFILE_PROMPT=full` to sum GPU timestamps across full-width batches. Measure wall time in a separate uninstrumented run.

### Recurrent prefetch and speculative verification

The recurrent kernel reads keys, queries, value pairs and coefficients eight positions ahead while each workgroup holds two state columns. In a 256-position GPU replay with a padded tail it fell from 0.188 to 0.145 ms. All final state words and output rows matched. On the frozen English prompt ordinary generation took 22.101 s (2,942 input tok/s). On frozen Python it took 22.966 s (2,831 input tok/s). The RFC code runs took 19.251 and 19.486 s (2,761 and 2,727 input tok/s). All four ordinary continuations matched their controls.

The verifier now groups up to eight layers per arena and keeps each of the five draft feature taps accessible. At 262,144 positions, its 512-token prompt schedule fits in 17.166 GiB of target arenas. With the former four-layer grouping the 128-token schedule required about 17.35 GiB. Speculative windows of two or four tokens share each decoded backbone weight across the window. A 256-lane radix selector handles the cutoff at short widths. The recurrent kernel writes the exact rollback state as it advances each verified token. At 64k depth the old eight-token cutoff took 2.56 ms, and the new one took 0.42 ms. The recurrent update and prefix saves fell from 1.54 to 0.44 ms. Use `CITRON_PROFILE_VERIFY_WIDTH=8 diagnostics/bench-qwen4-verifier MODEL PROMPT` to profile that width.

On the full RFC, DFlash2 with the BF16 draft took 22.394 s to first token (2,373 input tok/s) and emitted 204.99 tok/s, up from 1,906 and 180.68 respectively. Both runs accepted 273 of 493 proposals in 97 rounds and emitted the same 368 tokens. A separate check exercised all 13 rollback cases at widths 1, 2, 4 and 8 against sequential candidate rows and full next-token logits.

The verifier processes the remaining prompt in complete groups of 32 before stepping the final positions. Full-batch target features stay on device until the drafter requests them. With these changes the same BF16 RFC run took 19.642 s to first token (2,706 input tok/s) and emitted 207.30 tok/s with identical output and acceptance.

| 65,024-token greedy prompt | Q8 draft emitted tok/s, trials 0 / 1 / 2 | Median | Published Strata median |
|---|---|---:|---:|
| English | 122.19 / 91.46 / 95.63 | 95.63 | 227.5 |
| Python | 212.60 / 159.20 / 181.32 | 181.32 | 269.8 |

Each run reproduced the ordinary runner’s 256 output tokens. The English trials emitted 2.06–2.53 tokens per round and the Python trials 3.81–4.11. These are measured end-to-end rates including draft, target verification, rollback and feature transfer. The Q8 draft used 912.70 MiB in the llama.cpp Vulkan model buffer, compared with 1,151.76 MiB for BF16. Reproduce the Q8 draft from the BF16 draft with `llama-quantize --tensor-type 'selector_.*=bf16' DRAFT_BF16.gguf DRAFT_Q8.gguf q8_0`, then run `diagnostics/prepare-dflash2 DRAFT_Q8.gguf TARGET.gguf DRAFT_Q8_HEAD.gguf` to attach the target embedding and output head.

Batching the disjoint state copies in each verifier arena reduced the median partial-prefix restore from 1.381 to 1.055 ms at 53,145 active positions. All 13 full-logit checks passed. The complete RFC run emitted 207.41 tok/s, and greedy English and Python trial zero emitted 126.13 and 215.50 tok/s, with identical answers. Strata also uses cumulative selector confidence. Applying its 0.35 cumulative cutoff to Citron’s Q8 draft with a top-one greedy target gave 128.95 English and 194.11 Python on trial zero. The per-position cutoff gave 125.44 and 214.62 in the same experiment. Citron retains the per-position cutoff.

In a separate replay of the first four model layers on the same 49,152 input IDs, increasing the batch from 768 to 1,536 and 3,072 took 2.125, 1.923 and 1.890 seconds of GPU submission and wait time. The group arenas occupied 1.30, 1.42 and 1.65 GB respectively. This measures one four-layer group, and excludes the embedding gather. The ordinary runner retains width 768.

### Compact projections and shared prompt reads

Partial BF16 weight planes and the corresponding activation transpose cut a 2,048-by-512 projection from 0.244 to 0.064 ms in GPU replay. The model runner pays for both activation transposes. Sparse index scoring now shares each 16-key tile among 32 queries. The router shares each weight tile across eight input positions and eight output rows. The residual stream normalization writes the floating-point and quantized outputs in one dispatch. Packed resident weights still occupy 13.060 GiB. Target arenas use 16.643 GiB at 262,144 tokens and 14.415 GiB at 65,536.

| Prompt and runner | Input tokens | Seconds to first token | Input tok/s | Emitted tok/s after first |
|---|---:|---:|---:|---:|
| RFC code, ordinary | 53,145 | 19.260 / 19.811 | 2,759 / 2,683 | 147.35 / 133.15 |
| RFC prose, ordinary | 53,140 | 19.359 | 2,745 | 142.98 |
| Frozen English, ordinary | 65,024 | 22.769 | 2,856 | 137.76 |
| Frozen Python, ordinary | 65,024 | 22.479 | 2,893 | 144.99 |
| RFC code, DFlash2, 128-token prefill | 53,145 | 27.877 | 1,906 | 180.68 |

All five continuations matched their controls byte for byte, including the 302-token ordinary C response, the 1,209-token prose response and the 368-token speculative C response. The ordinary RFC code run at the preceding wider-prefill baseline took 21.719–21.799 s. On this checkpoint llama.cpp Vulkan previously took 28.340 s for prompt evaluation.

## Wider prefill on the RX 7900 XTX

Ordinary Qwen4 prefill uses 768 input tokens per batch for long prompts. Each layer groups its actual top-eight expert assignments on the GPU. Each nonempty segment contains at most 64 assignments to one expert, and every assignment carries its original slot. Gate/up and down reuse the same ordering. A workgroup unpacks two output channels’ compact weights into registers once per segment and consumes the corresponding Q8 inputs four assignments at a time. The output goes directly to each original slot for the eight-expert reduction. [Expert grouping](shaders/qwen4_ops.glsl) · [Routed projection](shaders/qwen4_segment_prompt.comp)

For dense and shared-expert projections, each lane holds its assigned quantized blocks across 32 or 64 prompt positions. Panel dimensions depend on the input width. In a 256-position GPU replay with actual model weights, the 2,048 × 12,288 Q5_K projection fell from 0.425 to 0.312 ms and the 4,096 × 2,048 IQ4_XS projection from 0.420 to 0.281 ms. The existing wave32 integer matrix kernel still handles the large 2,048-column IQ4_XS projections. [Panel shader](shaders/qwen4_panel_prompt.comp) · [Shape selection](lib/citron/qwen4.rb)

| Runner and prompt | Input tokens | Seconds to first token | Input tokens/s | Emitted tokens/s after first |
|---|---:|---:|---:|---:|
| Ordinary, RFC code (two runs) | 53,145 | 21.719 / 21.799 | 2,447 / 2,438 | 141.25 / 140.08 |
| Ordinary, RFC prose | 53,140 | 21.617 | 2,458 | 141.26 |
| Ordinary, Strata English 0 | 65,024 | 25.939 | 2,507 | 141.06 |
| Ordinary, Strata Python 0 | 65,024 | 25.477 | 2,552 | 137.56 |
| DFlash2, RFC code | 53,145 | 29.030 | 1,831 | 181.25 |

Citron measures from model readiness to first emitted token. The English and Python prompts use the frozen 65,024-token inputs with greedy decoding and a 65,536-token context. The RFC runs use temperature 1, seed 42 and a 262,144-token context. The ordinary runs reproduced the four previous continuations byte for byte, including all 1,209 tokens of the prose response. The generated C function passed nine H2O window-accounting tests. The DFlash2 run reproduced its own 368-token C answer. At the larger context, target arenas fell from 16.695 to 16.650 GiB with 13.060 GiB of packed weights and host transfer buffers grew from 20.01 to 30.01 MiB. At 65,536 tokens the target arenas fell from 14.468 to 14.422 GiB.

The previous ordinary runner reached 2,128–2,133 input tokens/s on the RFC code prompt. The same IQ3_XXS checkpoint in llama.cpp measured 1,875 tokens/s for prompt evaluation. On the frozen English input, Citron now reaches 36.3% of Strata-rdna3’s published 6,916 tokens/s aggregate near 64k. The fork used UD-Q4_K_M. [Strata configuration and results](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

A layer-7 replay evaluated all 65,536 real expert assignments from the first 8,192 RFC tokens. With 768-token batches, the paired 16-assignment projection took 11.02 ms and the 64-assignment segments took 9.08 ms. The 64-assignment segments averaged 28.0 real assignments each at this batch width. They used 67,878 order words including descriptors, down from 82,544 including padding. All 33,554,432 float32 outputs matched bit for bit. These GPU times exclude order construction and transfers. [Reproduce the replay](diagnostics/bench-qwen4-expert-prefill)

In the last full 768-token RFC batch, GPU timestamps totaled 56.5 ms for the routed projections and 102.8 ms for the dense and shared-expert projections. The latter included 25.5 ms on the checkpoint’s BF16 projections. Pool scoring, cutoff selection and sparse attention took another 75.4 ms. Reaching 5,900 input tokens/s allows 130.2 ms for the entire batch. The routed and dense projections together already exceed that budget.

Reusing sparse-attention scratch across layers and allocating larger overlapping intermediates first made room for the wider batch. With the initial paired projection kernels alone, a batch-width sweep over the 53,145-token RFC took 23.905, 23.086 and 25.317 s at 512, 768 and 1,024 tokens respectively. The corresponding target device arenas measured 16.503, 16.650 and 16.832 GiB. Every width reproduced the reference answer. [Arena allocation](lib/citron/qwen4_prompt_graph.rb)

## Compact integer matrix prefill on the RX 7900 XTX

Both RFC prompts use the IQ3_XXS checkpoint, Q8 K/V, a 262,144-token context, temperature 1 and seed 42. Strata's frozen English and Python trial-zero prompts use greedy generation at a 65,536-token allocation. Ordinary times run from model readiness to first emitted token. The llama.cpp Vulkan baseline uses its default 2,048 logical batch and reports prompt evaluation.

| Runner and prompt | Input tokens | Seconds | Input tokens/s | Emitted tokens/s after first |
|---|---:|---:|---:|---:|
| Citron ordinary, RFC code | 53,145 | 24.979 / 24.915 | 2,128 / 2,133 | 138.47 / 139.38 |
| Citron ordinary, RFC prose | 53,140 | 25.017 | 2,124 | 139.55 |
| Citron ordinary, Strata English 0 | 65,024 | 28.591 | 2,274 | 141.82 |
| Citron ordinary, Strata Python 0 | 65,024 | 28.869 | 2,252 | 137.83 |
| Citron DFlash2, RFC code | 53,145 | 29.448 | 1,805 | 181.07 |
| llama.cpp Vulkan, RFC code | 53,145 | 28.340 | 1,875 | 82.18 |

The RFC C and prose answers matched the earlier 302- and 1,209-token answers byte for byte. The generated C function passed all nine window-accounting cases, including a request of `SIZE_MAX`. The English and Python continuations (256 tokens each) and the 368-token DFlash2 C answer also matched their respective controls. At 262,144-token capacity the ordinary target arenas totaled 16.695 GiB, down from 17.471 GiB, with 13.060 GiB of resident weights. The 65,536-token allocation used 14.468 GiB. The English prefill result is 32.9% of Strata-rdna3's published 6,916 input tokens/s aggregate at approximately 64k on UD-Q4_K_M. [Strata benchmark and quantization](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

For large 2,048-column IQ4_XS projections, a 256-invocation workgroup unpacks a tile of compact GGUF weights into shared memory, stages the matching Q8 inputs there, and computes 64 output channels for 64 prompt positions. Eight wave32 subgroups use integer matrix instructions. The kernel applies each 32-column block's float32 scale and reproduces the packed-dot reduction order. The routed gate/up and down projections group eight token assignments by expert and reuse their Q8 inputs for pairs of output channels. These shapes use the 7900 fork's on-chip weight reuse and the 5090 branch's token-indexed grouping. [Integer matrix shader](shaders/qwen4_iq4_matrix_prompt.comp) · [Routed projection](shaders/qwen4_routed_prompt.comp)

Sparse attention unpacks a selected Q8 key once for eight query heads. Each 16-position tile writes its softmax factors, maximum and denominator. The value stage combines four ordered sums per output channel. Limiting the number of live score rows lets the next window reuse the same storage. Independent workgroups normalize and rotate each completed pool of four index keys. Only the first group reads the preceding batch's raw keys and writes the final four-key history. A GPU regression test compares both history and pooled keys with scalar replay for all four possible starting offsets. [Query and key shader](shaders/qwen4_sparse_qk.comp) · [Value accumulation](shaders/qwen4_sparse_value.comp) · [Index key pooling](shaders/qwen4_pool_prompt.comp) · [GPU checks](diagnostics/check-qwen4-selection)

The Gated DeltaNet workgroup advances two adjacent state columns through the prompt together. They share the key, query and coefficients, while each column retains the scalar 64-lane reduction and contraction points. A 48-position GPU comparison checked all 12,288 output and 32,768 final state words. In a late 512-token batch, the recurrent kernel went from 15.75 to 12.45 ms. The sparse Q/K pass went from 25.3 to 10.9 ms, and pooling from 6.13 to 0.044 ms. The largest remaining stages were routed projections at 53.5 ms and backbone/shared projections at 79.6 ms combined. Together these exceed the entire 86.8 ms batch budget for 5,900 input tokens/s. [Recurrent shader](shaders/qwen4_delta_prompt.comp)

An FP16 matrix trial reached 2,052 input tokens/s on the RFC code prompt. Its generated function failed the `SIZE_MAX` case. At 20 fixed next-token positions across five RFC depths, its top prediction matched the packed-dot control at 12 positions. The production integer matrix tile matches the control's float32 projection output bit for bit in the isolated IQ4_XS replay. A separate integer matrix trial for routed IQ3_S gate/up also matched all 33.6 million reference outputs, but took 25.22 ms for 512-token routing batches against 13.10 ms with the paired packed-dot shader. At 8,192 tokens the two 16-assignment kernels took 18.05 ms with matrix instructions and 11.06 ms with packed dots. [Matrix regression](diagnostics/check-tile-matvec) · [Routed replay](diagnostics/bench-qwen4-expert-prefill)

## Compact prefill compared with llama.cpp

On one RX 7900 XTX, both runners processed the same 53,145-token RFC 9113 and H2O C prompt using the same IQ3_XXS shards, Q8 K/V, a 262,144-token allocation, temperature 1 and seed 42. Citron measures from model readiness to the first emitted token. The llama.cpp Vulkan build at `7258196bf` reports prompt evaluation. All rows exclude model loading.

| Engine and prompt batch | Time (s) | Input tokens/s |
|---|---:|---:|
| Citron before changing the projection, 256 | 37.410 | 1,421 |
| Citron with the tiled projection, 256, two runs | 34.170 / 34.513 | 1,555 / 1,540 |
| Citron with eight routed rows per tile, 512 and a 32-token tail, two runs | 31.356 / 31.717 | 1,695 / 1,676 |
| llama.cpp, default logical batch 2,048 | 28.364 | 1,874 |
| llama.cpp, logical and physical batch both 256 | 37.089 | 1,433 |

The new large single-matrix projection assigns two output channels to each group of 32 lanes. Sixteen prompt positions reuse each pair of compact weight blocks, and both channels reuse the activation. In the last instrumented batch the new shader took 24.34 ms and the remaining dense and shared-expert projections took 19.78 ms, for a total of 44.12 ms versus 59.05 ms before. The routed projections took 40.70 ms and sparse attention took 25.14 ms. Target arenas still measured 17.609 GiB including 13.060 GiB of resident weights. Both timed runs emitted the baseline’s 302-token answer byte for byte. [Projection shader](shaders/qwen4_projection_prompt.comp)

A separate four-routed-row prototype wrote the quantized SwiGLU result straight from the gate/up workgroup to the down projection’s input. It reproduced the C output. In instrumented runs the routed projections plus activation preparation totaled 45.01 ms with fusion and 45.28 ms with separate preparation. First-token time was 34.345 versus 34.486 s. That difference falls within the observed spread in ordinary runs, so the production path keeps separate preparation. [Strata’s grouped intermediate](https://github.com/zacharyblasczyk/Strata/blob/80f10c765f5be2245b2740b103349a2310dcad93/engine/src/prefill/prefill.cpp#L7126-L7142)

The full prose prompt produced its previous 1,209-token answer, and the DFlash2 runner produced its previous 368-token C answer. On Strata’s frozen English trial zero, the ordinary runner read 65,024 tokens in 41.987 s (1,549 input tokens/s) and reproduced all 256 output tokens. Strata-rdna3 publishes 6,916 input tokens/s at approximately 64k on one 7900 XTX, about 4.47 times this Citron trial. It used UD-Q4_K_M and reports an aggregate. [Strata results and method](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

## Routing batch size and matrix throughput

Ordinary generation groups up to eight layers in one Vulkan arena so they reuse the same token-local storage. Intermediate layer outputs can be recycled after their last consumer. The diagnostic runner can still retain them. At 512 input tokens per batch the routed projections reuse each compact weight tile across eight assignments. When fewer than 512 tokens remain, the runner processes exact groups of 32 and leaves the final positions for scalar replay. This preserves causal and recurrent state without padding. For a 262,144-token allocation the target arenas fell from 17.609 to 17.471 GiB and host transfer buffers grew from 10.01 to 20.01 MiB. Resident weights remained at 13.060 GiB. [Prompt runner](bin/citron) · [Arena and tail schedule](lib/citron/qwen4_prompt_graph.rb)

| Ordinary prefill on one 7900 XTX | Input tokens | Time to first output (s) | Input tokens/s | Verified continuation |
|---|---:|---:|---:|---|
| RFC and H2O C prompt | 53,145 | 31.356 / 31.717 | 1,695 / 1,676 | 302 tokens, byte-identical |
| RFC and H2O prose prompt | 53,140 | 31.956 | 1,663 | 1,209 tokens, byte-identical |
| Strata frozen English trial zero | 65,024 | 37.032 | 1,756 | 256 tokens, byte-identical |

The English trial used greedy decoding and a 65,536-token allocation. Its device arenas measured 14.774 GiB. The previous 256-token implementation read this prompt at 1,549 tokens/s. The new rate is 25.4% of the fork’s published 6,916 input tokens/s aggregate at approximately 64k with UD-Q4_K_M. The two RFC runs used temperature 1 and seed 42. All three checks compare the complete text with the matching previous Citron output. A separate DFlash2 regression run reproduced its own 368-token C answer. The reproduction commands use the current batch defaults. [RDNA3 configuration and benchmark](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

In a timestamped 512-token batch near position 53k, the two dense and shared-expert projection kernels totaled 91.65 ms. Routed projections took 59.28 ms, sparse attention took 48.83 ms, index scoring took 21.84 ms and attention merge took 14.54 ms. The 5,900 input tokens/s target allows 86.78 ms per 512 tokens. The fork’s 6,916 rate allows 74.03 ms. Dense and shared projections alone exceed both budgets. Sparse attention, index scoring and merge together take another 85.22 ms. These stage timings describe one late batch. The throughput table measures the full prompt.

A separate GPU replay captured block 7’s eight expert IDs and Q8 input for each of the first 8,192 RFC tokens. It evaluated that layer’s actual IQ3_S gate and up weights and SwiGLU on all 65,536 assignments, with the same work split into different routing batches. Times are medians of the last five of eight warm GPU replays, summed across dispatches. They exclude constructing the expert order, transfers and readback. All integer-dot configurations produced the same 33,554,432 float32 values bit for bit. Run `diagnostics/bench-qwen4-expert-prefill "$model" build/qwen4/code.prompt` to capture the routing and replay all six configurations. [GPU replay](diagnostics/bench-qwen4-expert-prefill)

| Routing batch | Assigned rows per tile | Actual / padded assignments | Gate, up and SwiGLU (ms) |
|---:|---:|---:|---:|
| 256 | 4 | 65,536 / 72,456 | 20.43 |
| 512 | 8 | 65,536 / 75,568 | 14.47 |
| 8,192 | 4 | 65,536 / 65,928 | 18.57 |
| 8,192 | 8 | 65,536 / 66,400 | 13.24 |
| 8,192 | 16 | 65,536 / 67,632 | 11.16 |
| 8,192 | 32 | 65,536 / 69,920 | 11.83 |

Two experimental FP16 WMMA kernels expanded IQ3_S tiles only in workgroup memory and accumulated gate/up in FP32. On the same 8,192-token replay, a 32-row tile took 44.74 ms with relative L2 error 0.0301% against the integer-dot outputs. A 128-row tile took 24.72 ms with relative L2 error 0.144%. These timings cover this layer and kernel layout. Production uses the integer-dot path. [Strata’s RDNA3 expert implementation](https://github.com/nicejunjie/Strata-rdna3/blob/05397852a/src/prefill/moe_fused_iq.cu#L1348-L1363)

## Compact target on the RX 7900 XTX

The ordinary Qwen4 runner keeps all 256 experts per layer and the backbone at the checkpoint's storage density. The target weights occupy **14,022,996,480 bytes (13.060 GiB)**, down from 16.434 GiB. For the common quantization formats, a load-time permutation puts the words read by a wave next to each other and keeps scales and codes at their original bit widths. Each 1,024-weight tile has exactly the same byte count as its source blocks. The GPU unpacks a lane's 32 weights into registers and reuses them across prompt positions. BF16 tensors use FP16 at the same byte width. [Compact tile layout](src/compact.c) · [GPU projection](shaders/compact_dot.glsl)

At a 262,144-token allocation and prefill batch 256, target device arenas total **17.609 GiB**, including weights, Q8 K/V, recurrent state, attention indices and scratch. The previous graph used 20.984 GiB. Loading uses one temporary upload arena per group, released before the next group loads. During generation the graph retains 10.01 MiB of host-cached transfer buffers. The embedding tables are file-backed on the host. During ordinary RFC generation the AMD driver's device-wide GTT usage was about 29 MB, down from about 18.9 GB with the full upload buffers retained. GTT and device VRAM are separate measurements.

The wide prefill runs a recurrent column through the batch in registers, with the same multiply-add rounding as sequential GPU decode. A router workgroup reuses each router weight across eight known prompt tokens. Scalar decode uses a 256-lane workgroup to find the sparse-attention cutoff, then scatters the selected positions in the original order. [Recurrent prefill](shaders/qwen4_delta_prompt.comp) · [Router prefill](shaders/qwen4_router_prompt.comp) · [Attention cutoff](shaders/qwen4_cutoff.comp)

| Ordinary workload | Previous input tokens/s | Compact input tokens/s | Previous emitted tokens/s | Compact emitted tokens/s |
|---|---:|---:|---:|---:|
| RFC explanation | 1,170 | 1,416 | 111.94 | 140.47 |
| H2O C function | 1,178 | 1,415 | 112.54 | 137.98 |
| Strata English | 1,163 | 1,420 | 109.58 | 136.89 |
| Strata Python | 1,168 | 1,416 | 108.66 | 140.49 |

The 53k-token RFC and H2O tasks use prefill batch 256 for ordinary runs, 128 for DFlash2, temperature 1, seed 42 and a 262,144-token allocation. Both generated answers matched the previous ordinary runner byte for byte. The unedited C function passed all nine window-accounting tests. On the two frozen Strata trial-zero prompts, both ordinary runners used the same 65,024 input IDs, greedy sampling, a 65,536-token allocation and a 256-token output limit. Each continuation matched its previous run. The prefill target is 5,900 input tokens/s. The six-prompt comparison below measures ordinary and speculative decode on this compact build. [DFlash2 comparison](#compact-dflash2-on-stratas-frozen-prompts)

At 53,145 active positions a median ordinary verifier step took 6.961 ms. The active weights total 2.292 GB per token, including the eight selected experts per layer. Dividing by step time gives 329.3 GB/s, or 48.5% of the card's measured 678.5 GB/s sequential bandwidth. This counts one read per active weight and excludes K/V, activations and physical cache effects. Using the same 2.292 GB numerator, the previous 8.771 ms step delivered 261.4 GB/s.

In a separate instrumented 256-token batch near the end of the RFC, backbone and shared-expert projections took 59.0 ms and routed projections took 41.0 ms. Sparse attention took 25.1 ms, the recurrent update 7.7 ms and router projections 3.3 ms. The prefill target allows 43.4 ms for the entire batch.

All eleven quantized projection formats in the checkpoint passed the GPU comparison with GGML dequantization. Three full-vocabulary output vectors on fixed inputs matched the previous runner bit for bit. All thirteen long-context acceptance and rollback cases reproduced the sequential candidate rows and the full next-token logits. A separate integration run with DFlash2 read the C prompt at 1,397.3 input tokens/s and reproduced its previous 368-token answer at 181.98 emitted tokens/s. The device arena figures above cover ordinary inference. Host-cached feature buffers kept commit and injection at 1.025 ms per round. [Reproduction commands](#reproduction)

## Compact DFlash2 on Strata’s frozen prompts

Citron ran all three English and all three Python prompts from Strata’s 65,024-token context sweep on one RX 7900 XTX. For each prompt, the source text and token IDs matched the two published SHA-256 hashes. Each run started with an empty prompt cache, a 65,536-token allocation, greedy sampling, seed 42, thinking off and a 256-token output limit. Citron measures decode from the first token onward, counting the subsequent emitted tokens. [Frozen prompts](https://github.com/nicejunjie/Strata-rdna3/tree/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/benchmarks/prompts/Qwen4)

| Median emitted tokens/s across three prompts | Citron ordinary | Citron DFlash2 | Change with DFlash2 | Strata DFlash2 (published) |
|---|---:|---:|---:|---:|
| English guide | 104.07 | 76.10 | −26.9% | 227.5 |
| Python module | 132.15 | 152.59 | +15.5% | 269.8 |

| Frozen trial | Ordinary tokens/s | DFlash2 tokens/s | Draft tokens accepted / proposed | Emitted tokens/round | Wall ms/round | Verify ms/round |
|---|---:|---:|---:|---:|---:|---:|
| English 0 | 136.89 | 105.30 | 130 / 400 | 2.04 | 19.37 | 13.49 |
| English 1 | 104.07 | 75.60 | 148 / 405 | 2.34 | 30.95 | 24.23 |
| English 2 | 102.36 | 76.10 | 153 / 405 | 2.50 | 32.85 | 25.96 |
| Python 0 | 140.49 | 181.89 | 195 / 371 | 4.11 | 22.61 | 16.62 |
| Python 1 | 131.94 | 132.22 | 195 / 391 | 3.92 | 29.67 | 23.28 |
| Python 2 | 132.15 | 152.59 | 195 / 368 | 3.98 | 26.11 | 19.96 |

All six pairs emitted 256 tokens and matched byte for byte. Five continuations returned all three hidden codes. On English trial zero both modes declined to list them and started writing the guide.

At each trial’s measured round time and ordinary decode rate, English needed 2.65–3.36 emitted tokens per round to break even and delivered 2.04–2.50. Python delivered 3.92–4.11 and broke even or gained speed on every prompt. Acceptance and round cost both matter. Python trials zero and one accepted 195 proposals each, but mean verification time rose from 16.62 to 23.28 ms per round.

At Citron’s median yields of 2.34 English and 3.98 Python tokens per round, matching Strata’s rates would require whole rounds of about 10.3 and 14.8 ms respectively. Citron’s verification stage alone took a median 24.2 and 20.0 ms per round. This stage includes target verification and checking the proposed tokens. Drafting added 5.6 and 5.0 ms respectively, with about 1.1 ms in both cases to commit accepted positions and inject their features.

Citron uses the compact IQ3_XXS target and a BF16 drafter through llama.cpp’s Vulkan backend. Strata’s published single-card runs use a UD-Q4_K_M target, a Q8_0 drafter and fused HIP kernels. Both use a draft confidence cutoff of 0.35. Strata gives decode rates for these prompts and reports time per window on a separate set of 46 short prompts. [Strata configuration and results](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

## Earlier three-dispatch FFN with expanded tiles

The target runs the router and all nine expert paths inside a recorded GPU command chain. Every routed gate workgroup selects its expert directly from the scores. Ruby receives the results after the final target layer and output projection. The feed-forward path has three dispatches and two internal GPU barriers per layer. The split control used twelve dispatches. Combining accepted-prefix restoration with the next verification also removes one host wait on a partial acceptance.

On the full 53,145-token H2O C prompt, ordinary decode went from 99.57 emitted tokens/s with the split FFN to 112.54 with the three-dispatch path. Both emitted the same 302 tokens to EOS. A four-dispatch intermediate with a separate expert ranking step reached 110.53. DFlash2 emitted the same 368-token C answer as the previous speculative runner at 173.60 tokens/s. The unmodified function compiled and passed all nine window-accounting tests.

| Full-document task | Ordinary input tokens/s | Ordinary emitted tokens/s | DFlash2 input tokens/s | DFlash2 emitted tokens/s |
|---|---:|---:|---:|---:|
| RFC explanation | 1,170.4 | 111.94 | 1,152.1 | 135.91 |
| H2O C function | 1,178.4 | 112.54 | 1,155.8 | 173.60 |

Ordinary prefill used batches of 256 and the verifier used 128. The ordinary prose and code answers matched the split-path controls byte for byte. The two speculative answers also matched their respective pre-change runs. Both decode modes kept temperature 1, top-k 20 and top-p 0.95.

During ordinary C generation, 53 samples of the AMD driver’s GPU-busy and memory-busy percentages, polled every 50 ms from first emission through EOS, had medians of 96% and 39%. During speculative C generation the 42 samples had medians of 89% and 30%. These are device-wide activity counters. The separate streaming benchmark measures bytes per second.

At 53,145 active tokens the new path matched the independent split-path reference on all 13 acceptance and rollback cases, including all 248,320 logits following each case. The median ordinary step was 8.771 ms. Reading 3.084 GB of active packed weights once per step corresponds to 351.6 GB/s, or 51.8% of the measured 678.5 GB/s sequential read bandwidth. The split path measured 312.9 GB/s under the same definition. Effective weight throughput excludes other traffic and does not measure DRAM bytes directly. Eight-position verification plus checkpoint fell from 20.198 to 17.753 ms.

The packed GPU layout expands the 2.292 GB of active GGUF weights to 3.084 GB. The expansion is 545 MB in the non-routed backbone, 155 MB in the output head and 91 MB in the selected routed experts. By format, Q5_K, IQ4_XS and Q6_K account for 250, 229 and 178 MB of that difference. The following single-token bandwidth budget assumes one read per active weight. The compact column uses the GGUF block sizes and includes scale and quantization metadata.

| Ordinary decode goal | Earlier expanded layout, GB/s | Compact GGUF layout, GB/s |
|---|---:|---:|
| 173.6 tokens/s | 535 | 398 |
| 227.5 tokens/s | 702 | 522 |
| 269.8 tokens/s | 832 | 619 |

At the measured sequential read rate the weight-only ceilings are 220 and 296 tokens/s respectively. This historical budget assumed one ideal read of the active weights. The compact-target measurements above include unpacking, routing, recurrence, attention and sampling.

In a separate instrumented scalar step at 53k active tokens, the router and input preparation took 0.418 ms, selecting experts and evaluating their gate/up projections took 0.744 ms, and the down projection and residual took 0.391 ms, summed over all 40 layers. Other matrix projections took 3.453 ms. Together those stages and the other matrix projections took 5.006 ms. The entire target step would have to fit in 4.396 ms for 227.5 tokens/s or 3.706 ms for 269.8.

For a closer comparison with the published decode targets, the replay also uses Strata's frozen English and Python trial-zero prompts, greedy decoding, a 65,536-token allocation and a 256-token generation limit. The locally tokenized 65,024 IDs match each upstream SHA-256, including the reasoning-off chat template. Quantization still differs, and the upstream table uses the median of three trials per cell. [English prompt](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/benchmarks/prompts/Qwen4/english/65024-r0.json) · [Python prompt](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/benchmarks/prompts/Qwen4/code/65024-r0.json)

| Strata trial-zero workload, 65,024 input tokens | Citron ordinary emitted tokens/s | Citron DFlash2 emitted tokens/s | Published Strata emitted tokens/s |
|---|---:|---:|---:|
| English guide | 109.58 | 100.25 | 227.5 |
| Python module | 108.66 | 174.42 | 269.8 |

Each local run emitted 256 tokens. Ordinary decode and DFlash2 produced byte-identical continuations on each prompt. The English response declined to list the synthetic codes and began writing the guide. The Python response correctly listed the three codes and began the module. DFlash2 achieved 2.04 emitted tokens per round on English and 4.11 on Python, which accounts for the different benefit on these two workloads. Ordinary time to first token was 55.895 and 55.690 seconds respectively.

## Target throughput before the three-dispatch FFN

Each timed request starts with an empty model state, reads the full document and generates a sampled answer to EOS. The 262,144-position allocation, Q8_0 target K/V, temperature 1, top-k 20, top-p 0.95 and seed 42 match the earlier runs. Input throughput divides the actual input token count by wall time from model readiness to first token. Decode throughput counts subsequent emitted tokens. Setup and tokenization precede the timer.

| Ordinary target decode | Input tokens | Time to first token | Input tokens/s | Emitted tokens/s | Output tokens |
|---|---:|---:|---:|---:|---:|
| RFC explanation | 53,140 | 46.124 s | 1,152 | 97.16 | 1,209 |
| H2O C function | 53,145 | 46.530 s | 1,142 | 98.37 | 302 |

These runs used 256-token prefill batches and four routed positions per expert tile. Both answers matched the preceding 32-token-batch implementation byte for byte. On the code prompt, increasing the batch to 64 and then 128 with the previous paired-expert kernel reduced first-token time from 69.26 to 62.41 and 60.06 seconds. Parallelizing the final sparse pool selection raised scalar decode from 94.44 to 98.36 tokens/s in the 128-token-batch runs. Gathering the host embeddings in batches produced the same SHA-256 over all input vectors and all per-layer embedding rows across the 53,145 positions.

At 53,145 active positions, the median ordinary target step took 9.854 ms. One ideal read of the active packed weights per step totals 3.084 GB, including the eight routed experts per layer. This gives **312.9 GB/s** of effective weight throughput, **46.1%** of the card's **678.5 GB/s** checksum-verified sequential read benchmark. The numerator excludes K/V, recurrent state and intermediate buffers. Cache hits and repeated reads also affect physical DRAM traffic. The corresponding weight-only single-token ceiling is about 220 tokens/s at that measured bandwidth.

## Speculative verification and DFlash2 before the FFN change

Citron runs the target and verifier with its own Vulkan shaders. In this earlier measurement the BF16 DFlash2 drafter used the local llama.cpp Vulkan backend and read the target embeddings and output weights from a prepared GGUF. The target supplies the normalized, gated attention inputs at blocks 20, 24, 28, 32 and 36. The sampler draws candidates from the draft, applies target-to-draft probability ratios and samples a correction from the positive residual on rejection. The default draft confidence cutoff is 0.35 and the maximum verification width is eight positions including the anchor. [Strata block-input feature extraction](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/src/core/verify.cpp#L1710-L1718) · [Draft checkpoint](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/tree/66d7eb473e4a26ce6331e7cf78a2551b439e341a)

The verifier test at 53,145 active tokens checked 13 full-acceptance, partial-acceptance and rejection cases at widths 1, 2, 4 and 8. It compared the accepted top-20 rows and the following full 248,320-logit vector against scalar execution. All matched byte for byte. Directly restoring a nonempty accepted prefix took a median 0.406 ms. Width-eight verification plus checkpoint took 20.198 ms in isolation. Actual output rates also depend on drafting, acceptance and committing target features.

At a prefill batch of 32, using the corrected features and always verifying eight positions produced 67.86 emitted tokens/s on prose and 87.81 on code. Bounding the draft's K/V allocation to its 2,048-position attention window plus batch space reduced the reported Vulkan draft K/V buffer from 1,280 MiB to 11.25 MiB. With confidence truncation, the same workloads produced 74.37 and 110.55 emitted tokens/s respectively. Both sampled C answers compiled against the original header and passed the nine flow-control tests below.

With the wide prefill layout, batched embedding reads and parallel sparse selection at `f70ab3c`, the sampled answers remained byte-identical to the confidence-truncated batch-32 runs. The long-prompt verifier uses 128-token prefill batches to leave space for the draft and rollback buffers.

| DFlash2 workload | Time to first token | Input tokens/s | Output tokens | Emitted tokens/s | Emitted tokens/round | Accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|
| RFC explanation | 46.063 s | 1,153.6 | 1,600 | 124.95 | 2.913 | 1,053 / 2,590 |
| H2O C function | 46.362 s | 1,146.3 | 368 | 159.06 | 3.784 | 273 / 493 |

The prose round averaged 4.91 ms drafting, 17.05 ms verifying and 1.31 ms committing and injecting accepted features. Code took 5.00, 17.28 and 1.46 ms respectively. Against the requested throughput targets, these runs reached 20% of 5,900 input tokens/s, 55% of 227.5 emitted prose tokens/s and 59% of 269.8 emitted code tokens/s. Strata's code benchmark uses Python. Its published runs use greedy decoding, different prompts, UD-Q4_K_M and a 64k allocation. [Published Strata configuration and rates](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

These historical BF16 commands use the earlier llama.cpp-backed runner, available at `ce72d36`. Set `$model` to the first target shard and `$draft_gguf` to the BF16 draft file from the linked revision. The current Q8 runner accepts the raw drafter directly. [Native DFlash2 commands](#native-dflash2-on-the-rx-7900-xtx)

```sh
export MESA_VK_DEVICE_SELECT='1002:744c!'
rake
diagnostics/prepare-dflash2 "$draft_gguf" "$model" build/dflash2-shared.gguf
bin/citron --seed 42 --draft build/dflash2-shared.gguf --model "$model" --max-output-tokens 2048 < build/qwen4/prose.prompt
bin/citron --seed 42 --draft build/dflash2-shared.gguf --model "$model" --max-output-tokens 1024 < build/qwen4/code.prompt
diagnostics/bench-qwen4-verifier "$model" build/qwen4/code.prompt
rake diagnostics
diagnostics/bench-read-bandwidth
```

## Earlier RX 7900 XTX results at `4d1d9c2`

| Task | Input tokens | Output tokens | Citron ready to first token | llama.cpp prompt evaluation | Citron decode (tokens/s) | llama.cpp decode (tokens/s) |
|---|---:|---:|---:|---:|---:|---:|
| RFC explanation | 53,140 | 1,209 | 69.09 s | 27.99 s | 92.72 | 82.61 |
| Flow-control C function, two runs | 53,145 | 302 | 69.24–69.26 s | 28.33 s | 93.60–94.35 | 82.54 |

Both sampled responses were byte-identical to those from the original Citron build and ended at EOS. Both engines used Q8_0 K/V, a 262,144-token context, temperature 1.0, top-k 20, top-p 0.95 and seed 42. The llama.cpp measurements below were collected on the same prompt files and GPU. The table gives Citron's emitted output length.

## GPU optimization measurements

The code prompt contains 53,145 tokens from RFC 9113 and the H2O header. Each uninstrumented run below used the same bytes, RX 7900 XTX, 262,144-token allocation and sampling parameters. Every run emitted the same 302-token C answer through EOS. Time to first token begins at model readiness.

| Code run | Time to first token | Decode tokens/s |
|---|---:|---:|
| Original implementation, fresh control at `467db7b` | 91.62 s | 75.05 |
| Four query heads sharing sparse K/V, wave reductions | 80.14 s | 77.68 |
| Decode cutoff histogram, short projection rows packed into waves, register-resident router | 71.77 s | 85.68 |
| Fused RMS scaling and activation quantization at `aaee1dc`, two runs | 70.46–70.58 s | 93.31–94.16 |
| Paired expert projections at `4d1d9c2`, two runs | 69.24–69.26 s | 93.60–94.35 |

Grouping prompt jobs by expert alone took 72.31 s to first token. Pairing two jobs for the same expert within a workgroup let both use the same weights and brought that time to 69.25 s. The cutoff histogram is enabled only for decode. Enabling it during prefill also took 89.80 s on the intermediate build whose shared-K/V control took 80.14 s.

GPU dispatch timestamps on the original implementation put 14.78 ms in routed expert projections, 8.78 ms in sparse attention and 5.81 ms in the recurrent update in the final 32-token prompt batch. On a decode step at that depth, matrix projections took 4.89 ms and finding the sparse-attention cutoff took another 1.80 ms. At the same decode position on the optimized build, histogram and cutoff together took 1.21 ms, sparse attention fell from 0.334 to 0.175 ms, and routing the top eight experts fell from 0.618 to 0.135 ms. Matrix projections remained the largest category at 4.85 ms. These are instrumented measurements of individual steps. Use separate runs with `CITRON_PROFILE_PROMPT=1` or `CITRON_PROFILE=1` to collect them.

The fork reports 227.5 tokens/s for English and 269.8 for Python at approximately 64k on one RX 7900 XTX. It uses UD-Q4_K_M, a 64k allocation, temperature zero and an eight-token DFlash2 drafter with confidence-based truncation. Its 6,916 tokens/s prompt result is a separate gap. Citron uses IQ3_XXS, a larger allocation, sampled generation and one target step per emitted token. The fork rates are published results on its prompts. [Strata-rdna3 configuration and benchmark table](https://github.com/nicejunjie/Strata-rdna3/blob/5a2a4d30fcc0d6b32a9b3982a8e0b7393fe77860/README.md#rdna3--rx-7900-xtx-fork)

## Initial RX 7900 XTX results at `467db7b`

Single runs on the same card, with each engine reading the same prompt bytes and generating until EOS. Both used a 262,144-token context, Q8_0 K/V, temperature 1.0, top-k 20, top-p 0.95 and seed 42. The sampling implementations draw independently. Citron prefilled 32 positions at a time. The reference was the Vulkan build of llama.cpp at `7258196bf`.

| Task | Input tokens | Citron ready to first token | llama.cpp prompt evaluation | Citron decode (tokens/s) | llama.cpp decode (tokens/s) | Citron wall | llama.cpp wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| RFC explanation | 53,140 | 89.88 s | 27.99 s | 72.82 | 82.61 | 115.24 s | 43.73 s |
| Flow-control C function | 53,145 | 90.84 s | 28.33 s | 73.14 | 82.54 | 103.00 s | 36.47 s |

Citron achieved 88–89% of reference decode throughput. The larger difference was in reading the prompt. Dividing input tokens by time from readiness to first emission gives 585–591 tokens/s for Citron. llama.cpp reported 1,876–1,898 prompt tokens/s. Wall time includes model setup, generation and teardown, and also depends on how long each sampled answer ran. These are plain autoregressive results.

## Reproduce the RFC and H2O benchmarks

Both engines read RFC 9113 and H2O’s HTTP/2 header, about 205 kB per prompt. The prose question asks about multiplexing, flow control, safe retries and the H2O representation. The code question asks for a function that caps a DATA payload by both windows and debits them. The prompt builder renders the reasoning-off chat template. [Prompt builder](examples/qwen4-reading-prompt)

Use the two Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS GGUF shards, the RFC Editor’s plain text (SHA-256 `a00ef91b64e111a282e77ec66980f5242e77c0bb5e33e0927e3b6757080506de`) and the H2O header from commit `18a1f0f0d08eafc648af9373b088a364ed29e61b`. The prompt SHA-256 values are `b6582aa69ac7a2edff34a3bebf4e8f125182135c931b9697037a67f998a8f0de` for prose and `188b8bbbd68f327de0c371934f35858de8f6a3a340df7cc19ef9c47bbaeeecd0` for code. [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.txt) · [H2O header](https://github.com/h2o/h2o/blob/18a1f0f0d08eafc648af9373b088a364ed29e61b/include/h2o/http2_common.h)

```sh
mkdir -p build/qwen4
curl -fsSL https://www.rfc-editor.org/rfc/rfc9113.txt -o build/qwen4/rfc9113.txt
git -C ../h2o show 18a1f0f0d08eafc648af9373b088a364ed29e61b:include/h2o/http2_common.h > build/qwen4/http2_common.h
export MESA_VK_DEVICE_SELECT='1002:744c!'
model=~/tmp/models/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
llama=${LLAMA_BUILD:-build/llama-vulkan}/bin/llama-completion
for task in prose code; do
    prompt=build/qwen4/$task.prompt
    examples/qwen4-reading-prompt build/qwen4/rfc9113.txt build/qwen4/http2_common.h "$task" > "$prompt"
    limit=512
    if [ "$task" = prose ]; then limit=2048; fi
    bin/citron --seed 42 --temperature 1 --top-k 20 --top-p 0.95 --context-size 262144 --model "$model" --max-output-tokens "$limit" < "$prompt"
    "$llama" -m "$model" -bf "$prompt" --no-escape -no-cnv --no-display-prompt --simple-io --color off \
        -ngl 99 -ctk q8_0 -ctv q8_0 -c 262144 --temp 1 --top-k 20 --top-p 0.95 --min-p 0 \
        --repeat-penalty 1 --seed 42 -n "$limit" --no-warmup --perf
done
```

## GPU placement and accuracy checks

The original expanded-layout run used 20.44 GiB of device arenas at this allocation and a prefill batch of 32. They hold the backbone and output weights, all routed experts, recurrent state, Q8_0 K/V, pooled index keys and working buffers. The 20.27 GiB per-layer embedding table stays in the second GGUF shard on the host. The host performs tokenization, row lookups and the random draw. The GPU evaluates the network, routes tokens to experts, selects attention positions and ranks the output candidates. The arena total is calculated from the graph layout.

For the fixed input IDs 38617, 346 and 5880, Citron and Vulkan llama.cpp agreed on all three top-1 predictions. Top-20 overlap was 20, 19 and 20. Relative L2 across the entire vocabulary was 3.37%, 3.07% and 2.38%. An independent GPU selector check matched a CPU sort at eight sequence lengths through 53,199, including cutoff ties and incomplete pools. The GPU sampler’s candidate IDs and logits matched a CPU sort. The optimized selector preserved the exact pool order on four score distributions, including all ties and saturated histogram bins. The optimized runner reproduced the original three full float32 logit vectors byte for byte.

For the first three recurrent layers and the following attention layer, the batched kernel reproduced sequential replay exactly at positions 64, 130, 2,047, 2,053 and 4,101. The original prefill kernel had 2.25% relative L2 error at position 130. Computing the recurrent coefficients once per head and retaining the scalar multiplication and reduction order removed that error.

## Answer checks

The original short greedy run read the 264-token project brief and emitted a complete 173-token summary. It identified the target model, hardware, sampling parameters and the differences from the published Strata workload. Time from model readiness to first emission was 0.468 s and subsequent decode ran at 89.42 tokens/s.

The prose answer reached EOS after 1,209 tokens. It covered all four requested topics, gave the correct GOAWAY retry boundary and named all four H2O window functions. It repeated the header explanation and described the decoded update payload struct as the argument to `h2o_http2_window_update`. The function actually takes a signed delta.

The code answer reached EOS after 302 tokens. Its function took the minimum of the request and both positive windows and debited exactly that amount from each. It also required a redundant output pointer for the returned value. The unmodified function compiled against the original header and passed nine cases covering either window as the limit, zero and negative credit on either side, a zero request and `SIZE_MAX`. The harness checked the return value, the output pointer and both remaining balances. The llama.cpp answer used three parameters and passed the same nine cases.

## Diagnostics and build overrides

`rake diagnostics` builds the extra Vulkan shaders for GPU checks, memory benchmarks and experimental expert schedules under `diagnostics/`. `rake reference` builds the optional llama.cpp Vulkan comparison tools. Set `LLAMA_BUILD` to reuse an existing comparison build. Only the optional compute-unit benchmark, built with `rake hip`, requires HIP.

```sh
rake diagnostics
diagnostics/check-qwen4-selection
diagnostics/check-tile-matvec "$model"
```

### Environment variables

These Citron variables control profiling, experiments, and diagnostics. `bin/citron-bench --help` lists the corresponding benchmark options.

| Area | Variables |
| --- | --- |
| GPU timing | `CITRON_PROFILE`, `CITRON_PROFILE_PROMPT`, `CITRON_PROFILE_WEIGHTS`, `CITRON_PROFILE_GATE_REPLAY`, `CITRON_PROFILE_DRAFT`, `CITRON_PROFILE_VERIFY_WIDTH` |
| Expert grouping and gate layout | `CITRON_EXPERT_GROUP`, `CITRON_EXPERT_OVERLAP`, `CITRON_GATE_ROWS`, `CITRON_GATE_ORDER`, `CITRON_GATE_STREAMS` |
| Fused and serial expert schedules | `CITRON_FUSED_EXPERT_ROWS`, `CITRON_FUSED_EXPERT_ORDER`, `CITRON_SERIAL_EXPERT_GRID`, `CITRON_SERIAL_PACK_HIDDEN`, `CITRON_STAGGER_EXPERTS`, `CITRON_ALL_UPS_FIRST` |
| Dispatch and feed-forward experiments | `CITRON_DISPATCH_CONTROL`, `CITRON_SPLIT_FFN` |
| Diagnostic tools | `CITRON_FETCH_THREADS`, `CITRON_REFERENCE_VULKAN` |

Build overrides include `JOBS`, `RUBY_HEADER_DIR`, `RUBY_ARCH_HEADER_DIR`, `CC`, `CFLAGS`, `CXX`, `HIPCC`, and `LLAMA_BUILD`. For external comparison tools, the benchmark also sets `HIP_VISIBLE_DEVICES`, `STRATA_OWN_DISPATCH`, `STRATA_PREFILL_WARM`, `STRATA_NO_ARENA_THP`, `STRATA_SPEC_T_CYCLE`, `STRATA_PREFILL_TIMING`, `STRATA_DF2_PROFILE`, or `STRATA_VERIFY_PROFILE` as applicable.

## Historical dense-model benchmarks

This historical report uses the dense Qwen3.8 runner. The commands below can be run from Citron revision `97f09b1`.

The runs use Qwen3.8-27B-UD-IQ3_XXS on one RX 7900 XTX with greedy decoding and Q8_0 K/V. Each engine tokenizes the same file, generates its own response and stops at EOS or the output limit. Run engines sequentially. Citron reports ready-to-first-emitted-token latency and the rate between first and last emitted tokens. llama.cpp reports internal prompt evaluation and decode timings.

Reproduce the historical project prompt from the two documents at the measured revision. For the RFC prompt, download the RFC Editor's complete plain-text edition, including appendices. The expected SHA-256 of rfc9113.txt is `a00ef91b64e111a282e77ec66980f5242e77c0bb5e33e0927e3b6757080506de`. [RFC 9113](https://www.rfc-editor.org/rfc/rfc9113.txt)

```sh
mkdir -p build/summary
# Use the measured revision of both source documents to reproduce this input.
mkdir -p build/summary/project-input
git archive 33bc8a9 examples/project-summary-prompt README.md qwen-vulkan-implementation-plan.md \
  | tar -x -C build/summary/project-input
build/summary/project-input/examples/project-summary-prompt > build/summary/long-prompt.txt
curl -fsSL https://www.rfc-editor.org/rfc/rfc9113.txt -o build/summary/rfc9113.txt
examples/rfc-summary-prompt build/summary/rfc9113.txt > build/summary/rfc-prompt.txt

export MESA_VK_DEVICE_SELECT='1002:744c!'
dense=~/tmp/models/Qwen3.8-27B-UD-IQ3_XXS.gguf
prompt=build/summary/rfc-prompt.txt
limit=384
ctx=49683
bin/citron-dense-completion "$dense" "$prompt" "$limit"
"${LLAMA_BUILD:-build/llama-vulkan}/bin/llama-completion" -m "$dense" -bf "$prompt" \
  -no-cnv --no-escape --no-display-prompt --simple-io --color off -c "$ctx" -ngl 99 \
  -ctk q8_0 -ctv q8_0 --temp 0 --repeat-penalty 1 -n "$limit" --no-warmup --perf
```

For the project prompt at commit `33bc8a9`, use 192 output tokens and a context of 3,659. The prompt contains 3,467 tokens and its SHA-256 is `7b8b572bcc406492cd176660457864b8847d383336fc4c0bb9961bacb9ec49de`. Both engines summarized the target, the dense result and the remaining Qwen4 work. Both also compared dense Qwen3.8 throughput with sparse Qwen4 throughput without explaining the difference in workloads.

### Dense decode profile

On the 264-token prompt, GPU timestamps on the last decode step put 20.11 ms in matrix projections, 1.26 ms in activation preparation and 0.52 ms in the recurrent delta update. The uninstrumented run emitted one token per 24.02 ms on average. Timestamps on one step locate expensive kernels, but do not attribute the entire difference from llama.cpp to those kernels.

The 64-layer trunk and output projection sweep 14.94 GB of Citron matrix tiles per token, counting each gate and up weight once. Those tensors occupy 10.15 GB in their original GGUF representation. IQ4_XS accounts for 3.05 GB of tiles versus 1.44 GB on disk. These are calculated layout sizes, not hardware memory-traffic counters. The original GGUF size also does not account for any repacking performed by llama.cpp.

At the end of the 3,467-token project prompt and its answer, projections still took 20.08 ms. Before the parallel merge change, combining the attention tiles took 2.94 ms, up from 0.32 ms on the short case. Splitting long merges across output channels raised end-to-end decode from 36.26 to 40.10 tokens/s on the project prompt and reproduced the 169-token output byte for byte.

### Same-input comparison

The llama.cpp command above uses binary file input and disables escape processing. This preserves the final newline and the literal CR/LF escape sequences printed in the RFC. Runs used the same GPU sequentially. These are single-run observations.

| Document | Input tokens | Citron ready to first token | llama.cpp prompt evaluation | Citron decode (tokens/s) | llama.cpp decode (tokens/s) | Citron wall | llama.cpp wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brief | 264 | 0.37 s | 0.54 s | 42.18 | 48.46 | 10.77 s | 5.61 s |
| Plan and README | 3,467 | 3.30 s | 4.83 s | 41.72 | 47.72 | 15.69 s | 11.95 s |
| RFC 9113 | 49,299 | 73.48 s | 82.64 s | 35.48 | 38.96 | 89.03 s | 91.76 s |

The Citron runs use commit `8624ce7` and emitted 81, 164 and 213 tokens. The llama.cpp reference timings are from `73add80`. On the RFC, Citron spent 9.23 s on initialization and averaged 671 input tokens/s from model readiness to first emission. The RFC answers matched byte for byte after stripping llama.cpp's CLI end marker. Both answers correctly described multiplexing, flow-controlled DATA, the GOAWAY retry boundary and the deprecated RFC 7540 priority scheme. Both omitted the distinction between stream and connection flow-control windows. The prompt SHA-256 is `f36cf7a4fedd09056e4e1bb2d3c521fdd46762ffcadd7f2d1c39bc7ed68eab55`.

At `494efa3`, the same three inputs took 0.38, 3.61 and 76.42 s to first token, and decode ran at 42.18, 40.59 and 23.60 tokens/s. The RFC run took 97.12 s wall and produced 226 tokens. Before matrix prefill, that prompt took 640.53 s to first emission. Greedy runs can differ in length when floating-point reduction order changes.

### Long-context decode

For context allocations of at least 1,024 tokens, the Qwen3.8-27B decode kernel assigns one wave to three query heads and 64 cached positions. Each wave reuses Q8_0 cache reads across the three heads and accumulates in FP32. The previous kernel assigned one workgroup to a single query head and 16 positions. The larger tiles reduce both the number of intermediate results and the work of merging them. The isolated grouped kernel plus merge differed from the previous attention result by a relative L2 of 4.3 × 10⁻⁷ on a deterministic 49,301-position Q8_0 cache.

GPU timestamps on the last decode step of the RFC runs put attention and its merge at 14.79 + 3.74 ms before and 3.74 + 0.80 ms after. Matrix projections took 19.84 and 19.85 ms. The profiled repeat produced the same 213-token answer as the uninstrumented run and took 89.29 s wall.

### Batched Vulkan prefill

The projection kernels stage quantized weights and activations into FP16 tiles, multiply 64 prompt positions by 32 output rows per wave and accumulate in FP32. Gate and up share an activation tile. With matrix attention enabled, each staging pass covers up to 2,048 output rows. The split-K reduction reuses the attention buffer when it fits. Full attention stages up to 4,096 prior keys and values at a time from the resident Q8_0 cache, uses cooperative matrix operations for both attention products and merges the softmax contributions across windows. The recurrent kernels parallelize the input convolution and keep each delta-state column in registers while advancing through the batch.

To check that a padded last batch preserves the state used by decode, run `bin/citron-check-prompt-cycle "$dense"`. The check compares the output of a subsequent single-token decode through the first four layers against sequential GPU processing. With 64-token batches the relative L2 errors at positions 64, 130 and 4,101 were 0.221%, 0.201% and 0.174%. FP16 operands and changes in accumulation order can change greedy output.

### Isolated decode projections

For four isolated matrices, warm median submit-to-completion timings over 31 measured iterations were 0.115 vs 0.108 ms (Citron vs GGML Vulkan, IQ4_XS QKV), 0.109 vs 0.094 ms (IQ1_S up), 0.110 vs 0.126 ms (IQ3_XXS up) and 0.113 vs 0.125 ms (IQ3_S up). These probes repeatedly access a single matrix. The end-to-end run sweeps the full model each token.
