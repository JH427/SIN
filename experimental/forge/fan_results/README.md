# Qwen4: share sparse attention reads, not normalizations

On the development branch, `make quad` builds the shared-head kernel into the opt-in Qwen4 Quad path. Existing GGUF and standard SHNF v2 images work unchanged. No new format version, additional weight storage or separate user-facing flag is needed.

```sh
make quad
./sin chat "$FOUR_IMAGE" --quad --tile 128 --ctx 16384 --staged-load --prefix-cache
```

## What changed

Each Qwen4 layer with full attention has 16 query heads but only two key/value heads. The sparse index selects positions for a token, not independently per query head. That lets one GPU workgroup load each selected key and value for **four adjacent queries**. Four rows of scores occupy 32,832 bytes of shared memory. Each query still gets its own dot products, maximum, softmax denominator, chronological weighted sum and gate. The QSA selector, pooling, original token order and cache format are unchanged. This reduces redundant instructions; it is not a measurement of physical DRAM reads.

[Dispatch](../../../hybrid/pipeline.hip) selects [the new kernel](../../../hybrid/fan.hpp) only when a QSA group list exists and the batch contains at least 32 positions. The first possible cut is a tile reaching sequence length 2,052. Positions earlier in the same tile retain all their causal keys. Smaller tiles, ordinary decoding and speculative verification keep the one-head path. The new kernel does not affect the other model families. Omitting `--quad` preserves the previous non-Quad algorithms.

![Target windows](../../../assets/fan.svg)

### Same-state control

Linux, ROCm 7.2, Ryzen AI Max+ 395 / Radeon 8060S, stock Qwen4 UD-Q4_K_M with its external Q4_K predictor in the [standard FORGE image](../README.md). Build a history from the [orders fixture](../span_race.py) repeated to reach 16,384 tokens. At each selected boundary restore the same recurrent, convolution and lexical snapshot, retaining the preceding KV and index history. Run all three arms on identical input. The **one-head unroll** arm uses the new loop structure, including its eight-way value loop unroll, but no sharing across query heads. This distinguishes the benefit of grouping from changes to the loop alone.

| Prior tokens | Original Quad | One-head unroll | Four heads | Paired reduction vs original |
|---:|---:|---:|---:|---:|
| 2,048 | 380.00 ms | 381.92 ms | 345.39 ms | 9.28% |
| 4,096 | 390.01 ms | 390.88 ms | 348.74 ms | 10.80% |
| 8,064 | 402.41 ms | 400.87 ms | 357.14 ms | 11.13% |
| 16,256 | 401.28 ms | 399.91 ms | 356.18 ms | 11.16% |

[Raw windows](windows.jsonl). Median elapsed time for a **128-position target pass**, not just the attention kernel and not the cost of the whole preceding context. All six permutations of the three arms, after a scored correctness pass. No cache restoration time, proposal pass, loading or tokenization in this timing. Savings are medians of paired reductions, not ratios of medians.

For correctness, the first window also exercised widths 32, 63 and 127. All seven checks matched full FP32 SHA-256 digests across the three builds for every target row and the last predictor row of each window: **184,005,120 reference logits**. Some checks overlap. The intervening history was built with the candidate, not with three independent full-length runs.

### Complete request

| Median | Original Quad | Four heads | Paired time saved |
|---|---:|---:|---:|
| First ID | 24,022 ms | 22,110 ms | 7.96% |
| Full call | 24,300 ms | 22,388 ms | 7.87% |
| Decode | 111.56 IDs/s | 111.57 IDs/s | — |

[All six calls](whole.jsonl) matched on generated IDs and proposal counters. The gain comes from prompt processing, not generation. The complete call includes the first 2,048 positions, which do not use the new sparse kernel on this schedule.

The 8,121 input IDs are a prefix of the repeated orders history, not the separate 8,121-ID ledger used in earlier studies. Two alternating timed pairs after a warmup pair, sequential jobs, width 4, draft recall 8192, margin 1, early first ID, draft tail, tile 128, no prefix reuse. Timers exclude startup, tokenization and HTTP. One familiar prompt and 32 output IDs do not establish sustained throughput or leadership over other engines.

## Q8 storage experiment: negative result

[Prism](../prism.hpp) is a measurement-only HIP codec, not a persistent SHNF layout. It tests **three reversible permutations** on temporary copies of the non-vocabulary Q8 projections, excluding the shared gate/up pair. No type is registered in the GGUF loader. The numbers below are internal experiment labels, not model format identifiers.

- **8** — standard Q8_0, baseline Quad.
- **208** — four output rows × 256 columns, 64 bytes of grouped scales followed by 1,024 bytes of lane-interleaved payload. Two 16-byte vector loads per lane gather four rows.
- **209** — one row × 256 columns, 16 scale bytes followed by 256 signed bytes.
- **210** — all scale words for a row followed by all signed bytes for that row.

| Model | Layout | Prefill (ms) | Decode (IDs/s) | Full (ms) |
|---|---:|---:|---:|---:|
| [Qwen3.6](layoutA.jsonl) | 8 | 538.95 | 118.21 | 801.28 |
| | 208 | 530.86 | 110.69 | 810.83 |
| | 209 | 535.69 | 118.64 | 797.24 |
| | 210 | 537.57 | 118.53 | 799.45 |
| [Qwen4](layoutG.jsonl) | 8 | 648.07 | 106.35 | 939.56 |
| | 208 | 634.22 | 91.40 | 973.40 |
| | 209 | 635.29 | 106.09 | 927.17 |
| | 210 | 636.61 | 105.66 | 930.02 |

The four-row layout hurt complete time despite reducing prompt time. The two row-local layouts improved median complete time by at most 1.32%. None justified a persistent format change. Across the two models, all three permutations round-tripped the same 508 tensors (3,214,491,648 bytes per permutation) without a mismatched word. Each candidate matched 78,965,760 reference FP32 logits across the two models. This comparison measures each layout **with its corresponding kernel**; it cannot attribute every difference to storage alone.

The harness keeps all three extra copies resident for comparison; a potential file layout would not require all three. It inverts each transform into scratch and compares every 32-bit word to the original device tensor. It then compares full logits over 159 positions and greedy outputs, hits and trials across the four arms. The timing uses a 256-ID prefix of the same orders fixture and 32 requested outputs, one warmup plus four rotated runs per arm. Conversion, verification and load time are excluded. Raw arm tuples are `[prefill_ms, decode_tps, full_ms]`.

## Reproduction

From a configured checkout on gfx1151, use the project's Python environment and run GPU jobs sequentially. Allow extra UMA memory for the layout experiment. `$HYBRID_IMAGE` is the Qwen3.6-35B UD-Q4_K_XL execution-page-v1 image.

```sh
make fan-test-build prism-test-build
export SIN_STAGED_LOAD=1
python -m experimental.forge.fan "$FOUR_IMAGE"
python -m experimental.forge.fan "$FOUR_IMAGE" --whole
python -m experimental.forge.prism "$HYBRID_IMAGE"
python -m experimental.forge.prism "$FOUR_IMAGE"
# Offline summary and chart from the published data
python experimental/forge/fan_results/report.py
```
