# Phase VI · First integrated experiments

[**GPU-resident 35B, NextN, predictive drafting, online attention and branch cache →**](device/README.md)

Ryzen AI Max+ 395 · Radeon 8060S · gfx1151 · ROCm 7.2 · one sequence. **Opt-in only.** These are paired experiments against SIN's existing packed path. No speed comparison with another engine is implied. All input fixtures are public repository text. Commands assume the [root setup](../../README.md#first-light), `DENSE` = Qwen3-8B Q4_1 and `CODER` = Qwen3-Coder-30B-A3B-Instruct Q4_K_M.

## 51 · Reuse expert weights before they leave the wave

```sh
./sin qwen "$CODER" 'Write a stable merge sort in C with a caller-supplied scratch buffer and tests.' --grouped
.venv/bin/python -m experimental.grouped "$CODER"
.venv/bin/python -m experimental.group_calls "$CODER"
```

[The schedule](../../src/grouped.hpp) scans the top-eight routes on device, groups up to four positions for each expert and retains every original `(token,rank)` slot. A wave decodes a strip of gate and up weights once and accumulates several activation rows. The down projection reuses the same schedule, handling Q4_K and Q6_K. Scatter back to the original slots **before** the normal ordered weighted reduction. The plan is 6,148 bytes per enabled handle, reused across layers. No second weight bank or host route download. Tail groups only publish live slots.

`--grouped` selects eligible split-weight layers in fast mode at four or more positions, including sufficiently wide verification. The 64-thread profile falls back per layer to preserve reduction geometry; the reported run used 48/48. This is not compatible with SHNF pairing. Single-token decode is unchanged.

| Positions | Ordinary ms | Grouped ms | Ordinary / grouped |
|---:|---:|---:|---:|
| 2 | 17.73 | 17.81 | 1.00× |
| 4 | 26.06 | 23.77 | 1.10× |
| 8 | 42.05 | 34.24 | 1.23× |
| 16 | 75.71 | 53.63 | 1.41× |
| 32 | 148.54 | 94.75 | 1.57× |

[Full tile sweep](group.jsonl): fresh positions starting at zero through all 48 layers, last-token head and host logit copy included. One warm pair and six alternating measured pairs per size, different source slices per pair. Byte-identical final logit vectors at all ten sizes and matching 24-token continuation after a 65-token prompt. A [second run](recheck.jsonl) after adding the dense dispatch confirmed the 32-position result (145.96 vs 92.35 ms). Two positions lost slightly; the CLI skips them.

### Does this survive actual generation?

[Raw calls](calls.jsonl): first 64 tokens of each of 30 source files, eight output tokens, context 4,096. One warmup pair and five timed pairs per file, alternating order, no prefix cache or drafter. Times start after tokenization and end at generator exhaustion. They exclude model loading, switch/reset, detokenization, sampling beyond greedy and network. Each pair is `[plain, grouped]`; each observation is `[wall_ms, prefill_ms]`.

- All **360 calls** including warmups matched their per-file oracle at every generated position. This tests agreement with ordinary SIN, not absolute quality.
- Pooled medians: prefill **302.44 → 190.37 ms**, complete engine call **391.88 → 279.60 ms**.
- Median of per-file median paired savings: **28.73%**, descriptive 95% bootstrap interval **28.53–29.06%**, resampling files 10,000 times. This interval measures variability within one repository, not across independent projects. Related files, short responses and heavy prefill share limit generalization. The fixture informed development. It is not the held-out promotion suite.

## 52 · WMMA at the real batch shape

```sh
make build/v6dense/v6wmma
.venv/bin/python -m qwen.v6wmma "$DENSE"
.venv/bin/python -m experimental.dense_calls "$DENSE"
.venv/bin/python -m experimental.dense_calls "$DENSE" --prompt 16 --files 2
./sin qwen "$DENSE" 'Explain causal attention and its memory cost over long prompts. Include a worked example.' --wmma-fp16
```

[Q/K/V](qkv.json) used reconstructed real first-layer inputs. [Output and MLP](ffn.json) used real weights with synthetic inputs. On the 32-position Q projection the fastest packed control took **311.91 µs**, versus **52.68 µs** including activation pack. [Protocol and variants](../../docs/v6wmma.md). This is not the old expanded-weight control.

The integrated engine now uses one or two groups of 16 positions and a four-way split for K/V. It repacks per projection. All other row counts use packed HIP. Weights stay compressed. The model uses FP16 operands with FP32 accumulation, **not the same arithmetic as ordinary SIN**. Short prompts may never enter this path. Timing excludes one-time allocation and tuning.

[Six 64-token prompts](dense.jsonl), eight outputs, three alternating timed pairs each after warmup: pooled prefill medians **401.18 → 200.67 ms**; complete calls **575.84 → 374.99 ms**. Median paired saving by file **34.85%**. [Two 16-token prompts](dense16.jsonl) gave **10.26%** median paired savings. All eight continuations matched within these tests, but final prompt logits changed (worst relative L2 **0.001331**). No claim of exactness, broad quality parity or per-token decode speedup. Re-evaluate on long and marginal prompts before promotion.

A [longer smoke test](long.jsonl) repeated the first three 64-position prompts with 64 outputs and one timed pair after warmup (`--tokens 64 --files 3 --rounds 1`). IDs matched. Complete-call savings fell to 10.3–12.7% as decode took a larger share; too few pairs for a speed claim.

## Hybrid execution track

[The 35B decoder and NextN verifier](../../docs/hybrid-decoder.md) are separate correctness work. They do not use the Qwen3 Coder routing layout. [Journal measurements](../../docs/journal.md) compare the cost of replay with snapshots at both hybrid head counts.

## Still open

Independent repositories and long generations; matched contemporary Vulkan and HIP controls; grouped-query attention and KV precision; draft selection before startup; a genuinely batched hybrid verifier; and supported XDNA execution. Neither experimental path is a default.
