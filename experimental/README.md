# SIN experiments

[FORGE · SHNF v2 conversion and runtime controls](forge/README.md)

[APEX · hybrid prompt processing and draft recall](apex/README.md) · [Stock Qwen4 control runs](stock/README.md) · [Hybrid serving](hybrid_preview/README.md)

## Phase VI

[**GPU-resident 35B, NextN, predictive drafting, online attention and branch cache →**](phase6/device/README.md)

[**First integrated results · grouped MoE, WMMA and real NextN verification →**](phase6/README.md)

[**Before Phase VI: five investigations, upstream comparisons and test priorities →**](research/README.md)

**Can the engine predict when *not* to speculate?** And when several tokens hit the same expert, can we fetch those weights just once? These are the first two experiments. The [research map](RESEARCH.md) lays out the controls, prior work and promotion criteria for each path.

## 01 · Race the controller

Build the [engine and scheduler](../README.md#first-light). Run one GPU job at a time:

```sh
.venv/bin/python -m experimental.race "$DENSE" "$CODER" --draft "$SMALL" \
  --rounds 2 --tokens 32 --source experimental/table.inc > build/race.jsonl
```

The harness keeps the draft resident even for ordinary generation to control memory pressure. Each prompt has one warmup for each mode followed by rotating order. Times include prompt processing and generation, not model loading, index construction, detokenization or HTTP. The oracle is the first ordinary SIN token sequence. A mismatch aborts the run. Width cap three; 4,096 context; one sequence. The repetition fixture is deliberately in the index — it tests the mechanism, not generalization.

**Exploratory medians, milliseconds per call** · Ryzen AI Max+ 395, Radeon 8060S, ROCm 7.2. All 54 calls including warmups returned 32 IDs and agreed with their respective baselines. Two timed repeats are not enough for a general speed claim.

| Target / prompt | Ordinary | 0.6B fixed | Adaptive + source |
|---|---:|---:|---:|
| 8B / prose | 889 | **485** | 557 |
| 8B / code | 945 | **593** | 635 |
| 8B / repeated switch | 2,058 | 1,659 | **1,572** |
| Coder / prose | **470** | 579 | 492 |
| Coder / code | 518 | **487** | 568 |
| Coder / repeated switch | 1,438 | 1,396 | **1,278** |

**Decision: narrow.** Calibration and draft startup are expensive on short responses. Both repetition cases selected source proposals, but the controller lost to fixed drafting on three of the remaining four. Keep it off by default. Next test: predict break-even *before* paying neural prefill, using prompt length, expert count, expected output budget and measured cost per verified token.

## 02 · Count the weights worth sharing

```sh
.venv/bin/python -m experimental.routes "$CODER" > build/routes.jsonl
```

The native trace retains each layer's ordered top-k IDs, before any grouping. Replay the same 128 input tokens in tiles of 1, 2, 4, 8, 16 and 32. These are short **cycled** inputs, not independent production traces. Every ordered route matched single-position execution in all three workloads. For each layer, count distinct experts per tile and weight by the actual GGUF gate/up/down byte sizes. The comparison is with reloading every selected matrix once per token.

| Tile | Expert selections per layer | Mean distinct, range across prompts | Ideal reduction in selected expert bytes |
|---:|---:|---:|---:|
| 2 | 16 | 13.07–13.65 | 14.6–18.2% |
| 4 | 32 | 20.38–22.85 | 28.4–36.2% |
| 8 | 64 | 29.51–34.11 | 46.5–53.7% |
| 16 | 128 | 41.37–47.29 | 62.9–67.6% |
| 32 | 256 | 46.83–62.60 | 75.4–81.7% |

**Decision: prototype grouped prefill first.** At four positions even the ideal expert union is about 2.5–2.9× as large as one token's eight selected experts. A verifier still has to amortize this work across *accepted* tokens. Test grouping on natural code and long prefill before touching decode. These are logical upper bounds, **not measured DRAM savings or speedups**. Hardware caches can already exploit some overlap. No expert was skipped.

## 03 · Task boundary

```sh
HORIZON_CODE=/absolute/path/to/horizon-code .venv/bin/python -m experimental.horizon_task "$SMALL"
```

Optional local integration check, not a coding benchmark suite. Starts a fresh loopback service for each condition, writes a random marker in a disposable workspace, asks a safe-mode agent to read it and checks the reply and port shutdown. Both cache settings passed on 0.6B. Include first-start costs; a single paired trial does not isolate cache benefit.
