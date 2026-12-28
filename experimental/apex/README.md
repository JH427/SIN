# Phase VII · SIN: APEX

## Release experiments · 30 code prompts

Hardware: Ryzen AI Max+ 395, Radeon 8060S, 128 GB shared memory, ROCm 7.2, `gfx1151`. Each decoder ran alone with local weights on the same machine, without locked clocks. The [synthetic code set](../heldout/code.jsonl) already appeared in earlier experiments. This is a repeated test on known prompts, not a new blind holdout or an external engine comparison.

Each prompt had one warmup pair and five timed pairs. Order alternated by prompt and turn. The engine timers include prompt work and generation; they exclude model loading, tokenization, HTTP and text rendering. No prefix hits. The in-process first ID is **not** the first visible SSE text. All three studies used greedy NextN with width 3, tile 16 and gap zero. Only compare arms within each row.

For each prompt we take the median of five paired savings, `100 × (1 − candidate / control)`, then the median across 30 prompts. A positive value means the candidate took less time. The 95% intervals resample whole prompts 10,000 times with seed 0. The two time columns are separate pooled medians over 150 measured calls per arm; their ratio need not equal the paired estimate. A win is a positive per-prompt median saving.

| Model · interval | Control | Candidate | Paired saving [95% CI] | Wins |
|---|---:|---:|---:|---:|
| [Qwen3.6-35B-A3B](code35.jsonl) · whole call | 286.4 ms | 283.3 ms | 2.70% [2.39, 3.03] | 24/30 |
| [Qwen4-35B-A3B](code4.jsonl) · whole call | 310.9 ms | 308.2 ms | 2.38% [2.17, 2.66] | 26/30 |
| [Qwen3.8-27B](dense27.jsonl) · first ID | 555.4 ms | 445.2 ms | 22.76% [21.99, 23.40] | 30/30 |
| [Qwen3.8-27B](dense27.jsonl) · whole call | 1213.4 ms | 1071.0 ms | 11.22% [11.08, 12.20] | 30/30 |

### What changed

- **35B models:** Both arms use early emission. Control projects a fixed 65,536 draft rows. [Recall](../../docs/recall.md) uses an 8,192-ID prefix plus 4,096 slots from recent target reductions. Qwen3.6 is UD-Q4_K_XL with embedded NextN, Qwen4 is UD-Q4_K_M with its Q4_K sidecar. Both generate exactly 16 IDs, ignoring stops to fix the work budget. Each model's output sequence matched its own control for every prompt, including warmups. A smaller projection can still lose if it misses likely tokens.
- **27B:** Qwen3.8 Q4_K_M, 65,536 draft rows in both arms. Control uses the regular binary with ordinary prompt scheduling. Candidate combines paired projections and early first-ID emission. This does **not** isolate the two changes. Up to 16 outputs, model stops enabled. The early schedule shifts work past the first ID, so whole-call time is the more useful speed measure.

Recall helped on most prompts but fell below the 5% full-call [promotion threshold](../RESEARCH.md). The 27B result compares a combination of changes on short code inputs, not long contexts, other languages or a separate engine. All three paths remain opt-in. All 1,080 calls, including warmups, agreed within the corresponding model and prompt.

### Reproduce

From the repository root, set local paths as in the [README](../../README.md) and [Qwen4 guide](../../docs/qwen4.md); use the Q4_K sidecar for `MTP`. Keep runs sequential. The last two commands validate and summarize the **archived** records, not the new files under `build/`.

```sh
make pipeline pipeline27 pipeline27-twin four
.venv/bin/python -m experimental.recall "$HYBRID" --cohort code >build/code35.jsonl
.venv/bin/python -m experimental.recall "$FIRST" --second "$SECOND" --sidecar "$MTP" --cohort code >build/code4.jsonl
.venv/bin/python -m experimental.prompt_tiles "$HYBRID27" --compare-twin --rounds 5 --tokens 16 >build/dense27.jsonl
.venv/bin/python -m experimental.apex.chart
.venv/bin/python -m experimental.apex.dense
```

The [direct score checks](../../experimental/recall.py) were run separately on all three checkpoints. Each matched 36 target logit rows, six sparse proposals against the full draft projection (including remapping and duplicate-aware margins), and three serial-reference generations including forced draft errors. These small tests are not a general quality guarantee.

## Dense projection design

The dense Qwen3.8-27B Q4_K_M decoder normally maps a wave to one projected output. [Twin](../../hybrid/twin27.hpp) reuses its activation loads across **two output rows**, retaining independent FP32 chains in the original order. This is not a larger generation batch. The specialization is opt-in. For 16 input positions it handles K-quant gate/up and regular projections. At 4, 5, 6 and 8 positions it handles only regular projections. The fused gate/up kernel retains the old schedule at these widths: sharing another pair of rows raised the cost of the four-position projection in a screening run.

## Development result, not a promotion test

[Six GPU calls](twin27.jsonl) on the same resident 27B Q4_K_M weights, no prefix cache. Prompt: first 125 BPE IDs of [recurrent.md](../research/recurrent.md). Up to 32 outputs, greedy width-three NextN, draft cap 65536, 16-row prompt tiles. Baseline: `4eaed65` regular kernel and scheduling. Candidate: two-output kernels **and** early first ID, so the difference cannot be credited to either change alone. Both paths returned the same 32 IDs in all calls. One warmup pair, two measured pairs in opposite orders. Excluding warmup:

| In-process interval | Original median | Candidate median |
|---|---:|---:|
| Start to first ID | 2,370 ms | 1,849 ms |
| Start to completion | 4,029 ms | 3,458 ms |

About 22% less time to first ID and 14% less time to completion **on this fixture**. No HTTP, tokenization or model loading included. Early emission moves final predictor work past first ID. This is a scheduling experiment, not a competitive decode claim. The same machine was used for other work between tests; unrelated overlapping runs were excluded. No locked clocks or independent multi-prompt confidence intervals.

Before timing, all 248,320 target logits matched the original serial decoder byte-for-byte across 48 positions from the same text with tile sizes 1, 4, 7, 9, 12, 14, 15 and 16. The final twin build also passed the [serial vs all 15 tile sizes test](verify27.json), including partial rollback and five stops, at 32 positions. These checks are not a quality guarantee for all checkpoints or contexts.

## Try it

```sh
make pipeline27 pipeline27-twin
./sin pipeline "$HYBRID27" 'def merge_sorted(a, b):' --twin --mtp --width 3 --tile 16 --draft-vocab 65536 -n 32
./sin pipeline "$HYBRID27" --twin --early-text --mtp --width 3 --tile 16 --draft-vocab 65536 --serve 18747
# After stopping the server:
.venv/bin/python -m experimental.hybrid_verify "$HYBRID27" --twin --all-tiles --positions 64
.venv/bin/python -m experimental.prompt_tiles "$HYBRID27" --compare-twin --fixture --tokens 32 --rounds 2
.venv/bin/python -m experimental.prompt_tiles "$HYBRID27" --twin --smoke --rounds 1
```

`--compare-twin` uses the current regular build as the control, not the archived executable. Both libraries must come from the same checkout. The last command isolates early emission and tail handling with the **same** twin binary on both sides. Drop `--twin` to test ordinary kernels. See the [serving notes](../../docs/hybrid-serving.md) for the longer paired test. `--twin` does not select a long-context binary; it is restricted to dense 27B and at most 4096 positions. The published LocalMaxxing records use older binaries, not these changes.
