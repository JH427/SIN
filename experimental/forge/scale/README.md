# Scaling MoE prompts past 128 rows

Development branch, Linux / ROCm 7.2 / Radeon 8060S (gfx1151). Same hardware and local execution-page-v1 images as [FORGE](../README.md). The 35B tests use Qwen3.6 UD-Q4_K_XL and Qwen4 UD-Q4_K_M with the external Q4_K predictor. The dense test uses Qwen3.8-27B Q4_K_M.

## Using the exact implementation

From `main`, with the regular prerequisites installed:

```sh
make span
./sin chat "$HYBRID_IMAGE" --tile 512 --staged-load
./sin chat "$FOUR_IMAGE" --tile 256 --ctx 16384 --prefix-cache --staged-load
```

`--tile 256` and `--tile 512` use the same separate library. Qwen3.6 supports up to 4,096 positions; Qwen4 up to 16,384 with `--ctx` (default 2,048). Use GGUF or standard execution-page-v1 SHNF v2, not wave32-v1. For dense 27B, keep `make bulk` and `--tile 128`. Large tiles are opt-in. Workspace (not including weights or optional snapshots) grows from 927 to 2,101 MiB on Qwen3.6 and from 1,729 to 3,394 MiB on long Qwen4. Defaults, tuned schedules and the authoritative greedy target are unchanged. No weight conversion needed.

### What runs on the GPU

A 512-row prompt can produce 4,096 token/rank assignments per layer. The scheduler partitions them by expert into jobs of up to eight rows. Launching one block group for every possible slot would waste a lot of work. For `S` assignments and `B` rows per job, each of 256 experts can leave at most `B−1` rows unused. The exact upper bound used for the grid is `min(S, floor((S + 256 × (B−1))/B))`. For `S=4096, B=8`, at most 736 groups launch; surplus blocks exit on the GPU. There is no host readback of the actual job count.

The FP32 expert reductions keep rank order. Dense projections use the existing exact subtiles. The convolution and lexical rings now hold 1,024 positions so a 512-row write cannot clobber its own history. The speculative verifier still has six state banks. Larger prompt tiles do not extend the speculative window or change the model's maximum context.

The 512-row Qwen4 cache test also checked 1,032 generated tokens across a ring wrap, successor changes, cancellation, restart, mode changes and branch reuse at context 2,048. The optional snapshot adds 99,418,112 bytes.

### Controlled prefill comparison

One 512-token excerpt from [recurrent notes](../../research/recurrent.md). One warmup and three timed calls per arm in rotated order with one resident weight set and separate workspaces. MTP width 4, full draft vocabulary, no cache, early first ID and draft tail, eight output IDs. The first three rows of each record are SHA-256 digests of the entire target FP32 logit stream across 512 forced positions. Timings exclude model load and tokenization.

| Model | 128 rows | 256 rows | 512 rows | 512 + routed WMMA (lab) |
|---|---:|---:|---:|---:|
| [Qwen3.6](A.jsonl) | 1,528 / 1,597 | 1,419 / 1,491 | **1,379 / 1,453** | 1,407 / 1,501¹ |
| [Qwen4](G.jsonl) | 1,786 / 1,951 | **1,693 / 1,865** | 1,718 / 1,903 | 1,728 / 1,915 |

Median milliseconds **first ID / whole call**. ¹ Different output beginning at generated ID six. Exact paths matched full logits at both new widths against the 128-row control (254,279,680 reference values across both models), as well as output IDs and acceptance counts. Comparing medians, the best exact tile reduced prefill by 9.75% on Qwen3.6 and 5.23% on Qwen4. This is one prompt. The larger workspace can hurt decode and the best width varies by model. The final comparison uses clean builds; the initial exploratory run is not pooled with these results.

The routed WMMA build is **lab-only**. A wave gathers up to 16 routed inputs and computes 16 output rows from a cooperatively decoded weight panel. Results scatter back to token/rank slots before the normal FP32 combination. The gate/up and down products use half inputs and FP32 accumulators. Small batches stay on the exact path. Unlike the [earlier dense WMMA tests](../prefill/README.md), the non-expert projections are unchanged. Agreement on one continuation cannot establish numerical equivalence.

## Qwen4: new uncached prompts versus Vulkan

![Fresh orders and source benchmark](../../../assets/scale.svg)

Two new cases: 164 synthetic order records and a source excerpt from SIN. [Raw results](race.jsonl) include the warmups. Fresh 16K-capable sessions, no prefix cache or prompt reuse, width 4, greedy, 24 output IDs. Ordinary Vulkan runs once per prompt to set the reference (`same` means agreement with this run). For each MTP arm, turn 0 warms that prompt and turns 1 and 2 are timed. Arms ran sequentially, not interleaved. Vulkan is llama.cpp b13097, full offload except PLE, flash attention on, external predictor. SIN uses early first ID, draft tail, recall prefix 8192 and gap 1. The SIN 128-row arm checked token IDs against Vulkan. The 512-row replay checked the prompt text hashes, lengths, output IDs and draft counters against the 128-row arm using the same tokenizer.

| Prompt | MTP arm | Prefill (s) | Decode (IDs/s) | Complete (s) |
|---|---|---:|---:|---:|
| Orders · 4,702 | Vulkan | **3.97** | 83.78 | **4.25** |
| | SIN 128 | 17.71 | 106.68 | 17.93 |
| | SIN 512 | 17.81 | **108.31** | 18.03 |
| Source · 3,874 | Vulkan | **3.52** | 56.08 | **3.94** |
| | SIN 128 | 14.62 | **66.21** | 14.97 |
| | SIN 512 | 14.57 | 64.82 | 14.93 |

All MTP arms produced identical output IDs for each prompt. For source, **all** MTP arms differed from ordinary Vulkan; for orders they agreed. Matching outputs do not establish task correctness. SIN decoded faster on both prompts, but Vulkan won the entire request by a wide margin. **512 rows did not materially improve either long call.** Keep 128 as the reference rather than assuming larger is always faster.

Vulkan prefill and decode are server counters; complete time is a loopback HTTP request with pre-tokenized input. SIN reports in-engine time to the first ID, subsequent IDs/s and total generation time, with no HTTP. These are **not** equivalent timing boundaries. In particular the first ID is not necessarily the first visible text. Two prompts with two timed repetitions each do not establish general performance.

## Dense 27B: corrected matrix quality screen

[Raw pairs](dense.jsonl). The 128-row exact Twin27 and compensated matrix paths share weights and use separate workspaces. Both run the same width-4 schedule, draft recall, gap 1, early first ID and draft tail. Each 128-token input ends on a different familiar [code or multilingual prompt](../../heldout/README.md), with earlier examples from the same cohort prepended and cropped. Adjacent inputs overlap. One warmup pair per cohort and one alternating-order measured pair per input; no bootstrap or claim of independent observations. Each call requests eight IDs. Percentages are medians of paired reductions.

| Cohort | First ID · exact → corrected | Paired prefill saving | Full call · exact → corrected | Paired full saving | Output agreement |
|---|---:|---:|---:|---:|---:|
| Code | 1,713 → 1,114 ms | 35.00% | 2,112 → 1,507 ms | 28.53% | 30/30 |
| Multilingual | 1,715 → 1,115 ms | 35.00% | 2,194 → 1,591 ms | 27.49% | 30/30 |

All 480 measured output IDs and all 60 acceptance counts agreed. The corrected arm is the compensated WMMA implementation from the [prior study](../prefill/README.md), compared here against exact **128-row** prefill, not the previous 16-row baseline. These are prompt-heavy short completions, not sustained decode speedups.

The corrected method still changes logits, and the short output limit makes this a sensitivity screen rather than a general quality evaluation. Neither matrix implementation can be selected from `run`, `chat` or `--tuned`.

## Reproduction

```sh
# Use the Python environment configured for SIN. Run GPU jobs sequentially.
make pipeline pipeline27-twin four-long bulk span-expert build/hybrid/pipeline27-correct.so
export SIN_STAGED_LOAD=1
python -m experimental.forge.span "$HYBRID_IMAGE" build/hybrid
python -m experimental.forge.span "$FOUR_IMAGE" build/hybrid
python -m experimental.forge.dense_screen "$DENSE_IMAGE" build/hybrid
python -m experimental.forge.prefix4 "$FOUR_IMAGE" --ctx 2048 --tile 512
# Freeze the original source prompt; otherwise this test follows the checkout.
source_file=$(mktemp)
git show 29372b2:hybrid/pipeline.py > "$source_file"
python -m experimental.forge.span_race "$FIRST" "$MTP" "$VULKAN_BIN_DIR" "$FOUR_IMAGE" "$source_file"
rm "$source_file"
# Regenerate the chart from published data only.
python experimental/forge/scale/report.py
```
