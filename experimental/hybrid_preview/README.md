# Hybrid serving preview · Qwen3.8 27B and Qwen3.6 35B

Ryzen AI Max+ 395, Radeon 8060S gfx1151, Linux x86-64, ROCm 7.2. One user, greedy decoding, resident weights. Two separately compiled HIP specializations, same controller. `HYBRID27` denotes Unsloth Qwen3.8-27B-Q4_K_M and `HYBRID` denotes Unsloth Qwen3.6-35B-A3B-UD-Q4_K_XL. Use a fresh GPU build and `make pipeline pipeline27` first. Run these commands one at a time from the root.

## 27B code continuation

One [development prompt](../hybrid_race.py), 30 input IDs, 64 output IDs. `[0,3,5]` rotated across turns in SIN, one isolated b13097 Vulkan server per width. One warmup per configuration (turn 0) and three measured turns; medians below. Width zero means no predictor. SIN uses tile 16 and limits proposals to 65,536 vocabulary rows; width 5 also uses a gap cutoff of 3. Vulkan uses its own draft defaults with the indicated maximum width. All 24 outputs, including warmups, matched SIN serial. **The fastest tested Vulkan configuration won.**

| Engine | Draft width | Decode tok/s | Elapsed ms |
|---|---:|---:|---:|
| [SIN](bench27.jsonl) | 0 | 11.46 | 6,123 |
| SIN | 3 | 28.45 | 2,851 |
| SIN | 5 + gap | 27.82 | 2,899 |
| [llama.cpp Vulkan](vk27.jsonl) | 0 | 12.54 | 5,317 |
| llama.cpp Vulkan | 3 | 29.80 | 2,439 |
| llama.cpp Vulkan | 5 | 33.68 | 2,199 |

SIN measures 63 subsequent outputs after prefill and in-process generation wall time. Vulkan reports server `predicted_per_second`; elapsed is client-side loopback `/completion` time. Both take raw IDs, excluding tokenization and load. No prompt reuse. Vulkan `-c 512`, SIN 4096 capacity. Not equal timer boundaries, identical implementations or a general workload. These are development measurements before the optional checkpoint and streaming refactor; the pilot is not a promotion cohort.

```sh
P=.venv/bin/python
$P -m experimental.dense27_race "$HYBRID27" > sin27.jsonl
$P -m experimental.dense27_race "$HYBRID27" --bin "$VULKAN_DIR" --reference sin27.jsonl > vk27.jsonl
```

`VULKAN_DIR` contains `llama-server` and its b13097 libraries. The [reference runner](../vulkan_race.py) checks tokenization, disables reuse and terminates each server. A separate one-pass tuning check on this same code prompt (not warmed pairs) saw 24.14 tok/s at width 5, full vocabulary, no gap; 25.51 with the proposal cap, no gap. No new default based on those numbers.

## Checks, not throughput claims

- [27B controls](dense27.jsonl): six prompts × seven outputs, independently tokenized and completed with the same GGUF in b13097, no special tokens, no cache or speculation. [Expected IDs](../../hybrid/greedy27.jsonl). One-row serial, tiled serial, MTP and forced bad proposals all match. [Full-logit differential](verify27.jsonl): 32 positions × 248,320 FP32 logits across tiles 2–6, 8 and 16, plus mixed partial commits and stop checks. This compares SIN to itself, not Vulkan logits. Other 27B quantizations passed [layout checks](../../docs/dense27.md) only.
- [35B long prompts](context.jsonl): serial one-row versus tiled width 5 on four synthetic tasks at 257, 512, 1024 and 2048 prompt tokens. All 16 output IDs matched at each depth. Different tasks, single trials, no stop replays. MTP was slower for decode on the longest task (40.6 vs 47.8 tok/s). The [edge check](edge35.jsonl) goes to 4096: both runs tile the intervening history identically; only windows around the 12 recorded positions switch between one row and 16 rows. All full-vocabulary target hashes agree. A 4097th consumed position was rejected. No claim about semantic retrieval accuracy.
- [35B](cache35.jsonl) and [27B](cache27.jsonl) checkpoints: 96/100 reused, exact greedy outputs, changed successor invalidates the snapshot, cancellation and predictor-mode switch both force cold restart. Single calls, not comparative timing. [HTTP checks](stream.jsonl) in 35B then 27B order: discovery, completion, chat, SSE parity, unsupported tools by default and excess budget rejection. A separate Horizon Code safe-mode test on each model read a fresh file via `read_file`, reproduced the random marker and closed the port. Not a coding benchmark.

```sh
./sin pipeline "$HYBRID27" --width 3 --tile 16 --draft-vocab 65536
$P -m experimental.hybrid_verify "$HYBRID27" --positions 32
$P -m experimental.context_suite "$HYBRID" --no-stops
$P -m experimental.hybrid_edge "$HYBRID"
$P -m experimental.hybrid_cache "$HYBRID"
$P -m experimental.hybrid_cache "$HYBRID27"
$P -m experimental.hybrid_http "$HYBRID" "$HYBRID27"
```
