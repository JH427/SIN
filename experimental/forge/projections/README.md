# Quad: exact shared-output prefill

On the development branch, `make quad` builds three separate libraries for Qwen3.6-35B, Qwen4-35B and Qwen3.8-27B. Use `--quad --tile 128` with `chat`, `run`, `pipeline` or `four`. Tiles 32 and 64 are also supported. This is an optional GPU execution path for the same GGUF or execution-page-v1 SHNF v2 weights. It does not enable WMMA, quantize activations, reduce the target vocabulary or change the context limit. The ordinary, [Bulk](../prefill/README.md) and [Span](../scale/README.md) paths remain available. No automatic selection.

```sh
make quad
./sin chat "$FOUR_IMAGE" --quad --tile 128 --staged-load --ctx 16384 --prefix-cache
./sin run "$HYBRID_IMAGE" 'def merge_sorted(a, b):' --quad --tile 128 --mtp --width 4 --draft-recall --min-gap 1 -n 32
```

Quad uses the 128-row workspace, not the larger Span workspace. As with Bulk, Qwen4 uses a long-capable QSA build even for a short request. Qwen3.6 and Qwen3.8 are limited to 4,096 positions here. Do not combine with Wave32 images or tiles above 128. Chat can reuse the draft settings from `--tuned`; for `run` specify the desired schedule explicitly. Prefix caching is incompatible with draft recall.

## Why this kernel

A `rocprofv3` trace of a 4,096-ID Qwen4 prompt found **99,856 launches** of one 16-position Q8 projection kernel, accounting for 43.05% of summed kernel time. The recurrent state update took 8.33%. In a separate exploratory 256-ID screen, combining dispatches alone did not help. Reusing each activation for four outputs in a wave did. A separate split recurrent update prototype either lost time or changed numerical results, depending on the multiply-add order; it is not enabled.

- [Shared projections](../../../hybrid/twin27.hpp): each wave works on four Q8 output rows across eight prompt positions on the MoE models. It reads each pair of activation vectors once per position for those four rows. This is instruction-level reuse, **not** a claim of four times less physical traffic. On the 27B model, two outputs across 16 positions performed better than the four-row geometry.
- [Dispatch](../../../hybrid/pipeline.hip): grid Y maps independent prompt subtiles. Complete 16-position groups share a launch; the remainder uses the existing smaller kernels. The accumulation order inside each dot product and the wave reduction tree remain unchanged.
- [Routed products](../../../hybrid/routes.hpp): grouped jobs retain the original token and rank slots. Batches with at least 128 assignments share activations across two gate/up pairs or four down outputs. Partial jobs write only valid slots. The bounded launch grid from Span avoids unnecessary blocks.

![Qwen4 kernel time breakdown](../../../assets/projections.svg)

| Kernel family | Bulk calls → Quad calls | Summed time · Bulk → Quad |
|---|---:|---:|
| Q8 projections | 110,097 → 13,763 | 6.713 → 4.169 s |
| Routed products | 2,560 → 2,560 | 4.144 → 3.408 s |
| Other projections | 24,832 → 3,104 | 0.958 → 0.473 s |
| Recurrent update | 960 → 960 | 1.228 → 1.192 s |
| Attention | 320 → 320 | 1.325 → 1.306 s |
| Other | 16,297 → 16,297 | 0.378 → 0.375 s |
| **Total** | **155,066 → 37,004** | **14.747 → 10.923 s** |

The Q8 and routed families still account for about 69% of Quad kernel time. No recurrent or attention arithmetic was changed. Small timing differences in those rows are not attributed to the new kernels.

[Bulk](bulk.json) and [Quad](quad.json) report summed dispatch durations from one independent process each, not elapsed request time. Kernel names group vocabulary, predictor and shared-FFN Q8 projections together with backbone Q8. Other kernels include normalization, routing, initialization, copies implemented as kernels and elementwise operations. Neither these totals nor call counts are hardware bandwidth counters. Both traces use the first 4,096 tokens of the synthetic orders prompt with one requested ID. Timed pairs below do not run the profiler.

## Paired engine timings

One Ryzen AI Max+ 395, Radeon 8060S, Linux and ROCm 7.2. Same resident [FORGE page images](../README.md), independent GPU workspaces. Qwen4 includes the Q4_K sidecar. Both arms use 128-row tiles, early first ID, MTP width 4, draft tail, recall prefix 8192 and gap 1. No prompt reuse. First ID and complete call exclude load, tokenization and HTTP. Each row uses one warmup pair followed by alternating timed pairs. Durations are medians in milliseconds; savings are medians of within-pair reductions. Inputs are overlapping prefixes of one familiar [synthetic order list](../span_race.py), **not independent prompts**. The 16-output limit weights these results toward prompt performance.

| Model · input | Pairs | First ID · Bulk → Quad | Paired saving | Complete · Bulk → Quad | Paired saving |
|---|---:|---:|---:|---:|---:|
| [Qwen3.6 · 223](A.jsonl) | 5 | 657 → 487 | 25.80% | 806 → 635 | 21.03% |
| [Qwen4 · 223](G.jsonl) | 5 | 766 → 586 | 23.43% | 906 → 724 | 19.98% |
| [Qwen3.8 · 223](C.jsonl) | 5 | 3,021 → 2,848 | 5.74% | 3,453 → 3,280 | 4.96% |
| [Qwen4 · 4,096](long.jsonl) | 2 | 15,132 → 11,516 | 23.90% | 15,261 → 11,647 | 23.68% |

Decode rates on the short screen changed little. This is not a sustained decode improvement, a head-to-head speed claim or a new leaderboard result. The previous [Vulkan control](../scale/README.md) used different prompt lengths and still establishes a substantial fresh-prompt deficit.

## Correctness checks

At 223 forced positions across the three models, SHA-256 digests covering **166,126,080 FP32 target logits** matched the existing 128-row path. All 21 pairs including warmups (18 short and three long, 42 calls total) matched output IDs and draft acceptance counts. The 4,096-position run compares generation and draft counters, not every historical logit.

A [separate clean-build check](verify.jsonl) used 193 positions, compared 32-, 64- and 128-row Quad tiles against the 128-row Bulk control and exercised serial output, verification, forced draft rejection, a 192-position cache hit across tile changes and cold retry after cancellation. These checks are not a guarantee for every checkpoint or input.

## Reproduce

```sh
make pipeline pipeline27-twin four-long bulk quad
export SIN_STAGED_LOAD=1
# Repeat for each of the three execution-page-v1 images, sequentially.
python -m experimental.forge.quad "$IMAGE"
python -m experimental.forge.quad_verify "$IMAGE"
python -m experimental.forge.quad "$FOUR_IMAGE" --long --rounds 2
# Use fresh output directories. Trace files may contain private machine details.
rocprofv3 --kernel-trace --stats --output-format csv -d build/prof-bulk -- python -m experimental.forge.quad_profile "$FOUR_IMAGE"
rocprofv3 --kernel-trace --stats --output-format csv -d build/prof-quad -- python -m experimental.forge.quad_profile "$FOUR_IMAGE" --quad
python -m experimental.forge.quad_profile --summarize build/prof-quad/*/*kernel_stats.csv
python experimental/forge/projections/report.py
```
