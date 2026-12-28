# Wide prefill on Strix Halo

One local Ryzen AI Max+ 395 / Radeon 8060S, Linux and ROCm 7.2. [Same SHNF v2 page images as FORGE](../README.md). These are development results, **not** a new leaderboard submission or a comparison of unrelated models.

## Use the exact path

```sh
make bulk
./sin chat "$FOUR_IMAGE" --ctx 16384 --tile 128 --prefix-cache --staged-load
./sin chat "$HYBRID_IMAGE" --tile 128 --staged-load
./sin run "$FOUR_IMAGE" --ctx 16384 --tile 128 --mtp --draft-tail --width 4 --draft-recall --min-gap 1 --staged-load --serve 8080
```

The switch is `--tile 32`, `64` or `128` on hybrid `run`, `chat`, `pipeline` or `four`. No recompile of weights. The libraries are separate; omit the switch to keep the original behavior. Supported: GGUF or `execution-page-v1`, Qwen3.6 and Qwen3.8 through 4096 positions, stock Qwen4 through 16384. The wide 27B build includes Twin27. Qwen4 uses the long indexed build even for a shorter context. Not for conventional Qwen3, the experimental Wave32 file layout or concurrent requests. GPU workspace excluding model weights and optional snapshots rises from 585 to 927 MiB on 35B, 1,488 to 2,051 MiB on 27B and 1,243 to 1,729 MiB on long Qwen4. As before, prefix reuse and draft recall cannot be combined. On `run`, choose explicit scheduling flags rather than combining them with `--tuned`.

## What changed

The target processes up to 128 prompt positions layer by layer. Each routing pass can now assign 1,024 token/rank slots to eight-row expert jobs. Sharing the gate, up and down reads across more tokens saves the most on MoE models. The selected contributions still accumulate in original rank order. Exact dense projections use the original 16-row or smaller HIP kernels, not reduced precision. Dense 27B benefits less because it has no routed experts. The recurrent update consumes each row in order, reusing six state banks. Convolution and lexical rings have 256 slots so a wide tile cannot overwrite taps it still needs. The final prompt scores just its last row; decode and speculative verification still use the full 248,320-token target vocabulary. Wide prompts automatically use early first-ID emission. When caching, a short final tile keeps the snapshot boundary within 16 positions of the prompt end.

![Time to first ID](../../../assets/prefill.svg)

One shared 273-token excerpt from the recurrent research notes. Both paths use early emission, MTP width 4, recall, gap 1 and the NextN tail optimization. Qwen4 uses the external Q4_K predictor. Same GPU-resident weights, distinct state buffers. One warmup pair, five alternating timed pairs, no prefix cache. Excludes loading and tokenization. Samples are `[prefill_ms, whole_ms, decode_tps]`; saving is the median within-pair reduction, not the ratio of two medians. Not 30 independent prompts.

| Model | First ID, 16 → 128 rows | Paired prefill saving | Full 12-output call, medians |
|---|---:|---:|---:|
| [Qwen3.6](A.jsonl) | 1,066 → 824 ms | 22.71% | 1,226 → 986 ms |
| [Qwen4](G.jsonl) | 1,187 → 954 ms | 19.75% | 1,433 → 1,200 ms |
| [Qwen3.8](C.jsonl) | 3,905 → 3,708 ms | 5.05% | 4,373 → 4,178 ms |

Full vocabulary FP32 digests matched across 273 forced positions per model: **203,374,080 logits**. All paired generations and draft counters agreed. These checks do not establish equivalence on every input.

### Qwen4 at longer lengths

[Ledger records](ledger.jsonl), one additional uncached call at each length, 32 greedy outputs. Compared to the [earlier screen](../stride/contexts.jsonl), not alternating with a competitor. Repeated filler; not a natural-language cohort. All 96 IDs matched ordinary Vulkan. Internal timings have different first-token boundaries. Vulkan MTP diverged on the longest case.

| Input IDs | Prior SIN prefill | Wide SIN prefill | Wide SIN decode | Prior Vulkan MTP prefill |
|---:|---:|---:|---:|---:|
| 4,021 | 17.49 s | 14.20 s | 112.05 tok/s | 2.86 s |
| 8,121 | 36.29 s | 30.13 s | 92.47 tok/s | 6.07 s |
| 16,321 | 74.10 s | 62.08 s | 100.89 tok/s | 12.89 s |

A separate paired 4,021-token run in [G.jsonl](G.jsonl) took 17.65 → 14.36 s to first ID. **Fresh long requests still finish much sooner in Vulkan.**

## Matrix experiments — not enabled by `--tile`

The [gfx1151 WMMA kernel](../../../hybrid/bulk_matrix.hpp) stages a 16-output by 256-column dequantized panel in shared memory. Four waves reuse it across 64 input positions. Q8_0, Q4_K, Q5_K and Q6_K dense projections can use it; routed experts, incomplete tiles and the vocabulary head stay on the original arithmetic. The matrix version converts inputs and weights to FP16, with FP32 accumulators. The corrected version also stores each scaled rounding remainder and evaluates two cross products. It omits the product of both remainders and changes accumulation order. **Both are approximate** and only available in measurement libraries.

Three alternating timed pairs after warmup on a fixed 128-token excerpt, one output. Each variant is compared against the separate 16-row reference, not against exact wide prefill. Forced winners cover the 128 positions on that same excerpt. The eight additional 128-token prompts per model combine note excerpts with four known code and four known multilingual prompts. Both builds matched all eight short eight-token continuations per model. This small result does not measure general quality.

| Model | FP16 prefill saving / forced winners | Corrected saving / forced winners |
|---|---:|---:|
| Qwen3.6 | [50.22% · 127/128](matrixA.jsonl) | [44.54% · 128/128](correctA.jsonl) |
| Qwen4 | [47.74% · 119/128](matrixG.jsonl) | [42.67% · 128/128](correctG.jsonl) |
| Qwen3.8 | [64.12% · 128/128](matrixC.jsonl) | [38.06% · 128/128](correctC.jsonl) |

### Longer quality control

The short samples masked real differences. A separate 1,024-position forced history takes the first 1,024 IDs of concatenated multilingual then code fixtures, with independent recurrent and attention state for each build. Full 248,320-way distributions are compared on CPU against exact wide prefill. KL is `D(exact || candidate)` in nats, averaged per position. Each row represents one contiguous history, not 1,024 independent prompts.

| Model | FP16 winners | Corrected winners | Mean KL, FP16 → corrected |
|---|---:|---:|---:|
| [Qwen3.6](distA.jsonl) | 996/1024 | 1006/1024 | 0.00400 → 0.00317 |
| [Qwen4](distG.jsonl) | 921/1024 | 1020/1024 | 0.03820 → 0.000324 |
| [Qwen3.8](distC.jsonl) | 1023/1024 | 1024/1024 | 2.59e-6 → 6.90e-8 |

Even when all greedy IDs agree, the corrected dense model does not reproduce the reference logits exactly. Neither matrix variant is selected by normal inference or tuning.

## Reproduction

Use local trusted weights, the repository's Python environment and a clean build. The screen allocates extra workspaces for side-by-side checks. Run one process at a time. `NAME` is `pipeline`, `pipeline27` or `four` respectively for Qwen3.6, Qwen3.8 and Qwen4. Use the matching baseline library and the original execution-page-v1 image, with both stock shards and the Q4_K predictor compiled into Qwen4.

```sh
make pipeline pipeline27-twin four-long bulk bulk-matrix bulk-correct distribution
export SIN_STAGED_LOAD=1
python -m experimental.forge.bulk "$IMAGE" "build/hybrid/$NAME-bulk.so"  # add --ledger on Qwen4
python -m experimental.forge.matrix "$IMAGE" "build/hybrid/$NAME-matrix.so"
python -m experimental.forge.matrix "$IMAGE" "build/hybrid/$NAME-correct.so"
python -m experimental.forge.distribution "$IMAGE"
python -m experimental.forge.bulk_context "$FOUR_IMAGE"
python -m experimental.forge.prefix4 "$FOUR_IMAGE" --tile 128 --ctx 2048
```
