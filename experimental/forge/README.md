# FORGE · lossless compilation and local deployment

[Archived records](results.json) · [Compiler and CLI](../../docs/forge.md) · [Chart generator](chart.py)

One Ryzen AI Max+ 395, Radeon 8060S, 128 GiB shared memory, Linux, ROCm 7.2 and local NVMe. Four existing checkpoints, one sequential conversion each. The compiler timers include source planning, streaming reads and hashing, execution-order writes, file synchronization, section hashing, reverse-layout digest verification and publication. No download, GPU profiling or model generation is charged to compilation. No attempt was made to drop the OS page cache. A short generation smoke test ran during part of the conversion batch. These are observed times, not disk specifications or forecasts for other machines.

| Model | Tensors | SHNF GiB | Pack through sync | Total |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B UD-Q4_K_XL | 753 | 21.285 | 12.5 s | 33.0 s |
| Qwen3.8-27B Q4_K_M | 866 | 15.934 | 10.0 s | 26.1 s |
| Qwen4-35B-A3B UD-Q4_K_M plus Q4_K MTP | 944 | 34.240 | 29.6 s | 61.7 s |
| Qwen3-Coder-30B-A3B Instruct Q4_K_M | 579 | 17.284 | 21.1 s | 37.9 s |

The Qwen4 row includes two shards and a separate predictor. All four files together add **6.01 MiB** of headers and alignment over the six original source files. Keeping both sets consumes both sets of disk space. The compiler does not compress model weights or reduce their bit depth.

## Does the file layout accelerate inference?

On this fixture, rates were close. The comparison uses the same short raw merge-sort prefix (see `PROMPT` in [bench.py](../../forge/bench.py)), 32 output IDs, one warmup and five timed calls per arm, GGUF first. Width-three NextN with a 65,536-row draft prefix on Qwen4 with its separate predictor, serial decoding on the other three. Native SIN on both sides. Load, BPE encoding and text rendering are excluded from decode; startup is the time to open and prepare the engine, including imports or calibration where applicable. All timed and warmup calls matched within each model. No cross-model or external comparisons.

| Model | GGUF decode tok/s | SHNF decode tok/s | GGUF startup | SHNF startup |
|---|---:|---:|---:|---:|
| Qwen3.6 | 52.77 | 53.45 | 6.67 s | 7.01 s |
| Qwen3.8 | 11.50 | 11.45 | 4.58 s | 5.75 s |
| Qwen4 | 105.62 | 107.13 | 8.76 s | 9.41 s |
| Coder | 81.97 | 81.69 | 5.57 s | 5.83 s |

A single load per format is not a robust startup study. The compiled files took **longer** to open here. Neither small rate differences nor the result of selecting a preset on this same prompt demonstrate a general format speedup. No automatic switch from GGUF.

## Tuning is a different comparison

The `tuning` records use the SHNF files only. One warmup and three measured calls per schedule. All **26/26** schedule trials matched the serial output sequence within the model. The winner minimizes warmed whole-call median, not decode alone. On this particular code prefix, the three hybrids chose width four with draft recall and a gap of one, and 27B also chose twin projections. The Coder trial just uses its existing engine profile. These are in-sample choices, not hardware peak measurements, canonical leaderboard submissions or settings guaranteed to generalize. Retune for local builds. GPU trials were sequential.

```sh
# Repeat for each conventional or single-file hybrid, in a private destination.
./sin compile "$HYBRID" -o models/local.shnf
./sin verify models/local.shnf --against "$HYBRID"
./sin benchmark "$HYBRID" models/local.shnf --compare --rounds 5 --tokens 32
./sin tune models/local.shnf
# For the split model, provide --sidecar "$MTP" at compile, verify and benchmark.
# The following reads archived data only:
.venv/bin/python -m experimental.forge.chart
```

## Full target logits and reconstruction

[Four sequential differential checks](logits.jsonl) compared all 28,700,672 FP32 target logits byte for byte. Each model was forced through its first 32 BPE positions of [the same public note](../research/recurrent.md). The check compares each packed image with its own GGUF under the same SIN kernels. The Qwen4 target test opens the separate predictor but does not invoke it; the generation benchmark above exercises that path. This does not prove equivalence to another engine or correctness for all positions.

```sh
.venv/bin/python -m experimental.forge.compare "$HYBRID" models/local.shnf
# Replace paths with the corresponding pair for the other models, or for Qwen4:
.venv/bin/python -m experimental.forge.compare "$FIRST" models/four.shnf --sidecar "$MTP"
```

`verify --against` independently re-read all six source files. An additional disk restoration of the three-file Qwen4 bundle matched each original via `cmp`. Tests on a smaller Qwen3-0.6B model also checked file restoration and direct generation. Original source files were retained.
