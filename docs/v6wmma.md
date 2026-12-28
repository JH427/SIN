# Phase VI · Q4_1 at 16 and 32 prompt positions

Does packing FP32 activations and running fused WMMA beat the engine's packed projection? This standalone probe does not enable the separate [opt-in dispatch](../experimental/phase6/README.md). Unlike the [128-position lab](fused.md), it calls `project<3,32>` and `project<3,64>` from `src/qwen.hip` directly, selecting the actual `src/packed.hpp` eight-position tile. The numbers in `packed32` and `packed64` are threads per block, not token counts.

```sh
mkdir -p build/v6dense
TMPDIR="$PWD/build/v6dense" hipcc -std=c++20 -O3 -march=native --offload-arch=gfx1151 src/v6wmma.hip -o build/v6dense/v6wmma
.venv/bin/python -B -m qwen.v6wmma "$DENSE" --cpu-only
.venv/bin/python -B -m qwen.v6wmma "$DENSE" > build/v6dense/qkv.json
# First comparison only:
.venv/bin/python -B -m qwen.v6wmma "$DENSE" --rows 32 --fields attn_q
# Other projection shapes; these use synthetic inputs:
.venv/bin/python -B -m qwen.v6wmma "$DENSE" --fields attn_output ffn_gate ffn_up ffn_down
```

Set `DENSE` to a trusted Qwen3-8B Q4_1 GGUF. The default Q/K/V run tokenizes the prompt printed in the report, takes the first 32 or 16 tokens and reconstructs the first layer's input from Q4_1 embeddings and the model's RMSNorm epsilon and scales. This is a CPU reconstruction rounded to FP32, not a bitwise capture of GPU normalization. The optional output/MLP tests use seeded uniform inputs, **not** hidden states. Every comparison shares the exact same resident FP32 inputs and GGUF weights. `--cpu-only` computes reference norms without launching GPU work.

## Reading the result

- `M` positions × `K` inputs, `N` outputs per position. A separate CPU decoder reconstructs weights in FP32, reduces in double and stores FP32. Every output is checked after poisoning the destination. Nonfinite or excessive relative L2 (packed ≥ 1e-5, fused ≥ 1e-3) aborts the run. `max_abs` reports the largest absolute deviation. Passing this check does **not** imply greedy equivalence.
- `fusedR_sS` reuses a weight fragment for `R` groups of 16 positions. `S` partitions the reduction dimension across waves. For `S > 1`, a second kernel sums partial FP32 results. The 1,024-output K/V matrices have only 64 waves with `R=2`, `M=32`, `S=1`; they also test `S=16` to trade additional memory traffic for parallelism.
- `inclusive_us` is the median of 11 HIP event intervals after two warmups, including activation packing on **every** fused call and any split reduction. `matrix_us` excludes packing but includes reduction. `pack_us` is measured separately; do not subtract medians. `inclusive_speedup` divides the fastest packed median by the fastest fused inclusive median. No transfer, allocation, CPU reference, model load or tokenization time is counted. Variants run in fixed order on hot data; this is a tuning screen, not a paired request benchmark.
- `scratch_bytes` counts the required temporary buffer: `2*M*K` bytes for the activation pack plus `4*S*M*N` for split partials only when `S>1`. The probe allocates capacity for the largest split before timing. No expanded weight buffer is used.

### Static resources

AMD clang 22.0.0git `f58b06d` with the command above emitted wave32 and zero fixed private segment bytes throughout these kernels. Code object metadata (not measured occupancy or bandwidth):

| Kernel | VGPR | SGPR | Fixed LDS bytes |
|---|---:|---:|---:|
| packed32 / packed64 | 89 | 34 | 0 / 8 |
| fused1 unsplit / split | 50 / 49 | 15 / 14 | 0 |
| fused2 unsplit / split | 73 / 72 | 15 / 14 | 0 |
| pack | 7 | 10 | 0 |
| combine 4 / 16 | 10 / 28 | 8 / 10 | 0 |

To inspect a rebuild, run `llvm-objdump --offloading build/v6dense/v6wmma` then `llvm-readobj --notes build/v6dense/v6wmma.0.*gfx1151` using ROCm LLVM.

## Integration boundary

`src/v6wmma.hpp` is the tested-by-the-probe implementation; include it after HIP and `Tensor`. Only consider gfx1151 wave32 dense, unpaired projections passing `v6wmma::eligible(w,M)`. Keep the existing fallback for all tails, verification, decode, experts and unsupported shapes. Reserve aligned device scratch of at least `v6wmma::bytes(w,M,S)` before graph capture; use the maximum over sequential calls. For a chosen specialization on the engine stream:

```cpp
v6wmma::pack<M>(st, x, scratch, w.cols);
v6wmma::project<M,R,S>(st, w, scratch, y);
```

Share the pack only when the normalized input, width and row count are unchanged, e.g. consecutive Q/K/V. Never alias scratch with input/output or concurrent work. FP16 operand rounding and changed accumulation order make this a separate precision experiment. Measure full prefill and replay complete greedy continuations before considering opt-in dispatch; a kernel win alone does not justify replacing packed inference.
