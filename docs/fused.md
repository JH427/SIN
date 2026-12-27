# Phase V · 45 — fused Q4_1 prefill

`src/fused.hip` is a standalone gfx1151 wave32 experiment, not an inference
backend. It multiplies 128 synthetic token vectors by the real 4096 × 4096
`blk.0.attn_q.weight` projection from a Qwen3-8B Q4_1 GGUF. It keeps only the
10 MiB of original Q4_1 weights on device, avoiding the control's additional
32 MiB FP16 weight buffer. It still packs activations into a 1 MiB FP16 buffer.

From the repository root with ROCm and the project's Python environment:

```sh
mkdir -p build/wmmaphase
hipcc -std=c++20 -O3 -march=native --offload-arch=gfx1151 src/fused.hip -o build/wmmaphase/fused
hipcc -O3 -march=native --offload-arch=gfx1151 src/wmma.hip -lhiprtc -o build/wmmaphase/wmma
.venv/bin/python -m qwen.fused "$DENSE" --compare > build/wmmaphase/fused.json
```

Set `DENSE` to the GGUF file. Omit `--compare` to skip the expanded control,
or use `--cpu-only` to check extraction and compute the reference norm without
launching kernels. Only `--compare` needs the second executable.

Each wave reads 20-byte blocks directly in GGUF row order. A byte permutation
pairs adjacent codes, then packed FP16 arithmetic reconstructs the low and high
16-value fragments in registers. WMMA accumulates in FP32. `fused2`, `fused4`
and `fused8` reuse a weight fragment over 32, 64 and 128 tokens respectively.
More reuse means fewer independent waves and more accumulator registers.

The CPU unpacks bytes independently using FP32 arithmetic and sums products in
double before storing FP32. Each variant must pass relative L2 < 0.001 over all
524,288 outputs. The control uses the same input generator and reference.

`wmma_us` times just the matrix kernel (including fused unpack if applicable).
`including_conversions_us` starts with resident FP32 activations and Q4_1
weights and ends with FP32 output. It includes activation packing and, for the
control, fresh weight expansion. Each measurement uses the median of nine HIP
event intervals after warmup; compilation, transfers and validation are excluded.
`inclusive_speedup` divides the fastest inclusive control time by the fastest
inclusive fused time. This is neither a comparison against indefinitely cached
expanded weights nor a model-level tokens/s measurement.

## One gfx1151 run

The best inclusive medians were 156.435 µs (`fused4`, 27.46 TFLOP/s) and
487.785 µs (`mm21`, 8.81 TFLOP/s), or **3.12×** with conversions. The best
kernel-only medians were much closer: 143.635 µs (`fused4`) versus 153.875 µs
(`mm41`). All three fused variants and five controls had relative L2
0.000274619 and maximum absolute error 0.00391150 against the CPU reference.
Device assembly for this build reported zero scratch and zero register spills.
