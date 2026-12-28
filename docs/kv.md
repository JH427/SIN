# 55 · What does a smaller KV payload cost in attention error?

This is an **offline, lossy experiment** for conventional Qwen3, not a cache setting. The GPU still stores FP32. For each sampled layer we take its actual committed K/V and final post-RoPE query from a single prefill, then change only K/V storage on the CPU. No reconstructed value is written back to the engine.

## Run from the repository root

```sh
mkdir -p build/vicache
TMPDIR="$PWD/build/vicache" g++ -std=c++17 -O3 -shared -fPIC experimental/kv.cpp -o build/vicache/kv.so
.venv/bin/python -B -m experimental.kv --self-test
```

The test is CPU-only. It checks packed sizes, an analytic two-position softmax with sibling query heads, constant and signed groups, nibble order, inverse rotation and rejection of nonfinite data. The real run below requires a fast-mode engine library exporting `wf_q_trace_q` and `wf_q_kv`, a supported GPU and a local GGUF:

```sh
SIN_Q_MODE=fast .venv/bin/python -B -m experimental.kv "$MODEL" --positions 512
```

Default layers are first, middle and last; override with e.g. `--layers 0 12 24`. Try 31/32/33 positions for prefill boundaries, then 1024/2048/4096 for depth. The driver tokenizes numbered synthetic switch cases line by line, truncates to the requested token count and asks for exactly one prediction. The predicted token is not consumed. JSONL contains the SHA-256 of the compact JSON token list, geometry and metrics, not raw activations. Record the model hash, runtime revision and profile separately.

## Storage comparison

[Host codecs](../experimental/kv.cpp) pack and decode separate K and V arrays. One row is one 128-component vector at one position and KV head. Integer groups are 32 adjacent channels, independently per row. All strides are multiples of 16 bytes; no tail groups, cross-token scales, retained FP32 window or rotation table. Dropping a suffix cannot change an earlier row's encoding.

| Codec | Bytes per row including metadata | FP32 / payload |
|---|---:|---:|
| fp32 | 512 | 1× |
| fp16 | 256 | 2× |
| int8 | 128 signed codes + 4 FP32 absmax/127 scales = 144 | 3.56× |
| affine4 | 64 packed code bytes + 4 FP32 minima and 4 FP32 range/15 scales = 96 | 5.33× |
| hadamard4 | same affine4 after normalized 128-point Walsh–Hadamard transform | 5.33× |

Integer codes round to nearest, ties away from zero. Constant affine groups store the minimum and zero codes. Rotation is undone after decoding, before the attention dot products. `layer_bytes` counts `2 × positions × KV heads × sizeof(row)`; `full_payload_bytes` extrapolates that geometry to all layers, **not** quality to unsampled layers. Neither is a memory measurement: no allocator overhead, scratch, trace buffers or host working copies are counted.

## Read the errors

The CPU oracle follows the [GQA mapping](../src/batch.hpp) with double accumulation, max-subtracted softmax of `QKᵀ/√128` over the complete prefix including the current position, and a weighted sum of V. Both reference and candidate use the same FP32 queries. FP32 round-trip must give zero error. This isolates storage distortion, not GPU reduction order.

- `k_rel_l2`, `v_rel_l2`: norm of reconstruction error divided by reference norm across the captured layer.
- `tv_mean`, `tv_max`: mean and worst across query heads of half the L1 distance between attention distributions. These isolate key distortion.
- `out_rel_l2`, `out_max_abs`: relative L2 across all concatenated head outputs and largest absolute component error before output projection. These include both K and V distortion.

A small error on this last query does not establish token agreement, perplexity, task quality or speed. Later queries and layers have not adapted to compressed state. Rotation and dequantization are performed here but not timed. A serving proposal still needs actual allocation, rollback and end-to-end tests under the [approximate capacity gate](../experimental/RESEARCH.md); see also the [context review](../experimental/research/memory.md).
