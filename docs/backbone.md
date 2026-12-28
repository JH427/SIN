# Qwen3.6-35B-A3B · CPU recurrent block probe

From the repository root, with GCC supporting `_Float16` on little-endian x86-64:

```sh
mkdir -p build/v6hybrid
g++ -std=c++17 -O3 -fPIC -shared hybrid/backbone.cpp -o build/v6hybrid/backbone.so
.venv/bin/python -B -m hybrid.test_backbone
.venv/bin/python -B -m hybrid.test_backbone "$HYBRID"
.venv/bin/python -B -m hybrid.backbone "$HYBRID" 1 2 3 4 5
```

Set `HYBRID` to one trusted, immutable local GGUF. Optional `-fopenmp` enables ten CPU workers for projections of at least 512 rows. No HIP, GPU, tokenizer, download or other inference runtime is used here. The last command feeds raw embedding IDs through **block zero only**, reporting selected experts and the L2 norm after both residuals. It does not predict tokens.

## What is bound

`Backbone` reuses the [structural inspection](hybrid.md) checks, verifies the 40-block MoE schedule, geometry and encoding set, then privately maps the file. The optional NextN suffix is bound separately as block 40, never included in recurrent execution. `read(name, index=i)` decodes one row. `read(name, x, index=i)` projects an FP32 array through matrix (or expert) `i`. C++ decodes rows as FP32, accumulates dot products in double and returns FP32. Use one owner and keep the context open throughout execution. Do not reuse a mixer after an exception during a step.

Observed tensor counts across the two files tested, including any suffix:

| GGUF | F32 | BF16 | Q8_0 | Q4_K | Q5_K | Q6_K |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q4_K_XL with MTP | 368 | 2 | 260 | 80 | 40 | 3 |
| Q4_K_M without MTP | 301 | 0 | 0 | 371 | 0 | 61 |

All six have row decoders. The convolution requires F32 taps. Filename quantization alone does not describe the graph: for example the XL embedding and recurrent QKV projections are Q8_0. Other encodings, including F16, are out of scope even if recognized by the structural inspector.

## GGUF order versus recurrence order

`Mixer.inputs(x)` is non-mutating. It returns the new 8,192-element raw projected column, `(q,k,v,g,beta)` for [delta.Reference](delta.md), and the untouched output gate projection. The four depthwise taps multiply columns from oldest through current with zero left padding. SiLU precedes the Q/K/V split. Log decay is `ssm_a * softplus(alpha + dt_bias)` (the file already stores negative A); beta uses sigmoid.

At the [pinned graph](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/qwen35moe.cpp#L478-L530), Q/K use [RMSNorm with epsilon divided by width followed by inverse square-root width](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/models.h#L14-L18), equivalent to division by `sqrt(sum(x²)+eps)`. The [CPU kernel](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/ggml/src/ggml-cpu/ops.cpp#L11412-L11418) maps value head `h` to Q/K head `h % 16`. SIN's isolated recurrence instead uses `i // 2`. Gather V, decay and beta into order `0,16,1,17,…,15,31`; leave Q/K unchanged. Keep recurrent state in this paired order. Scatter per-head RMS-normalized results back to GGUF order for `SiLU(z)` and the output projection. Do **not** reorder convolution history. After the first residual, `Block.moe` combines renormalized top-eight routed SwiGLU experts with an independently sigmoid-gated shared expert and the second residual.

## Validation boundary

The weight-free test checks hand-packed rows, order and tap direction. Both files passed the optional five-token test: seven selected dots per token recomputed in Python from decoded rows, convolution recomputed by lag including the first history eviction, and the complete first pre-MoE residual checked to absolute error below `2e-6`. That check uses the zero-state closed form `beta * V * dot(unit(Q),unit(K))/sqrt(128)` in original GGUF order with direct modulo indexing, bypassing the recurrence loop and permutation. It shares decoded weights and the output projection. Later recurrence states and MoE results have smoke checks, not independent numerical certification. The pinned source was inspected, not run as a differential oracle; agreement with an external full decoder remains a separate test.
