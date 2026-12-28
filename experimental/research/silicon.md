# 05 · The right kernel for the real tile

**Recommendation:** make the first comparison a 32-position attention-query projection against the existing packed HIP path. Do not integrate the current 128-token winner unchanged. Keep XDNA off the decode critical path until its whole round trip wins.

## The missing control

AMD's [device table](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) identifies the 8060S as 40 CU, RDNA 3.5, gfx1151, supporting wave32 and wave64. [GPUOpen's RDNA WMMA guide](https://gpuopen.com/learn/wmma_on_rdna3/) explains why wave size is not merely a launch parameter: on RDNA 3, lanes 0–15 and 16–31 replicate A and B fragments in wave32. Changing the compiler wave mode without changing the mapping is not a valid performance test. SIN requires wave32 for its current implementation.

[The lab result](../../docs/fused.md) is 156.435 µs fused vs 487.785 µs with fresh weight expansion. The best **matrix-only** medians are 143.635 and 153.875 µs, a ratio of **1.071**, not 3.12. These are separately selected winners, not a decomposition of one trace. The fused result avoids an extra 32 MiB per 4,096² projection but still packs activations. The [current inference baseline](../../src/qwen.hip) already consumes compressed weights without full expansion. Its time is the missing denominator.

There is a second mismatch. [The lab](../../src/fused.hip) fixes `M=128`; the winning `fused4` reuses one weight fragment over 64 positions. [The engine](../../src/batch.hpp) admits **32** prompt positions and at most **eight** verifier positions. A half-empty 64-row tile or repetition of a synthetic activation to reach 128 is not an integration result. Nor can one join consecutive calls across transformer layers without respecting causal dependencies and sizing activation, score and routing buffers.

### The dispatch study

| Eligible rows | Candidate | Failure that matters |
|---|---|---|
| 1–8 | Existing packed GEMV / small tile | No speculative launch of mostly empty WMMA tiles |
| 9–15 | Packed tail vs masked 16 | Padding and bounds checks exceed saved reads |
| 16, 17, 31, 32 | One or two 16-row fragments, guarded tails | Packing and reduced wave count erase the gain |
| 64, 128 | Isolated sensitivity only | Larger global batch requires independent memory and latency study |

Start with real layer activations. Qwen3-8B Q4_1 has square 4,096² Q/O, 1,024 × 4,096 K/V and rectangular 12,288 × 4,096 gate/up projections. Pack the shared normalized input once for Q/K/V only if it remains identical; compute one-use and amortized pack costs. The matrix head and attention KV writes are separate. Check each shape's registers, scratch, resident waves, LDS and global traffic **with the exact compiler used**. Time first use, steady operation, then complete prefill. A 2× kernel on 10% of request time can save at most 5% of the request before overhead. FP16 unpack changes arithmetic; require an independent numerical gate and full-model replay.

## Quantization is a separate intervention

[hipEngine's exact-artifact evaluation](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/benchmarks/quant/README.md) labels both PARO W4 and ROCmFP4 STRIX_LEAN quality trades against Q4_K_M on Qwen3.6-35B-A3B, using a BF16 fixture at 90 full-vocabulary positions. That small test is not a universal ranking. It illustrates why reshaping bytes losslessly, changing activation precision and requantizing weights need three experiments. [SHNF](../../docs/shnf.md) belongs in the first; WMMA rounding in the second. Do not quietly substitute a four-bit file with a different distribution in the third.

## XDNA 2 and shared memory

AMD's [Linux XDNA driver and XRT instructions](https://github.com/amd/xdna-driver/blob/cb40f9a565745af47e7022205b6a4aa409a0834a/README.md) distinguish the kernel driver, firmware and XRT plugin. Enumeration does not establish a working inference graph. Gate on a usable accelerator node, matching firmware/runtime, a supported compiled operator set and successful repeated execution. Do not change machine configuration as part of an inference benchmark.

First candidate: asynchronous classification or retrieval for a future turn with a CPU control. Second: a compatible small proposer, **only** with the same tokenization and GPU target verification. Measure compilation, warm submit, buffer conversion, completion fence, model state, catch-up after rejection, and the slowdown inflicted on the target. Compare GPU alone, CPU planning plus GPU, and NPU plus GPU at the same package policy. [AMD's HIP memory model](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/unified_memory.html) does not guarantee cross-runtime zero-copy. Shared LPDDR is a common budget, not three independent bandwidths. If offload saves less time than it adds or requires unsupported fallback operators, stop.
