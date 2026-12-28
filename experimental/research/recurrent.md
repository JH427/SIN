# 04 · Hybrid execution and the cost of changing your mind

**Recommendation:** build a serial Qwen3.6-35B-A3B oracle first. Then compare full snapshots with a bounded journal of projected recurrence inputs. A successful branch verifier alone says nothing about NextN logits.

## Audit the dependency order

The [GGUF plans](../../docs/hybrid.md) show 30 recurrent and ten full-attention layers for 35B-A3B; the 27B variants have 48 and 16. Embedded NextN is a separate suffix, not a 41st or 65th backbone block. The [Qwen3.5 configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) explains the family, not the artifact. Bind what the inspected file actually contains. Reject unknown tensor encodings before allocation.

Use the [upstream MoE graph](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/qwen35moe.cpp) and [dense graph](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/qwen35.cpp) as independent execution references. Compare on identical token IDs and the same quantized artifact. Four common mistakes to catch before speed work:

1. In full attention, the doubled Q projection interleaves query and gate by head. Splitting one contiguous tensor into global halves gives legal shapes and wrong answers. Check Q/K norm, rotary dimensions, scale and sigmoid gating separately.
2. [Gated DeltaNet](https://arxiv.org/abs/2412.06464) mixes decay with a content-dependent delta update. Convolution precedes recurrence. Verify convolution taps, key normalization, value-head grouping, beta and decay convention, matrix orientation, output norm and gate. [SIN's existing probe](../../docs/delta.md) exercises the inner recurrence only. Its short synthetic errors cannot certify a trained checkpoint.
3. Preserve the shared expert and its independent gate alongside the eight routed experts in the MoE graph. Compare both branches before addition. Dense 27B is not the same dispatch with one expert.
4. In the [NextN graph](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/qwen35moe.cpp#L635-L773), separately normalized token embedding and target hidden state concatenate **embedding first**, then project. The predictor has attention, residuals, expert work and an output head with fallback tensors. Check the hidden-state tap and one-token shift against a forced sequence. A head name does not imply a cheap LM-head-only proposal.

## A smaller rollback candidate

A useful change upstream is [replay selection for QWEN35 and QWEN35MOE](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-context.cpp#L201-L216) when recurrent rollback is enabled. [State allocation](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/llama-memory-recurrent.cpp#L107-L141) and [graph construction](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/src/models/delta-net-base.cpp#L133-L142) retain a committed matrix and pending inputs, replaying the kept prefix on the next microbatch. This avoids algebraically inverting a lossy recurrent transition. It is a bounded recent-window mechanism, not arbitrary time travel.

Estimate the cost for SIN's two observed layouts. With `r` value heads, 16 key heads, width 128 and `L` recurrent layers, convolution channels `C = 4096 + 128r`. Retain one new convolution column, K, V and two scalar controls per value head: `4L × (C + 2048 + 128r + 2r)` bytes per pending position in FP32. Q is unnecessary to update state if outputs were already scored. Assume one transition per token, no padding or replication of grouped keys.

| Backbone | One committed state incl. convolution | Journal / position | Eight pending positions | Seven extra full snapshots |
|---|---:|---:|---:|---:|
| 35B MoE | 62.81 MiB | 1,728,000 B | 13.18 MiB | 439.69 MiB |
| 27B dense | 149.63 MiB | 3,557,376 B | 27.14 MiB | 1,047.38 MiB |

These are **incremental storage estimates** for a width-seven trial plus its input, not measured allocations. Both designs also require live state; exclude attention KV, NextN, workspaces, copies and runtime overhead. A second working matrix or a compiler-generated copy can matter more than the journal. Replaying accepted updates costs time, especially at high acceptance.

## Correctness ladder

Compare one-step CPU and HIP traces, then chunked prefill at lengths 1, 2, 3, 4, 7, 8, 31, 32, 33 and long continuations. Cross both convolution and layer-schedule boundaries. Force rejection at every depth, full acceptance, EOS, cancellation and a second request. Commit the **consumed** prefix, not the emitted bonus; restore target KV, convolution, recurrent matrix, predictor KV, position and hidden-state handoff together. Inspect the next logits, not merely the last accepted token. Compare snapshots, projected-input replay and full token recomputation at equal workloads. Keep snapshots if replay loses in full calls. Do not enable MTP until plain inference passes and the predictor plus transaction overhead beats the plain target.
