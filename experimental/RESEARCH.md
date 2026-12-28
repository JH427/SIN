# Phase VI · SIN Experimental

Read the [pre-Phase VI evidence review](research/README.md) for the updated literature, quantitative estimates and comparison protocol.

**Research plan, not benchmark results or a support matrix.** The question for SIN-SH is how to reduce time to a *correct, complete response* on one Radeon 8060S. The first experiment should be a decision **not** to speculate when the target is already cheap. The second should measure how much expert work the verifier actually shares. Neither requires training a model.

The links below distinguish three kinds of evidence: repository measurements, primary sources describing mechanisms elsewhere, and proposed SIN experiments. All thresholds are proposed decision rules, not published performance figures. Passing a gate earns a larger replication, not a default change.

## Why start here?

A draft model can be profitable on a dense target but a net loss on a sparse one. Both can accept proposals. Acceptance alone cannot tell us how much extra expert traffic the verifier caused.

The [local bandwidth calibration](../src/bandwidth.hip) found less aggregate useful read throughput with concurrent CPU and GPU streams than with the GPU alone. That argues for testing CPU *decisions* before CPU *weight streaming*. It does not rule out overlap on a compute-bound layer. AMD's [architecture table](https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html) identifies the 8060S as RDNA 3.5, `gfx1151`; the [HIP memory guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/unified_memory.html) distinguishes allocation and migration behavior. Shared physical memory is not a guarantee of equal access cost or universal managed-memory support.

## Measurement contract · P0

1. **Freeze before measuring.** Record revisions, build flags, ROCm/driver, device and wave mode, power policy, allocation strategy, free memory, artifact and tokenizer hashes, quantization, profile, context and stopping rules. Use redistributable or synthetic prompts; separate policy tuning from held-out evaluation by task and repository. Publish the manifest and raw paired trials, not private request traces.
2. **Separate the workloads.** Start with one resident sequence on Qwen3-8B Q4_1 and Qwen3-Coder-30B-A3B Q4_K_M. Include prose, code completion, repetitive edits and divergent follow-ups. Sweep 64/1,024/3,584 input tokens and 64/256 output caps in a 4,096 window. Report natural EOS separately from fixed-work teacher forcing. Never extrapolate a short run to a long one.
3. **Choose the control per question.** Rebuild the current ordinary fast path and the strongest applicable opt-in path on the same revision. Match residency for isolation; also compare against ordinary with optional allocations removed. Keep a pinned, fully offloaded llama.cpp Vulkan run on the same GGUF as external context, not a correctness oracle. Compare like timing boundaries: engine to engine or client to client, not direct HIP calls to HTTP.
4. **Pair and rotate.** Warm each path, then interleave at least five timed pairs per prompt, one GPU job at a time. Require at least 30 independent held-out prompts per reported cohort; collect at least 200 independent requests before gating on p95. Keep startup, compilation, priming and steady state separate; include priming in session totals. Record time to first token (TTFT), inter-token gaps including draft stalls, total wall time, emitted IDs, peak incremental memory and failures. Decode rate counts intervals after the first token, not proposed tokens.
5. **Decision rule.** For speed claims require ≥5% median paired wall-time reduction in the declared cohort and a 95% paired bootstrap interval excluding zero improvement. Resample prompts (whole sessions for reuse), not repeated calls. Reject a general policy if any protected cohort regresses >3% in median or >5% in p95 latency. Report insufficient samples as inconclusive. Specialized paths must declare their eligibility rule up front and measure fallback cost.

**Exact lane:** require zero greedy ID, stop or continuation mismatches against serial SIN on the full suite. Compare finite logits on identical forced histories, record maximum error and top-two margins, and investigate every changed winner. Test ties, context boundaries, cancellation and the *next* request after rollback. Passing finite tests is not proof of bitwise equivalence. **Approximate lane:** lossy state or changed precision gets separate quality gates and explicit opt-in, even if a short replay matches.

## P1 · Buy only profitable verification rounds

[Speculative decoding](https://arxiv.org/abs/2211.17192) describes preserving a target sampling distribution; [DISCO](https://arxiv.org/abs/2405.04304) studies variable lookahead. SIN's [controller](../qwen/ascend.py) and [HIP verifier](../src/qwen.hip) implement a narrower contract: verify `[last, proposals…]`, accept the longest agreeing prefix, then emit the target correction or bonus. The emitted successor is not yet committed as an input. No sampling guarantee follows from greedy agreement.

**Experiment.** Compare off, suffix lookup and compatible Qwen3-0.6B Q4_0 drafting at fixed widths 1–7 against a controller that can choose zero. For width `k` and matched prefix length `M`, estimate

```text
expected emitted tokens = 1 + sum over i=1..k of P(M >= i)
cost per emitted token  = mean(draft + verify + reconcile + scheduling time)
                          / expected emitted tokens
```

Use actual emissions at EOS and budget boundaries. Estimate survival by position, model, context bucket and proposal source on development prompts. Include draft catch-up after skipped rounds. Default to ordinary when uncertain. Log the timing components without double-counting synchronization; check their sum against uninstrumented wall time. Force rejection at every position, full matches and empty proposals. **Gate:** exact lane and speed rule against the better of ordinary and the development-selected fixed strategy on held-out data. If Coder only breaks even by disabling drafting, report avoided loss, not acceleration.

### P1 · Explain the MoE penalty before changing routing

[MoE-Infinity](https://arxiv.org/abs/2401.14361) uses activation traces for expert caching and prefetching. SIN's resident case asks a different question: can several positions use the same weights in one dispatch? For each layer record selected expert counts, distinct experts in the tile, occupancy per expert and routing time. Compare the sum of selected weight bytes to the union of those bytes; the difference is an *upper bound on logical reuse*, not observed DRAM traffic.

Replay identical routes through ordinary split matrices, [paired rows](../src/paired.hpp) and a stable expert-grouped tile with scatter back to token order. Separate one-token decode, verification and prefill. Charge grouping, padding and scratch. Preserve [router tie order](../src/batch.hpp), weights and reduction order; never drop a token. **Gate:** identical routed IDs, exact lane, speed rule including dispatch overhead and no second full expert bank. Stop if the measured group/sort cost exceeds the best plausible saved projection time. Test CPU offload only as a separate capacity experiment against GPU-only and concurrent-stream controls.

## P2 · Spend less bandwidth on context

### Exact attention first

[FlashAttention](https://arxiv.org/abs/2205.14135) motivates IO-aware tiling; [FlashInfer](https://arxiv.org/abs/2501.01005) separates attention layouts and scheduling. Neither establishes an AMD kernel speedup. [SIN attention](../src/batch.hpp) switches from local scores to scratch above 1,024 positions. Compare it to tiled online softmax with FP32 accumulators, then separately add KV reuse across query heads. Probe 1,023/1,024/1,025 and near capacity, one token versus verifier tiles. Track scratch, spills, launches and elapsed time. Recalibrate counters against known reads; do not reinterpret the failed `FETCH_SIZE` calibration as DRAM bytes. **Gate:** exact lane, eliminate context-sized score scratch and pass the long-context speed rule without short-context regression.

### Lossy KV is a different product decision

[KIVI](https://arxiv.org/abs/2402.02750) motivates per-channel keys and per-token values; [TurboQuant](https://arxiv.org/abs/2504.19874) studies rotated vector quantization and inner-product distortion. Test FP32 reference, FP16 storage, simple symmetric INT8, then asymmetric low-bit groups and a separate rotation ablation. Hold weights and attention implementation fixed. Include scales, padding, uncompressed recent tokens, rotation and dequantization. Compare allocated bytes against the FP32 payload `2 × attention layers × positions × KV heads × head dimension × 4`. Test partial groups and rollback across a group boundary: a rejected token must never influence a committed scale.

**Capacity gate:** at least 2× lower total KV allocation than FP32 at equal context, ≤1% relative perplexity increase on held-out text and code separately, ≤1 percentage point absolute loss on planted retrieval and deterministic code-test pass rate, and ≤5% p95 latency regression. Require confidence bounds within quality tolerances; report ID divergence even when accepted. A capacity win is not a speed claim.

### Prefix reuse under a fixed byte cap

[SGLang's RadixAttention](https://arxiv.org/abs/2312.07104) motivates branching reuse; [PagedAttention](https://arxiv.org/abs/2309.06180) motivates block allocation. Test reset, current one-slot longest common prefix, bounded whole-prefix LRU and a copy-on-write block tree at equal memory ceilings. Replay append-only, alternating branches, edits near the root, unique prompts and eviction pressure. Scope to one trusted session; key by model/tokenizer/profile, position semantics and cache format, verify token IDs, publish committed state only and recompute the last prompt token. Test forced hash collisions, stale handles, eviction during cancellation and explicit reset.

**Gate:** exact lane, no cross-session hit or budget overrun, ≥15% lower median warm TTFT versus one slot on branching traces, and session-level speed rule including misses and priming. Count reused *tokens*, not just requests with a hit.

## P3 · Hybrid recurrence before native multi-token prediction

The [Gated DeltaNet paper](https://arxiv.org/abs/2412.06464) combines gating with delta updates. The [Qwen3.5-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) and [pinned configuration](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/raw/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) describe ten repetitions of three linear-attention layers and one full-attention layer, MoE and an MTP layer. This is an architecture target, not evidence of a compatible SIN checkpoint.

1. **Build a text-only oracle first.** Verify exact artifact tensors and conventions against a pinned independent implementation. Check convolution history, recurrent matrices, gated attention, partial rotary positions, shared and routed experts layer by layer. Compare scalar stepping with chunked prefill across every boundary. Refuse unknown layouts rather than substituting Qwen3 operations.
2. **Make rewind transactional.** Decrementing a KV cursor cannot undo a recurrent update. Compare full state snapshots with checkpoint-plus-replay of committed tokens. Include convolution buffers, positions and ordinary KV in one transaction. Force rejection at each depth and resume from branched prefixes. **Gate:** restored state matches clean serial replay under the same arithmetic, identical subsequent greedy IDs, bounded snapshot memory and measured restore cost before enabling speculation.
3. **Compare proposal costs, not brand names.** [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/README.md) documents MTP weights for speculation. [EAGLE-3](https://arxiv.org/abs/2503.01840) uses multi-layer features for token prediction; [DFlash](https://arxiv.org/abs/2602.06036) conditions a parallel block drafter on target features. These require compatible trained components, not interchangeable flags. Check tensor presence, provenance, license, vocabulary and feature alignment before benchmarking. Start with one native MTP proposal; compare ordinary, lookup and compatible external drafting on the **same hybrid target**. Charge feature capture, extra head projections, state snapshots and rejected work. **Gate:** P1 criteria including rollback; defer learned alternatives without matched weights.

## What to publish

For each experiment publish one decision (advance, narrow, stop or inconclusive), the frozen hypothesis and control, workload manifest, raw timings and correctness failures, memory accounting, uncertainty and reproduction instructions. Keep negative results. A faster kernel, a smaller allocation and a faster complete response are three different findings.
