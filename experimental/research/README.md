# Before Phase VI · Evidence review

**Reviewed 28 December 2026 · SIN-SH · one Radeon 8060S · one active request**

Which change is most likely to reduce the time to a correct answer on Strix Halo? The practical starting point is **not a bigger draft model**. SIN has a promising fused projection at the wrong batch shape, substantial expert overlap with a nontrivial dispatch cost, and a hybrid predictor that cannot yet be scored end to end. These require different controls.

This review precedes new Phase VI implementation. It synthesizes upstream code, papers, published measurements and SIN's existing probes. It adds calculations, not new GPU performance results. Sources were checked at the linked revisions where possible; mutable vendor pages and papers may change. The literature search targeted mechanisms with a plausible batch-one implementation, not every recent paper. External measurements below were not rerun here.

## Five investigations

| Investigation | Result that changes the plan | First test that could disprove it |
|---|---|---|
| [01 · Expert routing](sparse.md) | A four-position Coder tile represents 1.89–2.06 ordinary weight passes even under ideal within-tile reuse on the cycled inputs. | Compare first-occurrence scan, stable groups and plain dispatch on real rejected paths. |
| [02 · Draft economics](predict.md) | A block drafter can pay its entire proposal cost before a confidence cutoff. Predict both startup and accepted prefix length. | Separate the source index from the policy in a held-out factorial test. |
| [03 · Context and reuse](memory.md) | At 16K, one full Coder KV scan is 3 GiB. Independent query-head scans request up to 24 GiB before cache effects. | Vary sibling query grouping before changing precision. |
| [04 · Hybrid rollback](recurrent.md) | A 35B-A3B eight-position pending-input journal could need 13.18 MiB versus 439.69 MiB for seven extra snapshots. | Compare replay plus the **next** step against full snapshots; a space saving can lose on time. |
| [05 · Silicon and precision](silicon.md) | The 128-position lab winner reuses weights over 64 positions. Production admits 32. | Test actual 16/32-row projections against packed HIP, not fresh FP16 expansion. |

## Who to compare against

1. **Lock the mainstream control.** [llama.cpp `fd36a77`](https://github.com/ggml-org/llama.cpp/tree/fd36a77cf9f29abaabf0ab43dbd0667110077e15) is the inspected December 27 revision, not a claim that it is fastest. Build RADV Vulkan and HIP separately from that revision. Record driver, compiler, offload verification, model hash, context, KV types, prompt IDs, CPU affinity and package limits. Freeze per-model tuning on development prompts; compare against the best eligible configuration, not the weakest default. Keep different stack versions in separate rows. [Strix Halo toolboxes](https://github.com/kyuz0/amd-strix-halo-toolboxes/tree/135410b4554058d754c829acb324b2bf405cdcf6) are a useful inventory, not a reason to change host drivers.
2. **Do not compare unmatched speculation.** Test ordinary, n-gram, the same compatible small draft and any verified target-specific method. [Current options](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/server/README.md#L279-L304) include `--spec-type` and `--spec-draft-n-max`; old `--draft-max` is removed at this pin. Verify actual accepted tokens. Synthetic acceptance is invalid for correctness or throughput claims. Test each engine's speculation against its **own** serial output; separately report cross-engine differences on identical forced histories.
3. **Match the cache boundary.** The [server](https://github.com/ggml-org/llama.cpp/blob/fd36a77cf9f29abaabf0ab43dbd0667110077e15/tools/server/README.md#L652-L654) supports raw IDs and prompt caching. For fresh requests disable reuse explicitly (`--no-cache-prompt --cache-ram 0`, `cache_prompt:false`), use one slot and request `return_tokens:true`. Verify uncached prefill counts. Isolate persistent n-gram history too. In the warm-session suite allow both sides equal cache budgets, include priming and measure client wall time. Never compare a direct call to HTTP or convert aggregate concurrency into single-user speed.
4. **Add same-hardware challengers.** [hipEngine's external replication](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/docs/campaigns/QWEN38-STRIX-HALO-EXTERNAL-SURVEY.md) separates identical Q4_K_M from alternate checkpoints. Its [current performance table](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/README.md#L128-L135) explicitly uses different workloads for ordinary and MTP columns; don't divide them. [Gufo](https://github.com/gufo-org/gufo/blob/761e355807f70606b0c7d498ce937e42b93384a9/docs/benchmarks.md) distinguishes 2,048-token prefill, 128-token decode, depth and concurrency. [Halogen 0.20.7](https://github.com/peonist-ai/halogen-flash-server/blob/8c6f390dff666060dea030ce918382da26467296/README.md#L16-L46) reports 100 tokens/s writing code versus 70 for prose on Flash-Next, and 19 seconds for a cold 34K first turn versus 2.1 seconds for a warm agent turn. Different model and checkpoint, but compelling reasons to separate workload and cache state. None is a matched SIN score.

## Proposed order of work

**First:** freeze the controls, label naturally terminated versus fixed-work runs, measure projection and attention time by depth, collect non-cycled MoE routes. Benchmark real 32-row dense prefill and independent route grouping. No kernel enters production from a microbenchmark alone.

**In parallel on the correctness side:** validate hybrid tensor binding and serial layer outputs before optimizing recurrence. Only then test the journal, one-token NextN and deeper verification. In the conventional engine, test a width-zero predictor and exact KV sharing before any lossy compression.

**Defer:** trained drafters without an exact checkpoint match, model-specific learned eviction, NPU scheduling without a working runtime, and long-context claims outside the current 16,384 ceiling. For example, [DMS](https://github.com/shisa-ai/hipEngine/blob/59a09bf8d1f8b121203b0ef7f4a709e50b864dea/docs/reference/DMS-ANALYSIS.md) needs a learned per-head policy tied to an artifact, not a generic cache flag.

Use the [predeclared evaluation gates](../RESEARCH.md): at least 30 independent prompts per cohort, five warmed timed pairs, paired confidence intervals, ≥5% median wall-time improvement, and no greedy mismatch in the exact lane. Keep underpowered results inconclusive. Publish failures alongside successes. A faster response only counts if it still completes the job.
