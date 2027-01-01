# WARP · Strix Halo inference research

**Development branch, not a release.** Optimize verified output per second of complete request time. A target pass is not a fixed unit of work: extra candidates can activate more experts, spend more memory and make the next check slower. Track accepted IDs per check alongside actual latency. Never count proposed IDs as generated output.

[IGNITION measurements and FRACTAL replay](results/README.md) · [Research transfer notes](LEADS.md) · [Promotion rules](../RESEARCH.md) · [Stable engine](../../README.md)

## New experiments
- [RULER III](mutation/README.md): `make warp-wide`, `--arm mutation --check`. Verify inferred substitutions on pinned Python and C++ excerpts. [FUSION](fusion/README.md): count eliminated launches separately from full-time savings.
- [RULER II](structure/README.md): `make warp-wide`, `--arm structure --check`. Copy known spans and verify them, including interrupted patterns. [VECTOR II](vector2/README.md): singleton down projections, profiler calibration and whole-call results.
- [RULER](ruler/README.md): `make warp-wide`, `--arm ruler --check`. Verify arithmetic continuations in blocks without trusting the proposal. Synthetic patterns only.
- [VELOCITY](velocity/README.md): IQ4 lookup, routed reductions and shape-aware Q8 dispatch. [SPEC III](spec3/README.md): why higher acceptance on irregular text did not translate into faster calls.
- [CASCADE Wide qualification and SURGE](qualify/README.md): `make warp-wide`, opt-in `--arm wide`, 16K rejected-path checks, paired timing evidence and a separate partial-tile screen.
- [EVOLVE KERNEL](kernel/README.md): a bounded Q8 launch search. [FRACTAL II GPU](stack/README.md): exact recurrent replay costs more time despite lower storage.

- [CASCADE and JET II](cascade/README.md): measure verification widths before changing Q8 dispatch. Inspect actual wave permutations and register use; time narrow verification and wide prompt processing separately.
- [EVOLVE 0](evolve/README.md): an integer-only, two-generation policy search with serial checking and an independent final split. Development winners lost on evaluation. No agent access to production or automatic policy changes.

## Try the first build

Use a configured `main` checkout on gfx1151, the project Python environment and a local standard SHNF v2 Qwen4-35B-A3B image with the external Q4_K predictor bundled. No downloads, training, retuning or model conversion are part of this experiment.

```sh
make ignition
export SIN_STAGED_LOAD=1
python -m experimental.warp "$FOUR_IMAGE" 'def fibonacci(n):' -n 128 --check
```

This is a raw completion, not a chat template. `--check` first generates the same request with serial Quad and fails on any greedy ID difference. JSON includes text, IDs, proposal statistics and the experimental call's timings; serial checking and loading are outside the timers. Normal stop IDs apply. Choose `--arm quad`, `jet`, `elastic` or `ignition`. The lab runner loads all four libraries with **one** set of weights and **two** verification workspaces, even for one arm. It deliberately does not modify `sin chat`, serving, installed SHNF images or tuned profiles. Omit these experiments entirely to stay on the existing path.

## Build order and decisions

The eight names describe work streams, not eight promised releases. The first two can run now. GHOST and FRACTAL can be developed independently using the existing predictor as a control. CRUCIBLE and TITAN must be evaluated together: a storage layout without a fast consumer is not a speedup. FORGELINK can be tested on synthetic edits without changing a user's editor or launcher.

| Work stream | Deliverable | Decision before moving on |
|---|---|---|
| 1 · IGNITION | **Built:** Jet × Elastic factorial comparison, raw completion runner and serial checks. | Identify where the combination beats *both* components. Replicate against a locked policy and a pinned external control before promotion. |
| 2 · VECTOR | **Built:** Jet and the [SIEVE output-head screen](sieve_results/README.md) for 1–6 rows. [VECTOR small unions](crucible_results/README.md) specialize the 2–6 row expert schedule and pair down-projection outputs. | Include scheduling, partial jobs, correction and output head. Keep FP32 reduction order on the exact path. |
| 3 · GHOST | [Training-free feature retrieval](ghost_results/README.md) lost to NextN even with perfect selection among the available copy spans. [FORGELINK](forgelink/README.md) measures a caller-selected repository checkpoint on synthetic edits. [TITAN II](titan2/README.md) checks expert ordering as well as winners. [Live GPU screen](live/README.md) evaluates actual NextN proposals and Q8 gathering. [Dynamic pool screen](pool/README.md) measures causal coverage, not throughput. [Learned four-offset pilot](learned/README.md) fits an ephemeral head on synthetic data; no shipped checkpoint. | [Same-decision replay diagnostic](gpu/README.md#ghost--what-is-a-faster-draft-worth) measures the cost of today’s proposals. Require better verified IDs/ms after feature extraction and catch-up. No private requests or model weights in git; review data rights, space and compute before training. |
| 4 · FRACTAL | **Built:** a two-path replay reference. Compared first-position and weakest-margin forks at matched roots. [GPU target batches](gpu/README.md) now handle a tree through 2,048 positions. Both tested branch policies missed the speed gate. [FRACTAL II](stack/README.md) models layer-local state reuse with explicit commit replay. | At fixed roots, extra accepted IDs must repay extra projection and state cost. Compare siblings, stops, correction and the next request to serial. Reject unprofitable trees. |
| 5 · CRUCIBLE | [SIEVE](sieve_results/README.md) tests a transient, lane-major 4-bit search matrix. [CRUCIBLE](crucible_results/README.md) tests reversible Q8 pairs and a separate lossy six-bit representation on the full Qwen4 target vocabulary. [CRUCIBLE II](format2/README.md) tests reversible sparse sign repair; all sampled head pairs preferred raw storage. No persistent v3 format. | Compare to v2 including load and allocation. Lossless requires inverse byte recovery. A changed target is a separately labeled, opt-in quality experiment. No silent migration. |
| 6 · TITAN | [TITAN III](titan3/README.md) audits linear recurrence and Q8 panel reuse against Jet. [Qwen4 integer matrix lab](titan_results/README.md): signed dot and WMMA paths with 200 native Q8 copies. Wide prompt wins, but greedy drift blocks promotion. Next: extended 27B corrected-WMMA quality tests on independent code and multilingual generations. | Test divergence, distribution shift and completed tasks. Compare fresh 4K/8K/16K requests with equivalent context and timing boundaries. Approximate WMMA is not an exact fallback. |
| 7 · FORGELINK | [Hybrid chat checkpoints](../../docs/forgelink.md) retain both system and task state. Compare full-file generation, constrained patches and source-aligned proposals on isolated Horizon Code tasks. | Measure elapsed time through patch application and tests, not just emitted IDs/s. Scope reuse to the authorized repository and session; invalidate changed content. |
| 8 · WARP | Package only the winners into an explicit runtime policy, with resource limits, older image compatibility and an authoritative fallback. | Clean build, rollback, cancellation, HTTP, quality, independent competitor and sustained-load gates before considering a release. |

### The branch boundary

A child may see the immutable prefix and its ancestors, never its siblings. Its position is **depth**, not the flattened candidate index. A production verifier needs separate parent-addressed Gated DeltaNet state, causal convolution and PLE history, target and predictor KV, and QSA pooled keys. The last emitted correction/bonus is still a live input. Publishing rejected state or advancing the cursor by the number of candidates instead of consumed inputs is a correctness failure.

The first replay reference restores a checkpoint and recomputes the live row for each sibling, then restores and replays just the winning inputs. It is intentionally expensive. The [separate GPU experiment](gpu/README.md) uses parent-indexed rows instead, with no long-context index support. There is no trained GHOST checkpoint yet.

### Evidence required

- **Exact:** compare IDs and stops to serial SIN; compare forced logits on identical histories. Test rollback, cancellation, cache publication, branch order, long contexts and a clean next request. Approximate proposals still face full target verification.
- **Changed precision:** report it separately. Freeze per-cohort quality tolerances before testing; never label an approximate target lossless because a few outputs agree.
- **Speed:** at least 30 independent prompts per cohort, five warmed paired trials, ≥5% median paired full-call reduction and a prompt-resampled 95% interval excluding zero. Protect other cohorts and measure fallback overhead. Use ≥200 independent requests before gating on p95. The small development studies below those thresholds are screening evidence only.
- **Competition:** lock model, quantization, context, power settings, stopping rules and timing boundaries. Separate startup, uncached prompt, reused prompt, decode and task completion. Serialize GPU jobs. No leaderboard claim from internal controls.

The planning targets are 160 IDs/s for general Qwen4-35B, 175 for Qwen3.6-35B and 45 for dense 27B, 1,500 input IDs/s on fresh 35B prompts, and half the elapsed time for completed coding tasks. These are goals, not measured rates or feasibility guarantees. The CPU and GPU share bandwidth; no projected benefit depends on simultaneous streaming or a working NPU.
