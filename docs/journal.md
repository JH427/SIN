# Bounded Gated DeltaNet rollback · CPU probe

The [recurrent proposal](../experimental/research/recurrent.md) saves space even after charging for a second working state. **Partial acceptance costs extra replay time.** This is a synthetic component test, not checkpoint inference, NextN generation or a reason to enable speculation.

```sh
mkdir -p build/v6journal
TMPDIR="$PWD/build/v6journal" g++ -std=c++17 -O3 -march=native -ffp-contract=off \
  -Wall -Wextra -Werror hybrid/test_journal.cpp -o build/v6journal/test
build/v6journal/test
build/v6journal/test --bench   # allow ~2 GiB free
```

## Transaction boundary

`hybrid/journal.hpp` takes projected FP32 inputs, independently per layer: one raw column `[Q,K,V]` (16 query/key groups, 32 or 48 value heads, width 128), log decay and beta. Four depthwise taps per channel `[layer,tap,channel]`, oldest first, precede SiLU and the [existing grouped recurrence](delta.md). The state contains the three preceding raw columns and the key-by-value matrices. Use trusted inputs in normal numerical range, one owner, no concurrent access.

- `step` outside a transaction advances committed state. `begin` opens a linear window of at most eight steps. Returned outputs are scratch. During scoring, `position()` and `row()` expose only the committed prefix.
- `commit(k)` consumes the first k **inputs**, including a matched EOS but not an unconsumed correction or bonus. A tree node ID is not a depth except on a chain numbered in order. All accepted swaps in the working buffer; `cancel()` or zero keeps the original. `reset()` starts another request. Invalid depths, nested trials, context exhaustion and malformed inputs fail before mutation.
- Mode 0 journals each raw column, controls, normalized grouped K and activated V. Partial commit shifts in the raw columns and runs only the accepted matrix updates, without Q readout or inversion. Mode 1 copies complete states before each step and selects by swap. Mode 2 retains only raw columns and controls and reruns the entire convolution and recurrence including readout, **not** model projections or full token inference.
- `Row` carries small synthetic target KV, predictor KV and hidden vectors, with one row per consumed input at a common cursor. Rejected rows are inaccessible and overwritten on reuse, not securely erased. This exercises append-only position handling, not real attention, differently shifted predictor caches or logits.

Both shapes passed bytewise differential checks on two layers against full snapshots, recomputation and a serial stream that never sees rejected inputs. Tests cover keep depths 0–8, all trial outputs, committed convolution and matrix bytes, visible rows, the next divergent step, matched EOS via the branch verifier, cancellation, reset, bounds and chunk lengths 1/2/3/4/7/8/31/32/33. All paths share FP32 arithmetic; an additional delayed impulse checks convolution and the first write analytically. These tests isolate rollback correctness, not the trained model's layout.

## Allocated bytes and latency

Measured `vector<float>::capacity()` × 4 for all allocated recurrent states and pending records at the full observed layer counts. Counts exclude common taps, mock rows, input fixtures, output/scratch, allocator metadata and process overhead; not RSS. Snapshots hold nine states, the other modes two. The journal alone is 13.18 / 27.14 MiB for eight positions.

| Layers × heads | Mode | State bytes | Pending bytes |
|---|---|---:|---:|
|30 × 32|snapshots|592,773,120|0|
|30 × 32|journal|131,727,360|13,824,000|
|30 × 32|recompute|131,727,360|7,925,760|
|48 × 48|snapshots|1,412,038,656|0|
|48 × 48|journal|313,786,368|28,459,008|
|48 × 48|recompute|313,786,368|15,876,096|

Ryzen AI MAX+ 395, GCC 16.2, single CPU thread, synthetic seeded projections. One untimed warmup then five repetitions per cell, medians in ms. **Tail / whole** = commit plus next step / begin plus eight trial steps plus that tail. Reset, allocation and one prefix step excluded. Keep depths forced, not empirical acceptance.

| Layers × heads | Mode | Keep 1 | Keep 4 | Keep 8 |
|---|---|---:|---:|---:|
|30 × 32|snapshots|4.9 / 67.0|4.4 / 65.2|4.4 / 57.3|
|30 × 32|journal|9.5 / 57.9|20.4 / 68.7|4.9 / 50.0|
|30 × 32|recompute|9.7 / 52.8|26.1 / 74.2|5.5 / 52.0|
|48 × 48|snapshots|12.6 / 187.7|22.6 / 285.2|22.0 / 291.3|
|48 × 48|journal|35.0 / 231.6|70.4 / 270.9|22.9 / 219.3|
|48 × 48|recompute|43.6 / 237.1|106.7 / 302.4|22.9 / 212.9|

Unpinned, sequential mode order and substantial host variability: an earlier run at 48 heads, keep 4 measured 138.0 / 120.8 ms **whole** for snapshots / journal. Do not rank throughput from these runs. Snapshot selection avoids replay; the journal avoids repeated state copies during scoring. Recomputing from raw columns takes even less space here. Measure complete paired model calls and next logits before selecting a strategy.
