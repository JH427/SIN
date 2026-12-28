# Milestone 54 · Online attention for conventional Qwen3

The default remains [materialized scores](../src/batch.hpp). `wf_q_online(handle, 1)` selects the [online kernel](../src/online.hpp) for the batched forward path; `0` restores the default. Set it on an empty handle before graph capture. Rewind to zero before changing modes, then rebuild the prefix. The switch rejects a live prefix or captured graph. It does not change the legacy scalar step or hybrid decoder.

## What changes

A 256-thread block handles one query head at one position. Each of eight waves scans every eighth key, four keys per tile. The causal bound comes from the device position plus the row within the batch, not the final position of the batch. Tail lanes never fetch future K/V. The dot product keeps the baseline lane assignment and scale.

For each tile let `m'` be the larger of the previous maximum `m` and the largest new score. Multiply **both** the prior weighted-value vector and prior weight sum by `exp(m - m')`. Add new values weighted by `exp(score - m')` and add those weights to the sum. After the scan, rescale the eight wave states to the block maximum, sum them, then divide once. Empty waves contribute zero; the current token guarantees a nonempty block.

This removes context-sized score reads and writes from this kernel. It does **not** free the baseline scratch allocation, compress FP32 KV, share scans across sibling queries, or skip any history. It trades scratch traffic for more exponentials and a different FP32 summation order. Numerical equivalence and speed are empirical questions, not guarantees. See the [context budget](../experimental/research/memory.md).

## Forced-history probe

From the repository root with the rebuilt library and a conventional Qwen3 GGUF:

```sh
.venv/bin/python -m experimental.online "$QWEN" --rounds 5
```

The probe tokenizes the public memory, silicon and sparse research notes in that order and takes 2,048 IDs without cycling. It reports a SHA-256 of the packed token IDs. It runs the baseline first, then reconstructs the same history from zero with online attention on the same handle. Depth counts visible keys including the current token. Single-row checkpoints at 1,023, 1,024 and 1,025 straddle the baseline's local-to-global score transition. Depth 1 exercises empty waves; depth 2,048 reaches the last allocated slot. Width-32 calls also exercise causal prefill.

Each checkpoint rewinds to the start of its tile for one warmup and each measured repetition. `base_ms` and `online_ms` are median host wall times for the entire synchronous batch call including the output head and last-row full-logit transfer, excluding rewind and validation. `speedup` is baseline divided by online. The separate `*_fill_ms` totals cover only intervening headless calls, not complete prompt latency.

The probe checks finiteness and host/device argmax agreement, requires repeatable logits within each mode, and reports maximum absolute error, RMS error, changed logit count and greedy IDs across modes for every checkpoint's last row. Cross-mode drift is reported rather than treated as a process error. Any greedy mismatch rules out the exact lane. Even all matches on this single forced history do not establish free-running parity or a speed win: timings are blocked by mode and repeated on warm prefixes, not independent counterbalanced requests.
