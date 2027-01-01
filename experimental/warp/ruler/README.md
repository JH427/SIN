# RULER · speculate from the sequence, not another model pass

**Opt-in Qwen4 experiment, not general acceleration.** If the input ends in nine consecutive lines like `frame 9 starts at byte 72`, the next number and byte offset may be predictable from arithmetic. Instead of paying the NextN predictor for every proposal, try a full block and let the normal target verify it. A model can decide to stop, break the pattern or change the format at any time. Only the target decides what appears in the output.

![Full-call savings and pilot controls](../../../assets/ruler.svg)

## Run it

Use the [WARP environment](../README.md), local Qwen4-35B-A3B SHNF v2 image with sidecar and 16K build. This is a raw completion, not a chat prompt. `--check` adds an independent serial run outside the reported engine timings.

```sh
make warp-wide
export SIN_STAGED_LOAD=1
.venv/bin/python -m experimental.warp "$FOUR_IMAGE" \
  "$(printf 'sensor[%s] = read();\n' {1..10})" --arm ruler -n 64 --check
```

`pattern` counts blocks, proposed IDs and accepted IDs from the rule alone. `checks`, `trials` and `hits` include fallback. No prefix reuse, new weights, training, output constraints or model-specific answer keys. This experiment requires a tokenizer with single decimal digit IDs. It is not available in the server.

## What gets verified

1. [Find a period](pattern.py) using at most 320 committed tokens. Collapse adjacent decimal digits into fields. Require three cycles of 3–80 items ending on matching literals, with at least two literals. Non-numeric IDs must agree exactly. Each unsigned field must have equal successive differences. Handle a partly emitted number, and infer leading zero padding only from equal-width observations.
2. [Propose up to 15 IDs](engine.py), bounded by the output budget and truncated at the first proposed stop. Maintain NextN history with the ordinary verified successor pass but skip its score on a rule block. Use stock Wide kernels, 16 banks, tile 128, Recall 8192 and fallback width/ramp 4. No model-written code runs.
3. The verifier consumes the last committed ID and the proposals. Emit the matching prefix plus the target's own correction, stop or bonus ID. Only the accepted trajectory advances the history and recurrent bank. A rejected rule prediction disables the rule for three checks. NextN can resume because its history was maintained. A larger block can activate more experts and costs more than a short check; the speedup is not the ratio of IDs per check.

## Evidence · Strix Halo, Radeon 8060S, HIP 7.2

[Plan](PLAN.md) and [30 fixed formats](trial.py) defined before the [pilot](pilot.jsonl). The policy advanced unchanged. Nine input rows per format, 96 greedy outputs per call, one warm pair then five alternating measured pairs. [All study rows](trial.jsonl) include losses and warmups. Full time starts inside the generation engine after loading and tokenization; includes prefill, scanning, draft, rejection and verifier work. Excludes display, serial controls and audit calls. Decode rate is total post-first intervals divided by summed post-first time, not a peak. The savings statistic is the median of the within-format median paired time savings. The interval resamples whole formats, not calls.

| 30 formats | Wide | RULER |
|---|---:|---:|
| Median full time over timed calls | 945.21 ms | 759.96 ms |
| Aggregate decode IDs/s | 145.75 | **198.73** |
| Verified IDs per check after first | 6.77 | 15.57 |
| Target checks across 150 measured calls/arm | 2,105 | 915 |
| Accepted / proposed, all mechanisms | 12,145 / 12,620 | 13,335 / 13,385 |

**18.12% paired full-call saving** [15.62%, 20.38%], 30/30 format wins, range 11.18–26.77%. Do not divide the two marginal medians to reconstruct the paired statistic. Of 13,325 rule drafts, 13,275 matched. Format 28 (`Device`, CRLF) rejected 10 of 84 per run, still saving 12.47%. All **360 calls / 34,560 IDs** including warmups matched fresh serial Quad. The seven-case pilot added 70 calls / 8,320 IDs. Across both, 111 stop checks (stop IDs chosen from reference positions 0, 9 and midpoint, first occurrence wins) and 37 fresh 24-ID continuations after appending 17 reference IDs also matched. These are forced stops and restarts, not cache restoration. Fixed-length runs disable stop handling; the CLI honors normal end IDs.

| Separate pilot | Wide → RULER decode IDs/s | Paired full saving |
|---|---:|---:|
| Indexed assignments | 167.32 → 197.96 | 11.86% |
| Signal declarations | 158.95 → 195.64 | 12.30% |
| Offset records | 143.05 → 196.51 | 18.00% |
| Countdown | 106.31 → 120.56 | 8.92% |
| Records then a question | 82.21 → 81.75 | −0.52% |
| Ordinary Python | 116.72 → 116.68 | −0.05% |
| Prose | 88.15 → 88.06 | −0.12% |

The final three pilot inputs never used the rule. There is no demonstrated improvement on them. The synthetic formats share a generator and favor the proposal mechanism. This does **not** establish speed on normal coding, tool use, prose, uncertain pattern boundaries, other engines or long contexts. No p95 eligibility or general release decision. See also [SPEC III](../spec3/README.md).

```sh
.venv/bin/python -m experimental.warp.ruler "$FOUR_IMAGE"
.venv/bin/python -m experimental.warp.ruler.trial "$FOUR_IMAGE"
.venv/bin/python -m unittest experimental.warp.ruler.test_engine
python3 -m experimental.warp.ruler.report
python3 -m experimental.warp.ruler.chart
```
