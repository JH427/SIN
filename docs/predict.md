# Milestone 53 · Predictive speculation (experimental)

`--predictive` opts into a request-local alternative to `--adaptive` and
implies adaptive mode. Without it, ordinary, fixed and adaptive behavior is
unchanged. Build the fast engine and scheduler as for adaptive mode. With
no neural draft, the policy still considers suffix lookup and any explicit
`--source FILE` entries. Example for a compatible draft:

```sh
.venv/bin/python -m qwen "$DENSE" 'Explain a ring buffer.' -n 64 \
  --predictive --draft "$SMALL" --draft-width 3
```

Python: `engine.accelerate(draft=small, width=3, predictive=True, sources=())`.
The draft is loaded even if never invoked. A gate saves proposal work, not
resident memory. The unchanged target verifier decides every output ID.

## Decision rule

After two ordinary decode rounds, compare width zero (plain) to every
available width through `min(width, remaining - 1)`. Plain time `T` uses a
request-local exponential average with new weight 0.25. For each lane:

* Estimate conditional success at position `i` as `(hits + 2p)/(trials + 2)`.
  The prior `p` is 0.85 for source, 0.75 for lookup and 0.70 for GPU. Count
  the first mismatch, never later guesses. Multiply consecutive conditional
  probabilities to get prefix survival `s_i`.
* Predict round time as `T + k*m`. Pool the measured excess over `T` across
  widths within a lane, divided by proposed positions, with two prior
  positions and a zero floor. Prior incremental cost is 0.12 T dense or
  0.52 T MoE, plus 0.16 T or 0.22 T respectively for neural drafting.
* Before calling the GPU draft, compare its actual reusable prefix with the
  history. Charge `F` of 0.02 T dense or 0.04 T MoE per missing position
  beyond the required last input, including after pauses. Subtract this
  estimate (capped at proposal elapsed time) only from steady-state training.
  The full cost remains in wall time.
* Minimize `(T + k*m)/(1 + sum(s_i)) + F/remaining` against `T` (ties go
  to plain). CPU lanes have zero catch-up. A competing CPU candidate can
  shorten the available window. The verifier reserves a correction or bonus
  slot, strips draft EOS and reports only accepted prefix hits.

These constants are **heuristic priors**, not fitted measurements. In
particular the cold MoE prior rejects the GPU lane even without catch-up;
it cannot learn a better GPU rate without observations. No forced exploration.
The output budget is optimistic if EOS arrives early. Linear cost can miss
width-specific kernel effects; failed CPU searches are charged to the selected
round. No history or timing estimates are persisted across requests.

`rounds_by_lane` and `proposal_widths` count actual rounds. `predictive.gates`
counts calibration, tail and neural decisions (when available): `gpu_selected`,
`gpu_skip_rate` or `gpu_skip_catchup` if removing startup would change the
winner. `plain_ms`, `estimated_catchup_ms` (cumulative, already inside
`draft_ms`) and final per-lane `survival` estimates are diagnostics, not
additional times to sum.

## Offline check

```sh
.venv/bin/python -B -m unittest discover -s tests -p test_policy.py -v
```

The explicit synthetic fixtures in `tests/test_policy.py` import no engine,
load no model and read no traces. The rollout uses 16 outputs, a warm stub,
width cap three, unit plain cost and round cost `1 + 0.28*k`. Always missing
buys widths 2, 2, 1 before disabling drafting (17.4 units versus 16 plain);
always matching buys 2, 3, 3, 2 (8.8 units). Separate fixtures check short
versus long budgets, partial prefix reuse, expensive full hits, all rejection
positions and lane competition. These are arithmetic checks, **not** evidence
of speed or greedy parity. For real evaluation use matched residency, compare
ordinary, fixed and adaptive with identical source access, and apply the
[held-out gates](../experimental/RESEARCH.md) including ID and stop checks.
