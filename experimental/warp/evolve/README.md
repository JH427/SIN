# EVOLVE 0 · can an integer-only search beat IGNITION?

The [search plan](PLAN.md) preceded the run. Fitness is correct emitted IDs per complete uncached time. Length is fixed at 96 so speed ratio is inverse time ratio. Any divergent ID invalidates the experiment. The policy can change only initial proposal width and the ramp increment after sustained successful checks, within a fixed 16-bank, 2,442,120,708-byte workspace. No compiler shell, weight changes, generated programs, extra models or installations. This is a bounded evolutionary pilot, **not** a privileged agent or a proof that a new policy generalizes.

```sh
make ignition
SIN_STAGED_LOAD=1 .venv/bin/python -m experimental.warp.evolve "$FOUR_IMAGE"
python3 -B -m experimental.warp.evolve.report
python3 -B -m unittest experimental.warp.evolve.test_search
```

The [generator](search.py) enumerates mutations and ranks candidates; the [driver](__main__.py) owns the serial reference, fixed prompts, result checks and the limit on iterations. The [offline audit](report.py) checks completeness and recomputes selection from [per-call counters](run.jsonl). `wall` is milliseconds; turn zero is a discarded warmup in each comparison. No raw prompt traces, model vectors, weights, output text or private file paths in the records.

Use separate writable candidate space and read-only evaluation assets before accepting any external or agent-authored proposals. Do not give a proposer access to evaluator files, hidden cases, arbitrary code execution, credentials, publication tools or defaults. This pilot avoids those trust questions by accepting **no external input** other than an already trusted local image. Public cases are now familiar.

## Result: keep width 4 / ramp 4

Generation 1 chose width 6 at ramp 4 (1.019× the parent on the two development fixtures). Generation 2 chose ramp 8 (only 1.002× the new parent). On the four separate evaluation requests the candidate **lost**: median of eight paired wall-time savings −0.874%. Over 72 calls including warmups and both generations, all 6,912 emitted IDs agreed with their respective fresh Quad serial references. No policy saved or installed.

| Evaluation request | Median full time saved vs seed |
|---|---:|
| Indexed assignments | +3.999% |
| Code | −1.438% |
| Narrative | −0.353% |
| German | −2.444% |

Two calibration inputs and two timed rounds are deliberately a smoke test for the loop, not enough evidence for policy selection in production. A near-tied result should not justify switching even if it wins a development tournament. Future search should price uncertainty and protect individual cohorts. New validation prompts are needed before another optimization round.
