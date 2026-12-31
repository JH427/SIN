"""File-cluster paired bootstrap for the frozen code follow-up. CPU only."""

import json
from pathlib import Path
from random import Random
from statistics import median


def report(rows, files):
    samples = {"first": [], "wall": []}
    control = {"first": [], "wall": []}
    trial = {"first": [], "wall": []}
    if len(set(files)) != 30 or len(files) != 30:
        raise ValueError("file cohort")
    for i, path in enumerate(files):
        pairs = []
        key = None
        for t in range(6):
            pair = {}
            for arm in ("ignition", "wide")[:: 1 - 2 * ((i + t) % 2)]:
                r = next(rows)
                key = key or r["counters"]
                if (
                    (r["case"], r["turn"], r["arm"], r["counters"])
                    != (path, t, arm, key)
                    or not 0 < r["first"] < r["wall"]
                    or key[0] + key[2] != 7
                ):
                    raise ValueError("invalid pair")
                pair[arm] = r
            if t:
                pairs.append(pair)
        for k, values in samples.items():
            values.append(
                median(100 * (1 - p["wide"][k] / p["ignition"][k]) for p in pairs)
            )
            control[k].append(median(p["ignition"][k] for p in pairs))
            trial[k].append(median(p["wide"][k] for p in pairs))
    if next(rows, None) is not None:
        raise ValueError("extra records")
    for k, values in samples.items():
        random = Random(427)
        boot = sorted(median(random.choices(values, k=30)) for _ in range(10000))
        print(
            json.dumps(
                {
                    "field": k,
                    "reference_ms": median(control[k]),
                    "candidate_ms": median(trial[k]),
                    "median_pct": median(values),
                    "interval": [boot[249], boot[9749]],
                    "wins": sum(v > 0 for v in values),
                    "worst_pct": min(values),
                }
            )
        )


if __name__ == "__main__":
    from .source import FILES

    report(
        map(
            json.loads,
            Path(__file__).with_name("source.jsonl").read_text().splitlines(),
        ),
        FILES,
    )
