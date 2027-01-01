"""Paired whole-call deltas and separate rename-correctness evidence."""

import json
from pathlib import Path
from statistics import median

from .report import check
from .rewrite import COUNT, FILES


def score(rows):
    results = []
    for i, _ in enumerate(FILES):
        key = {}
        meta = None
        gains = []
        for t in range(6):
            times = {}
            for arm in ("ruler", "structure")[:: 1 - 2 * ((t + i) % 2)]:
                row = next(rows, None)
                check(isinstance(row, dict))
                meta = meta or (row["n"], row["correct_prefix"])
                check(
                    (i, t, arm, *meta)
                    == (
                        row["case"],
                        row["turn"],
                        row["arm"],
                        row["n"],
                        row["correct_prefix"],
                    )
                )
                check(
                    0 < meta[0] <= 16385 - COUNT
                    and 0 <= meta[1] <= COUNT
                    and 0 < row["first"] < row["wall"] < 1e5
                )
                c = row["counters"]
                check(
                    key.setdefault(arm, c) == c
                    and all(type(x) == int and x >= 0 for x in c)
                )
                h, b, p, x, y, z = c
                check(
                    h + b == COUNT - 1
                    and z <= h <= p <= 15 * b
                    and x <= b
                    and x <= y <= 15 * x
                    and z <= y <= p
                )
                times[arm] = row["wall"]
            if t:
                gains.append(100 * (1 - times["structure"] / times["ruler"]))
        results.append((median(gains), meta[1], key))
    check(next(rows, None) is None)
    return results


def records():
    return map(
        json.loads, Path(__file__).with_name("rewrite.jsonl").read_text().splitlines()
    )


if __name__ == "__main__":
    values = score(records())
    gain, prefix, counts = zip(*values, strict=True)
    print(
        "paired saving",
        median(gain),
        "wins",
        sum(x > 0 for x in gain),
        "exact",
        prefix.count(COUNT),
        "prefixes",
        prefix,
    )
    for name in ("ruler", "structure"):
        print(name, list(map(sum, zip(*(k[name] for k in counts), strict=True))))
    from random import Random

    rng = Random(427)
    boot = sorted(median(rng.choices(gain, k=len(gain))) for _ in range(10000))
    print("exploratory interval", boot[249], boot[9749])
    for arm in ("ruler", "structure"):
        calls = [r for r in records() if r["turn"] and r["arm"] == arm]
        seconds = sum(r["wall"] for r in calls) / 1000
        print(
            arm,
            seconds,
            "seconds",
            sum(r["correct_prefix"] == COUNT for r in calls) / seconds,
            "exact continuations/s",
        )
