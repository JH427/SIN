"""Only warmed matched-turn ratios after a complete numerical screen."""

import json
from pathlib import Path
from statistics import median

ARMS = ("ignition", "jet2", "scatter", "pairscatter", "wide")


def report(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    if rows[:5] != [{"arm": a, "mismatches": [], "rows": 252} for a in ARMS]:
        raise ValueError("audit")
    records = iter(rows[5:])
    for case in ("cache", "story", "orders", "assignments"):
        stats = []
        key = None
        for t in range(6):
            k = max(0, t - 1)
            trial = {}
            for arm in ARMS[k:] + ARMS[:k]:
                r = next(records)
                key = key or r["counters"]
                if (r["arm"], r["turn"], r["case"], r["counters"]) != (
                    arm,
                    t,
                    case,
                    key,
                ) or not 0 < r["first"] < r["wall"]:
                    raise ValueError("trial")
                trial[arm] = r
            if t:
                stats.append(trial)
        for a in ARMS:
            print(
                case,
                a,
                round(median(x[a]["wall"] for x in stats), 2),
                *[
                    round(
                        median(
                            100 * (1 - x[a][field] / x["ignition"][field])
                            for x in stats
                        ),
                        3,
                    )
                    for field in ("first", "wall")
                ],
            )
    if next(records, None) is not None:
        raise ValueError("unexpected records")


if __name__ == "__main__":
    report(Path(__file__).with_name("screen.jsonl"))
