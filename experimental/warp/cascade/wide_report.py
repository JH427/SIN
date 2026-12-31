"""Paired 1024+32 results, including misses in speculation, excluding warmup."""

import json
from pathlib import Path
from statistics import median


def summarize(path):
    rows = iter(map(json.loads, Path(path).read_text().splitlines()))
    for j, label in enumerate(("ledger", "code")):
        pairs = []
        key = None
        for turn in range(5):
            pair = {}
            for arm in ("ignition", "wide")[:: 1 - 2 * ((turn + j) % 2)]:
                r = next(rows)
                key = key or r["counters"]
                if (r["arm"], r["turn"], r["case"], r["counters"]) != (
                    arm,
                    turn,
                    label,
                    key,
                ) or not 0 < r["first"] < r["wall"]:
                    raise ValueError("invalid wide receipt")
                pair[arm] = r
            if turn:
                pairs.append(pair)
        for field in ("first", "wall"):
            values = [
                100 * (1 - p["wide"][field] / p["ignition"][field]) for p in pairs
            ]
            print(
                label,
                field,
                *(
                    round(median(p[a][field] for p in pairs), 2)
                    for a in ("ignition", "wide")
                ),
                round(median(values), 3),
                sum(v > 0 for v in values),
            )
    if next(rows, None) is not None:
        raise ValueError("unexpected data")


if __name__ == "__main__":
    summarize(Path(__file__).with_name("wide.jsonl"))
