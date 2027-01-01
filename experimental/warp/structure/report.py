"""Audit balanced rotations before summarizing per-request paired latency."""

import json
from pathlib import Path
from statistics import median

from ..velocity.design import LENGTHS, order
from .design import ARMS, COUNT, cases


def check(ok):
    if not ok:
        raise ValueError("invalid structure receipt")


def records():
    return map(
        json.loads, Path(__file__).with_name("screen.jsonl").read_text().splitlines()
    )


def audit(rows):
    check(
        next(rows, None)
        == {"windows": len(LENGTHS), "rows": sum(LENGTHS), "exact": True}
    )
    requests = []
    for i, (category, j, _) in enumerate(cases()):
        counters = {}
        rounds = []
        size = None
        for t in range(5):
            trial = {}
            for name in order(i, t, ARMS):
                row = next(rows, None)
                check(isinstance(row, dict))
                size = size or row["n"]
                check(
                    (category, j, name, t, size)
                    == (row["group"], row["case"], row["arm"], row["turn"], row["n"])
                )
                check(
                    0 < size <= 16385 - COUNT and 0 < row["first"] < row["wall"] < 1e5
                )
                key = row["counters"]
                check(
                    counters.setdefault(name, key) == key
                    and all(type(v) == int and v >= 0 for v in key)
                )
                hits, checks, trials, blocks, drafts, accepted = key
                check(
                    hits + checks == COUNT - 1
                    and accepted <= hits <= trials <= 15 * checks
                    and blocks <= checks
                    and blocks <= drafts <= 15 * blocks
                    and accepted <= drafts <= trials
                    and (name not in ("wide", "solo") or not blocks)
                )
                trial[name] = row["wall"]
            if t:
                rounds.append(trial)
        check(counters["solo"] == counters["wide"])
        end = next(rows, None)
        check(
            isinstance(end, dict)
            and end["group"] == category
            and end["case"] == j
            and 1 <= end["stop"] <= 20
            and end["restart"] == 24
        )
        requests.append((category, counters, rounds))
    check(next(rows, None) is None)
    return requests


def summary(reqs):
    for name in ARMS:
        deltas = [
            median(100 * (1 - r[name] / r["wide"]) for r in rounds)
            for _, _, rounds in reqs
        ]
        counts = list(map(sum, zip(*(k[name] for _, k, _ in reqs), strict=True)))
        print(name, round(median(deltas), 3), sum(d > 0 for d in deltas), counts)


if __name__ == "__main__":
    data = audit(records())
    summary(data)
    for group in dict.fromkeys(r[0] for r in data):
        print(group)
        summary([r for r in data if r[0] == group])
