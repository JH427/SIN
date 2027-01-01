"""Reject incomplete paired receipts; score whole calls including wrong edits."""

import json
from pathlib import Path
from random import Random
from statistics import median

from ..velocity.design import LENGTHS, order
from . import transfer
from .design import ARMS, COUNT, requests


def check(ok):
    if not ok:
        raise ValueError("invalid mutation receipt")


def records(name):
    return map(
        json.loads, Path(__file__).with_name(name + ".jsonl").read_text().splitlines()
    )


def audit(rows, new=False):
    arms = ARMS[:2] if new else ARMS
    count = transfer.COUNT if new else COUNT
    groups = (
        ["transfer"] * len(transfer.TASKS)
        if new
        else [group for group, _ in requests()]
    )
    if not new:
        check(
            next(rows, None)
            == {"rows": sum(LENGTHS), "windows": len(LENGTHS), "exact": True}
        )
    result = []
    for i, group in enumerate(groups):
        keys = {}
        meta = None
        rounds = []
        for turn in range(6 if new else 5):
            pair = {}
            for arm in (
                arms[:: 1 - 2 * ((turn + i) % 2)] if new else order(i, turn, arms)
            ):
                row = next(rows, None)
                check(isinstance(row, dict))
                meta = meta or (row["n"], row["prefix"])
                check(
                    (i, arm, turn, *meta)
                    == (row["case"], row["arm"], row["turn"], row["n"], row["prefix"])
                )
                check(
                    0 < meta[0] <= 16385 - count
                    and 0 < row["first"] < row["wall"] < 1e5
                )
                if group in ("rename", "transfer"):
                    check(type(meta[1]) == int and 0 <= meta[1] <= count)
                else:
                    check(meta[1] is None)
                c = row["counts"]
                edited = arm in ("mutation", "both")
                check(
                    keys.setdefault(edited, c) == c
                    and all(type(v) == int and v >= 0 for v in c)
                )
                h, b, p, x, y, z, m = c
                check(
                    h + b == count - 1
                    and z <= h <= p <= 15 * b
                    and m <= x <= b
                    and x <= y <= 15 * x
                    and z <= y <= p
                    and (edited or not m)
                )
                pair[arm] = row["wall"]
            if turn:
                rounds.append(pair)
        if not new:
            end = next(rows, None)
            check(
                end
                and end["case"] == i
                and 1 <= end["stop"] <= 22
                and end["restart"] == 24
            )
        result.append((group, meta[1], keys, rounds))
    check(next(rows, None) is None)
    return result


def summary(data):
    size = transfer.COUNT if data[0][0] == "transfer" else COUNT
    result = {}
    for arm in data[0][-1][0]:
        gains = [
            median(100 * (1 - t[arm] / t["structure"]) for t in rounds)
            for _, _, _, rounds in data
        ]
        seconds = sum(t[arm] for _, _, _, rounds in data for t in rounds) / 1000
        stats = {
            "paired": round(median(gains), 3),
            "wins": sum(x > 0 for x in gains),
            "seconds": round(seconds, 3),
            "worst": round(min(gains), 2),
        }
        if len(data) >= 10:
            rng = Random(427)
            boot = sorted(
                median(rng.choices(gains, k=len(gains))) for _ in range(10000)
            )
            stats["ci"] = [round(boot[i], 2) for i in (249, 9749)]
        if all(prefix is not None for _, prefix, _, _ in data):
            stats["exact"] = sum(prefix == size for _, prefix, _, _ in data)
            stats["correct/s"] = round(stats["exact"] * len(data[0][-1]) / seconds, 4)
        stats["counts"] = list(
            map(
                sum,
                zip(
                    *(keys[arm in ("mutation", "both")] for _, _, keys, _ in data),
                    strict=True,
                ),
            )
        )
        result[arm] = stats
    return result


if __name__ == "__main__":
    screen = audit(records("screen"))
    new = audit(records("transfer"), True)
    for label, group in [
        ("rename", screen[:12]),
        ("mixed", screen[12:]),
        ("transfer", new),
    ]:
        print(label, json.dumps(summary(group)))
