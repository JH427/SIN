"""Audit the shape and execution screen without loading a model."""

import json
from pathlib import Path
from statistics import median

from ..titan2.cases import prompts
from .design import ARMS, LENGTHS, order, workloads


def check(ok):
    if not ok:
        raise ValueError("inconsistent VELOCITY screen")


def records():
    return map(
        json.loads, Path(__file__).with_name("screen.jsonl").read_text().splitlines()
    )


def report(stream):
    hist = []
    for width in LENGTHS:
        r = next(stream)
        check(
            r["width"] == width
            and len(r["jobs"]) == 8
            and all(type(v) == int and v >= 0 for v in r["jobs"])
        )
        check(
            sum(i * v for i, v in enumerate(r["jobs"], 1)) == width * 320
            and 0 < r["grouped"] <= r["ungrouped"]
        )
        hist.append(r)
    eligible = ["wide"]
    for name in ARMS[1:]:
        row = next(stream)
        check(row["arm"] == name)
        if row["mismatches"] == []:
            eligible.append(name)
    requests = []
    for i, ((label, _), (length, count)) in enumerate(
        zip(prompts(), workloads(), strict=True)
    ):
        rounds = []
        key = None
        for t in range(5):
            trial = {}
            for name in order(i, t):
                if name not in eligible:
                    continue
                r = next(stream)
                key = key or r["counters"]
                check(
                    (label, t, name, length, count, key)
                    == (
                        r["case"],
                        r["turn"],
                        r["arm"],
                        r["n"],
                        r["count"],
                        r["counters"],
                    )
                )
                check(
                    0 < r["first"] < r["wall"] < 1e6
                    and key[0] + key[2] == count - 1
                    and 0 <= key[0] <= key[1]
                )
                trial[name] = r
            if t:
                rounds.append(trial)
        requests.append(rounds)
    check(next(stream, None) is None)

    def scores(name, field, subset):
        values = [
            median(100 * (1 - turn[name][field] / turn["wide"][field]) for turn in row)
            for row in subset
        ]
        return [round(median(values), 3), sum(v > 0 for v in values)]

    summary = {}
    for name in eligible[1:]:
        summary[name] = {}
        for cohort, chunk in [
            ("short", [r for r in requests if r[0]["wide"]["n"] < 64]),
            ("bulk", [r for r in requests if r[0]["wide"]["n"] >= 64]),
            ("all", requests),
        ]:
            summary[name][cohort] = [scores(name, f, chunk) for f in ("first", "wall")]
    return summary, hist


if __name__ == "__main__":
    summary, hist = report(records())
    print(json.dumps(summary))
    for h in hist:
        print(
            h["width"],
            sum(h["jobs"]),
            h["jobs"][0],
            round(h["grouped"] / 1e6, 2),
            round(100 * (1 - h["grouped"] / h["ungrouped"]), 2),
        )
