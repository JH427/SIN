"""Audit all interleaved SPEC III receipts and summarize by prompt."""

import json
from pathlib import Path
from random import Random
from statistics import median

from .policy import ARMS, CASES, COUNT, order


def check(ok):
    if not ok:
        raise ValueError("invalid or incomplete SPEC III timing")


def audit(rows):
    rows = iter(rows)
    groups = []
    for cohort, texts in CASES.items():
        for case in range(len(texts)):
            key = {}
            times = []
            length = None
            for turn in range(7):
                ms = {}
                for arm in order(len(groups), turn):
                    r = next(rows, None)
                    check(
                        isinstance(r, dict)
                        and (r["domain"], r["case"], r["output"], r["turn"], r["arm"])
                        == (cohort, case, COUNT, turn, arm)
                    )
                    length = length or r["input"]
                    check(
                        1 <= length == r["input"]
                        and 0 < r["first_ms"] < r["wall_ms"] < 1e5
                    )
                    check(key.setdefault(arm, r["counts"]) == r["counts"])
                    hits, trials, checks, extended, active = r["counts"]
                    check(all(type(x) is int and x >= 0 for x in r["counts"]))
                    check(
                        hits + checks == COUNT - 1
                        and hits <= trials <= 15 * checks
                        and extended <= checks
                        and active < checks
                        and (arm != "wide" or active == 0)
                    )
                    ms[arm] = r["wall_ms"]
                if turn:
                    times.append(ms)
            groups.append((cohort, key, times))
    sentinel = object()
    check(next(rows, sentinel) is sentinel)
    return groups


def summary(groups):
    result = {}
    for arm in ARMS:
        keys = [c[arm] for _, c, _ in groups]
        hits, trials, checks, _, active = map(sum, zip(*keys, strict=True))
        deltas = [
            median(100 * (1 - x[arm] / x["wide"]) for x in rounds)
            for _, _, rounds in groups
        ]
        wall = median(median(x[arm] for x in rounds) for _, _, rounds in groups)
        stats = {
            "ms": round(wall, 2),
            "hits": hits,
            "trials": trials,
            "checks": checks,
            "active": active,
            "accept_pct": round(100 * hits / trials, 2),
            "ids_per_check": round(1 + hits / checks, 3),
            "saving_pct": round(median(deltas), 3),
            "wins": sum(v > 0 for v in deltas),
        }
        if arm != "wide" and len(groups) >= 8:
            rng = Random(427)
            boot = sorted(
                median(rng.choices(deltas, k=len(deltas))) for _ in range(10000)
            )
            stats["interval"] = [round(boot[i], 3) for i in (249, 9749)]
        result[arm] = stats
    return result


def report():
    data = Path(__file__).with_name("run.jsonl").read_text().splitlines()
    groups = audit(map(json.loads, data))
    for name, cohorts in [
        ("all", tuple(CASES)),
        ("irregular", ("prose", "language")),
        *((k, (k,)) for k in CASES),
    ]:
        print(name, json.dumps(summary([g for g in groups if g[0] in cohorts])))


if __name__ == "__main__":
    report()
