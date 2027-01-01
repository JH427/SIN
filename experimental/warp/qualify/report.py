"""Recompute paired qualification from complete, ordered receipts (stdlib only)."""

import json
import math
import random
import re
from pathlib import Path
from statistics import median

SIZES = {
    "language": (30, 32),
    "code": (30, 24),
    "structured": (30, 12),
    "tail": (200, 4),
}
ROOT = Path(__file__).parent


def read(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def check(condition):
    if not condition:
        raise ValueError("missing or inconsistent qualification record")


def pairs(stream, size, count):
    for i in range(size):
        trials = []
        key = None
        for turn in range(6):
            pair = {}
            for arm in ("ignition", "wide")[:: 1 - 2 * ((i + turn) % 2)]:
                r = next(stream, None)
                check(r is not None)
                check(
                    (r["case"], r["turn"], r["arm"], r["out"]) == (i, turn, arm, count)
                )
                check(0 < r["first"] < r["wall"] < 1e6 and 0 < r["n"] <= 16385 - count)
                check(re.fullmatch("[0-9a-f]{64}", r["digest"]))
                h, t, c, e = r["counters"]
                check(0 <= h <= t and h + c == count - 1 and 0 <= e <= c)
                k = (r["n"], r["counters"], r["digest"])
                key = key or k
                check(key == k)
                pair[arm] = r
            if turn:
                trials.append(pair)
        yield trials
    check(next(stream, None) is None)


def metric(groups, field):
    x = []
    y = []
    savings = []
    for group in groups:
        a = [p["ignition"][field] for p in group]
        b = [p["wide"][field] for p in group]
        x.append(median(a))
        y.append(median(b))
        savings.append(median(100 * (1 - v / u) for u, v in zip(a, b, strict=True)))
    rng = random.Random(427)
    n = len(x)
    boot = sorted(median(rng.choices(savings, k=n)) for _ in range(10000))
    value = median(savings)
    result = {
        "ms": [median(x), median(y)],
        "saving": value,
        "ci": [boot[249], boot[9749]],
        "wins": sum(v > 0 for v in savings),
        "speed": value >= 5 and boot[249] > 0,
        "protected_median": value >= -3,
    }
    if n >= 200:
        rank = math.ceil(0.95 * n) - 1
        a, b = sorted(x)[rank], sorted(y)[rank]
        result.update(p95=[a, b], protected_p95=b <= 1.05 * a)
    return result


def summary(name):
    n, count = SIZES[name]
    groups = list(pairs(read(ROOT / (name + ".jsonl")), n, count))
    inputs = [g[0]["wide"]["n"] for g in groups]
    if name == "tail":
        check(set(inputs) == {64})
    return {
        "name": name,
        "range": [min(inputs), max(inputs)],
        "wide_inputs": sum(i >= 32 for i in inputs),
        "calls": n * 12,
        "ids": n * 12 * count,
        **{k: metric(groups, k) for k in ("first", "wall")},
    }


def edge():
    rows = read(ROOT / "edge.jsonl")
    total = 0
    for n, length in ((31, 48), (32, 64), (129, 128), (257, 192)):
        ids = None
        for arm in ("ignition", "wide"):
            r = next(rows)
            ids = ids or r["verified"]
            check(
                r
                == {
                    "arm": arm,
                    "n": n,
                    "length": length,
                    "completed": 7,
                    "verified": ids,
                    "cancelled_after": 7,
                }
                and ids >= 2 * length + 26
            )
            total += ids
    for start in (2050, 4099, 8196, 16256):
        for shift, length in ((3, 3), (128, 125)):
            check(
                next(rows)
                == {
                    "end": start + shift,
                    "rows": length,
                    "logits": True,
                    "state": True,
                    "routes": True,
                }
            )
    check(next(rows, None) is None)
    return {
        "calls": 56,
        "ids": total,
        "cancelled": 8,
        "logits": 512 * 248320,
        "routes": 512 * 40,
        "bank_bytes": 8 * 30 * 32 * 128 * 128 * 4,
    }


if __name__ == "__main__":
    for name in SIZES:
        print(json.dumps(summary(name)))
    print(json.dumps(edge()))
