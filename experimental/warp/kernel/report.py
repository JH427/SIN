"""Audit frozen EVOLVE KERNEL receipts; pure stdlib, no compiler or GPU."""

import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

PANELS = [(4, 8), (1, 16), (2, 8), (2, 16), (4, 4), (8, 4)]
ARMS = [(4, 8, 128), (4, 8, 128)] + [
    (r, n, block)
    for r, n in PANELS
    for block in (32, 64, 128, 256)
    if (r, n, block) != (4, 8, 128)
]
DEV = [(8192, 2048, 128), (2048, 4096, 128), (512, 2048, 64)]
TEST = [
    (4096, 2048, 128),
    (2048, 512, 128),
    (256, 8192, 64),
    (8192, 256, 128),
    (8192, 2048, 96),
    (2048, 4096, 64),
]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def paired(timing, candidate, control):
    return median(row[candidate] / row[control] for row in timing)


def audit(rows):
    records = iter(rows)
    for i, (r, n, block) in enumerate(ARMS):
        require(
            next(records, None) == {"arm": i, "r": r, "n": n, "block": block}, "grid"
        )
    comparisons = 0

    def read(i, shape, ids, rounds):
        nonlocal comparisons
        record = next(records, None)
        require(isinstance(record, dict), "missing shape")
        timing = record.get("us")
        r, c, t = shape
        count = 4 * r * t
        require(
            record
            == {
                "shape": i,
                "rows": r,
                "cols": c,
                "tokens": t,
                "arms": ids,
                "exact_per_arm": count,
                "cpu_samples": 128,
                "us": timing,
            },
            "shape or verification count",
        )
        require(
            isinstance(timing, list)
            and len(timing) == rounds
            and all(
                isinstance(row, list)
                and len(row) == len(ids)
                and all(type(x) in (int, float) and 0 < x and isfinite(x) for x in row)
                for row in timing
            ),
            "timing",
        )
        comparisons += (len(ids) - 1) * count
        return timing

    dev = [read(i, s, list(range(len(ARMS))), 7) for i, s in enumerate(DEV)]
    ranked = sorted(
        (geometric_mean(paired(d, a, 1) for d in dev), a) for a in range(1, len(ARMS))
    )
    winner = ranked[0][1]
    require(next(records, None) == {"winner": winner}, "selection")
    ids = [0, 1] if winner == 1 else [0, 1, winner]
    held = [read(i, s, ids, 9) for i, s in enumerate(TEST, len(DEV))]
    require(next(records, None) is None, "extra results")
    return ranked, held, comparisons


def main():
    rows = Path(__file__).with_name("run.jsonl").read_text().splitlines()
    ranked, held, comparisons = audit(map(json.loads, rows))
    print("FP32 comparisons against original:", comparisons)
    print("CPU scalar checks:", 128 * (len(DEV) + len(TEST)))
    for ratio, a in ranked:
        print("dev", a, ARMS[a], f"{100 * (1 - ratio):+.3f}% vs Wide")
    ratios = []
    for shape, timing in zip(TEST, held):
        medians = [median(col) for col in zip(*timing)]
        ratios.append([paired(timing, -1, base) for base in (0, 1)])
        print(
            shape,
            "us",
            *(f"{us:.2f}" for us in medians),
            "vs original / Wide",
            *(f"{100 * (1 - r):+.3f}%" for r in ratios[-1]),
        )
    print(
        "held-out vs original / Wide",
        *(f"{100 * (1 - geometric_mean(x)):+.3f}%" for x in zip(*ratios)),
    )


if __name__ == "__main__":
    main()
