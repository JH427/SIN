"""Validate pilot coverage and summarize measurements without a model or GPU."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from hybrid.inspect_model import require

from .prompts import TEST, TRAIN

RECORDS = Path(__file__).with_name("pilot.jsonl")


def read(rows):
    stream = iter(rows)

    def take(phase, **keys):
        row = next(stream, None)
        require(
            bool(row)
            and row.get("phase") == phase
            and all(row.get(k) == v for k, v in keys.items()),
            "incomplete or reordered pilot",
        )
        return row

    for i, key in enumerate(TRAIN):
        take("collected", group=key, roots=396 * (i + 1))
    fit = take("fit", rows=1584, classes=256, feature_bytes=1584 * 2048 * 4)
    require(
        len(fit["loss"]) == 12
        and all(math.isfinite(x) and x >= 0 for x in fit["loss"]),
        "invalid fit",
    )
    results = []
    for group, items in TEST.items():
        for index in range(len(items)):
            q = take("quality", group=group, index=index)
            for name in ("learned", "token", "nextn"):
                p = q[name]
                hits = p["offset_hits"]
                require(
                    len(hits) == 4
                    and all(0 <= x <= 44 for x in hits)
                    and 0 <= p["complete"] <= min(hits)
                    and hits[0] + 3 * p["complete"] <= p["prefix"] <= sum(hits),
                    "invalid prefix metrics",
                )
            require(
                q["learned"]["prefix"] <= q["ceiling"] <= 176,
                "invalid shortlist ceiling",
            )
            durations = []
            counts = {}
            for turn in range(3):
                times = {}
                for arm in ("serial", "nextn", "learned")[
                    :: 1 - 2 * ((turn + index) % 2)
                ]:
                    r = take("verified", group=group, index=index, arm=arm, turn=turn)
                    pair = (r["hits"], r["paid"])
                    require(
                        0 <= r["hits"] <= min(46, r["paid"])
                        and counts.setdefault(arm, pair) == pair
                        and 0 < r["first_ms"] < r["wall_ms"] < math.inf,
                        "unstable acceptance or bad timing",
                    )
                    times[arm] = r["wall_ms"]
                if turn:
                    durations.append(times)
            results.append((q, durations, counts))
    take("complete")
    require(next(stream, None) is None, "trailing data")
    return results


def summarize(rows):
    report = {}
    for group in [*TEST, "all"]:
        sub = [r for r in rows if group == "all" or r[0]["group"] == group]

        def saving(control, sub=sub):
            return median(
                median(100 * (1 - t["learned"] / t[control]) for t in times)
                for _, times, _ in sub
            )

        report[group] = {
            "roots": 44 * len(sub),
            "prefix": {
                name: sum(q[name]["prefix"] for q, _, _ in sub)
                for name in ("token", "learned", "nextn")
            },
            "ceiling": sum(q["ceiling"] for q, _, _ in sub),
            "offsets": [
                sum(q["learned"]["offset_hits"][i] for q, _, _ in sub) for i in range(4)
            ],
            "complete": sum(q["learned"]["complete"] for q, _, _ in sub),
            "learned_hits": sum(counts["learned"][0] for _, _, counts in sub),
            "learned_paid": sum(counts["learned"][1] for _, _, counts in sub),
            "wall_ms": {
                name: round(
                    median(median(t[name] for t in times) for _, times, _ in sub), 2
                )
                for name in ("serial", "nextn", "learned")
            },
            "wins_over_nextn": sum(
                sum(t["learned"] - t["nextn"] for t in times) < 0 for _, times, _ in sub
            ),
            "saving_vs_nextn_pct": round(saving("nextn"), 2),
            "saving_vs_serial_pct": round(saving("serial"), 2),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, nargs="?", default=RECORDS)
    rows = read(map(json.loads, parser.parse_args().file.read_text().splitlines()))
    print(json.dumps(summarize(rows), indent=2))
