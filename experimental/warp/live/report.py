"""Recompute the eight-arm integration summary without loading weights."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

from hybrid.inspect_model import require

from .__main__ import ARMS, order
from .cases import CASES

RECORDS = Path(__file__).with_name("screen.jsonl")


def records(path=RECORDS):
    rows = iter(map(json.loads, path.read_text().splitlines()))
    audit = next(rows, None)
    require(
        audit
        and audit["phase"] == "audit"
        and audit["logits"] == 24 * 32768
        and audit["synthetic"] == 4
        and audit["roots"] == 6
        and 0 < audit["build_us"] < math.inf,
        "incomplete live controls",
    )
    groups = []
    for index in range(3):
        for i, domain in enumerate(CASES):
            cases = {a: [] for a in ARMS}
            for turn in range(3):
                for arm in order(index * 4 + i, turn):
                    row = next(rows, None)
                    require(
                        row
                        and [row[k] for k in ("domain", "index", "turn", "arm")]
                        == [domain, index, turn, arm],
                        "missing or reordered live run",
                    )
                    require(
                        0 < row["first"] < row["wall"] < math.inf
                        and 0 <= row["hits"] <= row["paid"]
                        and 1 <= row["checks"] == 47 - row["hits"],
                        "invalid timing or acceptance",
                    )
                    if turn:
                        require(
                            (row["hits"], row["paid"])
                            == (cases[arm][0]["hits"], cases[arm][0]["paid"]),
                            "unstable speculation",
                        )
                    cases[arm].append(row)
            groups.append((domain, cases))
    require(next(rows, None) is None, "trailing data")
    return groups


def summarize(cases):
    out = {}
    for arm in ARMS:
        pairs = [(c[arm][1:], c["live"][1:]) for c in cases]
        wall = [mean(row["wall"] for row in baseline) for baseline, _ in pairs]
        delta = [
            mean(
                100 * (1 - b["wall"] / a["wall"])
                for a, b in zip(baseline, live, strict=True)
            )
            for baseline, live in pairs
        ]
        out[arm] = {
            "ms": round(median(wall), 2),
            "first_ms": round(
                median(mean(row["first"] for row in baseline) for baseline, _ in pairs),
                2,
            ),
            "live_saving_pct": round(median(delta), 2),
            "live_wins": sum(
                sum(b["wall"] for b in live) < sum(a["wall"] for a in baseline)
                for baseline, live in pairs
            ),
            **{
                key: sum(c[arm][1][key] for c in cases)
                for key in ("hits", "paid", "checks")
            },
        }
    return out


def report(groups):
    return {
        d: summarize([c for name, c in groups if d in (name, "all")])
        for d in [*CASES, "all"]
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, nargs="?", default=RECORDS)
    print(json.dumps(report(records(cli.parse_args().path)), indent=2))
