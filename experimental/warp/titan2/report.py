"""Offline census and paired short-screen summary; control excluded from medians."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from hybrid.inspect_model import require

from .__main__ import ARMS, ROWS, V
from .cases import prompts

RECORDS = Path(__file__).with_name("pilot.jsonl")


def summary(path=RECORDS):
    rows = iter(map(json.loads, path.read_text().splitlines()))
    pack = next(rows)
    require(
        pack["matrices"] == 200 and pack["bytes_verified"] == 1470627840, "pack check"
    )
    stats = {}
    pairs = []
    mismatch = {arm: [] for arm in ARMS}
    for index, name in enumerate(["code-28", *[k for k, _ in prompts()]]):
        audit = next(rows)
        require(audit["case"] == name, "wrong case")
        for arm in ("stripe", "guard", "guard0"):
            tiles = audit["tiles"][arm]
            require(len(tiles) == 1 + int(index > 0), "missing tile")
            for tile in tiles:
                require(
                    0 <= tile["sets"] <= tile["ordered"] <= 40 * ROWS
                    and 0 <= tile["winners"] <= ROWS
                    and bool(tile["sets"]) == (tile["first"] is not None),
                    "bad census",
                )
                if arm == "stripe":
                    require(not (tile["ordered"] or tile["winners"]), "exact drift")
                if index:
                    counter = stats.setdefault(
                        arm, dict.fromkeys(("ordered", "sets", "winners"), 0)
                    )
                    for k in counter:
                        counter[k] += tile[k]
        if not index:
            control = audit["tiles"]
        calls = {arm: [] for arm in ARMS}
        for turn in range(3):
            for _ in ARMS:
                row = next(rows)
                arm = row["arm"]
                require(
                    row["turn"] == turn
                    and row["case"] == name
                    and len(calls[arm]) == turn
                    and 0 < row["first"] < row["wall"]
                    and 0 <= row["hits"] <= row["paid"],
                    "bad timing",
                )
                if row["first_diff"] is not None:
                    require(
                        arm == "guard0" and 0 <= row["first_diff"] < 16,
                        "output mismatch",
                    )
                    mismatch[arm].append([name, turn, row["first_diff"]])
                calls[arm].append(row)
        if index:
            pairs.append(calls)
    require(next(rows, None) is None, "trailing data")
    times = {}
    for arm in ARMS:
        times[arm] = {}
        for key in ("first", "wall"):
            ratios = [
                mean(100 * (1 - c[arm][t][key] / c["jet"][t][key]) for t in (1, 2))
                for c in pairs
            ]
            times[arm][key] = {
                "ms": round(median(mean(r[key] for r in c[arm][1:]) for c in pairs), 2),
                "saving": round(median(ratios), 2),
                "wins": sum(x > 0 for x in ratios),
            }
    return {
        "control": control,
        "new": stats,
        "mismatch": mismatch,
        "times": times,
        "exact_logits": (2 * len(pairs) + 1) * ROWS * V,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=RECORDS)
    print(json.dumps(summary(p.parse_args().path), indent=2))
