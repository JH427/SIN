"""Summarize target grid counts only. Timings come from unprofiled runs."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

NAMES = ("hc4_norm", "hc4_inject", "finish", "inject_norm", "finish_inject")
WIDTHS = (1, 5, 128)


def extract(path):
    tiles = []
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            symbol = row["Kernel_Name"].split("(")[0].split("::")[-1]
            if symbol == "setup4":
                tiles.append(Counter())
            if not tiles:
                continue
            if symbol in NAMES:
                tiles[-1][symbol] += 1
            tiles[-1]["total"] += 1
    return [dict(t) for t in tiles]


def verify(data):
    if set(data) != {"wide", "fusion"}:
        raise ValueError("arms")
    for name, counts in data.items():
        if len(counts) != len(WIDTHS):
            raise ValueError("tiles")
        expected = [80, 80, 40, 0, 0] if name == "wide" else [40, 0, 0, 40, 40]
        for r in counts:
            if [r.get(k, 0) for k in NAMES] != expected:
                raise ValueError("grid counts")
    for wide, fused in zip(data["wide"], data["fusion"], strict=True):
        if wide["total"] - fused["total"] != 80:
            raise ValueError("total")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        a, b = sys.argv[1:]
        data = {"wide": extract(a), "fusion": extract(b)}
    else:
        data = json.loads(Path(__file__).with_name("grids.json").read_text())
    verify(data)
    print(json.dumps(data, indent=2))
