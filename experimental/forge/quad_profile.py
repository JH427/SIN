"""One Qwen4 prefill for rocprofv3, or summarize its kernel stats CSV."""

import argparse
import csv
import json
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four, require

from .span_race import prompts


def category(name):
    kernel = name.split("::", 1)[-1].split("(")[0]
    if kernel.startswith(("shared_outputs<8,", "gemv<8,")):
        return "Q8 projections"
    if kernel.startswith(("gemv<", "shared_outputs<")):
        return "Other projections"
    if kernel.startswith(("run<", "routepack<")):
        return "Routed products"
    if kernel.startswith("delta<"):
        return "Recurrent update"
    if kernel.startswith("attend<"):
        return "Attention"
    return "Other"


def summarize(path):
    groups = {}
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            row = groups.setdefault(category(r["Name"]), {"calls": 0, "ns": 0})
            row["calls"] += int(r["Calls"])
            row["ns"] += int(r["TotalDurationNs"])
    require(len(groups) == 6, "unexpected kernel list")
    return groups


def run(path, quad):
    with Four(*paths(path), context=16384, wide=True, quad=quad) as e:
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        ids = e.bpe.encode(prompts()["orders"])[:4096]
        require(len(ids) == 4096, "short fixture")
        print(json.dumps(e.generate(ids, 1, e.bpe.end, "mtp", width=4, tile=128)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--quad", action="store_true")
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.path), indent=2))
    else:
        run(args.path, args.quad)
