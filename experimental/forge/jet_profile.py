"""Generate one Qwen4 trace or aggregate just the generation section of one."""

import argparse
import csv
import ctypes as C
import json
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .elastic import fixtures


def run(image, jet):
    with Four(*paths(image), context=16384, quad=True) as e:
        if jet:
            g = C.CDLL("build/hybrid/four-jet.so")
            g.four_step.argtypes = e.ops.four_step.argtypes
            g.pipeline_reset.argtypes = e.ops.pipeline_reset.argtypes
            g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
            require(
                g.pipeline_jet() == 1
                and g.four_bytes() == e.ops.four_bytes()
                and g.four_model_bytes() == C.sizeof(e.plan),
                "layout mismatch",
            )
            e.ops = g
        e.early_text = e.draft_tail = e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        ids = e.bpe.encode(fixtures()["cache"])
        r = e.generate(ids, 48, set(), "mtp", tile=128, width=4)
        print(json.dumps({k: r[k] for k in ("ids", "trials", "hits")}))


def group(name):
    k = name.split("(")[0].split("::")[-1]
    if k.startswith(("run<", "routepack<")):
        return "expert"
    if k.startswith("gemv<") and k.split(", ")[3] == "true":
        return "expert"
    if k.startswith(("gemv<8,", "shared_outputs<8,")):
        return "Q8"
    if k.startswith(("gemv<", "direct2048<", "shared_outputs<")):
        return "other projection"
    if k.startswith(("delta<", "convolve")):
        return "recurrence"
    return "other"


def report(path):
    groups = {}
    active = False
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            name = r["Kernel_Name"]
            if "proposal_rows<" in name:
                active = True
            if not active:
                continue
            row = groups.setdefault(group(name), {"ns": 0, "calls": 0})
            row["calls"] += 1
            row["ns"] += int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
    require(len(groups) == 5, "unexpected trace")
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--jet", action="store_true")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        print(json.dumps(report(a.path), indent=2))
    else:
        run(a.path, a.jet)
