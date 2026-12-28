"""Alternate fresh private mappings of one local hybrid image; never flush OS caches."""

import argparse
import json
import os
from statistics import median
from time import perf_counter

from forge.bench import PROMPT, _open
from forge.format import inspect
from forge.io import check


def run(path, rounds):
    info = inspect(path)
    check(info["decoder"] in ("pipeline", "four"), "expected hybrid")
    ref = None
    rows = []
    for turn in range(rounds + 1):
        pair = {}
        for staged in [False, True] if turn % 2 == 0 else [True, False]:
            os.environ["SIN_STAGED_LOAD"] = str(int(staged))
            start = perf_counter()
            with _open(path, info) as (e, bpe):
                ready = perf_counter()
                ids = bpe.encode(PROMPT)
                result = e.generate(ids, 16, bpe.end, "mtp", width=3, tile=16)
                ref = ref or result["ids"]
                check(result["ids"] == ref, "ID mismatch")
                pair["staged" if staged else "direct"] = {
                    "startup_ms": (ready - start) * 1000,
                    "full_ms": result["wall_ms"],
                    "ids": result["ids"],
                }
        print(json.dumps({"turn": turn, **pair}), flush=True)
        if turn:
            rows.append(pair)
    print(
        json.dumps(
            {
                "architecture": info["architecture"],
                "format": info["format"],
                "pairs": rounds,
                **{
                    k: median(p[k]["startup_ms"] for p in rows)
                    for k in ("direct", "staged")
                },
                "paired_saving_pct": median(
                    100 * (1 - p["staged"]["startup_ms"] / p["direct"]["startup_ms"])
                    for p in rows
                ),
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path")
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    if args.rounds < 1:
        p.error("expected positive rounds")
    run(args.path, args.rounds)
