"""A negative gate can block a candidate. A pass cannot authorize publication."""

import argparse
import json

from .report import SIZES, edge, summary


def evaluate(results):
    if [r["name"] for r in results] != list(SIZES):
        raise ValueError("missing or unordered cohorts")
    failures = []
    unknown = []
    for row in results:
        k = row["name"]
        wall = row["wall"]
        if not wall["speed"]:
            failures.append(k + ": full-call speed threshold")
        if not wall["protected_median"]:
            failures.append(k + ": median regression")
        if "protected_p95" not in wall:
            unknown.append(k + ": insufficient p95 requests")
        elif not wall["protected_p95"]:
            failures.append(k + ": p95 regression")
    return {
        "full_speed_misses_or_regressions": failures,
        "not_established": unknown,
        "general_screen": not (failures or unknown),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-general",
        action="store_true",
        help="return nonzero on missing evidence or failed general screen",
    )
    args = parser.parse_args()
    cohorts = [summary(k) for k in SIZES]
    checks = edge()
    decision = evaluate(cohorts)
    print(
        json.dumps(
            {"cohorts": cohorts, "correctness": checks, **decision},
            indent=2,
            allow_nan=False,
        )
    )
    if args.require_general and not decision["general_screen"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
