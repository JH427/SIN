"""Validate an ordered run and summarize paired Pipeline wall_ms (prefill + decode)."""

import argparse
import json
import math
import random
from statistics import median, quantiles

if __package__:
    from .run import ARMS, VOCAB, cases, protocol_args, schedule
else:
    from run import ARMS, VOCAB, cases, protocol_args, schedule


def valid_ids(ids):
    return (
        isinstance(ids, list)
        and ids
        and all(type(i) is int and 0 <= i < VOCAB for i in ids)
    )


def validate(row, spec):
    if not isinstance(row, dict):
        raise TypeError("expected an object")
    for key, expected in spec.items():
        if (
            key not in row
            or type(row[key]) is not type(expected)
            or row[key] != expected
        ):
            raise ValueError(f"expected {key}={expected!r}")
    if not isinstance(row.get("model"), str) or not row["model"]:
        raise ValueError("missing model")
    if not valid_ids(row.get("input_ids")) or not valid_ids(row.get("ids")):
        raise ValueError("invalid token IDs")
    if len(row["ids"]) != spec["tokens"] or row.get("match") is not True:
        raise ValueError("short output or divergence")
    for key in ("wall_ms", "prefill_ms", "decode_tps"):
        v = row.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"invalid {key}")
    if row["prefill_ms"] >= row["wall_ms"]:
        raise ValueError("invalid prefill duration")
    hits, trials = row.get("hits"), row.get("trials")
    if type(hits) is not int or type(trials) is not int or not 0 <= hits <= trials:
        raise ValueError("invalid draft counts")
    if spec["mode"] == "serial" and trials:
        raise ValueError("serial arm made proposals")


def read_run(args, lines):
    model = None
    groups = {}
    number = 0
    for cohort, index, case in cases(args):
        reference = None
        pairs = [{} for _ in range(args.rounds)]
        for spec in schedule(cohort, index, case, args.smoke, args.tokens, args.rounds):
            number += 1
            try:
                row = json.loads(next(lines, ""))
                validate(row, spec)
                model = model or row["model"]
                tokens = row["input_ids"], row["ids"]
                reference = reference or tokens
                if model != row["model"] or reference != tokens:
                    raise ValueError("model, input or output changed")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"line {number} ({case['id']}): {exc}") from exc
            if not spec["warmup"]:
                pairs[spec["turn"] - 1][spec["mode"]] = row
        groups.setdefault(cohort, {})[case["id"]] = pairs
    if next(lines, None) is not None:
        raise ValueError("extra records after scheduled calls")
    return model, groups


def interval(values):
    # Each draw samples whole prompts, never individual turns or arms.
    rng = random.Random(0)
    draws = [median(rng.choices(values, k=len(values))) for _ in range(10000)]
    cuts = quantiles(draws, n=40, method="inclusive")
    return [cuts[0], cuts[-1]]


def summarize(prompts, smoke):
    savings = {
        name: median(
            100 * (1 - p["mtp"]["wall_ms"] / p["serial"]["wall_ms"]) for p in pairs
        )
        for name, pairs in prompts.items()
    }
    values = list(savings.values())
    arms = {}
    for mode in ARMS:
        rows = [pair[mode] for pairs in prompts.values() for pair in pairs]
        arms[mode] = {
            "median_full_call_tps": median(
                1000 * r["tokens"] / r["wall_ms"] for r in rows
            ),
            "median_decode_tps": median(r["decode_tps"] for r in rows),
        }
    return {
        "prompts": len(values),
        "per_prompt_median_saving_pct": savings,
        "median_saving_pct": median(values),
        "arms": arms,
        "bootstrap_95_ci_pct": None if smoke else interval(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=argparse.FileType("r", encoding="utf-8"))
    protocol_args(parser)
    args = parser.parse_args()
    if args.tokens < 2 or args.rounds < 1:
        parser.error("need at least two tokens and one timed pair")
    try:
        model, groups = read_run(args, args.records)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "model": model,
                "tokens": args.tokens,
                "timed_pairs_per_prompt": args.rounds,
                "scope": "smoke only; not evidence" if args.smoke else "heldout",
                "cohorts": {k: summarize(v, args.smoke) for k, v in groups.items()},
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
