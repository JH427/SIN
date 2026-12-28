"""Recompute the dense 27B paired APEX report from the released records."""

import json
from pathlib import Path
from statistics import median

from experimental.heldout.report import interval


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    summary = rows.pop()
    if (
        len(rows) != 180
        or not summary["compare_twin"]
        or summary["max_outputs"] != 16
        or summary["rounds"] != 5
        or summary["prompts"] != 30
    ):
        raise ValueError(
            "expected 30 prompt pairs, each with one warmup and five measured turns"
        )
    results = {}
    for metric in ("first_ms", "wall_ms"):
        savings = []
        control = []
        candidate = []
        for i in range(30):
            case = rows[6 * i : 6 * i + 6]
            ref = case[0]["arms"]["ordinary"]["ids"]
            deltas = []
            for turn, r in enumerate(case):
                order = ["ordinary", "early"][:: 1 if (turn + i) % 2 == 0 else -1]
                if (
                    r["case"] != f"code-{i + 1:02}"
                    or r["turn"] != turn
                    or r["order"] != order
                    or r["prompt_tokens"] != case[0]["prompt_tokens"]
                ):
                    raise ValueError("schedule changed")
                if any(r["arms"][mode]["ids"] != ref for mode in order):
                    raise ValueError("greedy divergence")
                if turn:
                    a = r["arms"]["ordinary"][metric]
                    b = r["arms"]["early"][metric]
                    control.append(a)
                    candidate.append(b)
                    deltas.append(100 * (1 - b / a))
            savings.append(median(deltas))
        if median(savings) != summary["median_paired_saving_pct"][metric]:
            raise ValueError("mismatched report")
        results[metric] = {
            "ordinary_ms": median(control),
            "twin_early_ms": median(candidate),
            "median_saving_pct": median(savings),
            "bootstrap_95_ci_pct": interval(savings),
            "wins": sum(x > 0 for x in savings),
        }
    return results


if __name__ == "__main__":
    print(json.dumps(summarize(Path(__file__).with_name("dense27.jsonl")), indent=2))
