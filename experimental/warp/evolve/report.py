"""Recompute survival from ordered receipts, rejecting incomplete trials."""

import json
from pathlib import Path
from statistics import median

from .search import SEED, candidates, scores


def audit(rows):
    data = iter(rows)
    calls = 0

    def evaluate(stage, arms, names):
        nonlocal calls
        rounds = []
        for j, label in enumerate(names):
            for t in range(3):
                order = list(range(len(arms)))
                order = order[j % len(arms) :] + order[: j % len(arms)]
                if t == 2:
                    order.reverse()
                times = [None] * len(arms)
                for i in order:
                    r = next(data)
                    calls += 1
                    if (r["stage"], r["case"], r["turn"], tuple(r["policy"])) != (
                        stage,
                        label,
                        t,
                        arms[i],
                    ) or not (
                        0 < r["wall"] < 1e6
                        and r["checks"] + r["hits"] == 95
                        and 0 <= r["hits"] <= r["trials"]
                    ):
                        raise ValueError("invalid receipt")
                    times[i] = r["wall"]
                if t:
                    rounds.append(times)
        return rounds

    parent = SEED
    for stage in (0, 1):
        arms = candidates(stage, parent)
        values = scores(arms, evaluate(stage, arms, ["cache", "assignments"]))
        parent = arms[values.index(max(values))]
        if next(data) != {"elite": list(parent), "ratios": values}:
            raise ValueError("selection mismatch")
    result = None
    cases = {}
    if parent != SEED:
        names = ["stacks", "code", "prose", "language"]
        pairs = evaluate(2, [SEED, parent], names)
        values = [100 * (1 - b / a) for a, b in pairs]
        result = median(values)
        cases = {
            name: round(median(values[2 * i : 2 * i + 2]), 3)
            for i, name in enumerate(names)
        }
    if (
        next(data) != {"final": list(parent), "median_saving": result}
        or next(data, None) is not None
    ):
        raise ValueError("incomplete final")
    return {"calls": calls, "policy": parent, "paired_saving": result, "by_case": cases}


if __name__ == "__main__":
    print(
        json.dumps(
            audit(
                map(
                    json.loads,
                    Path(__file__).with_name("run.jsonl").read_text().splitlines(),
                )
            )
        )
    )
