"""Validate complete receipts; summarize warmed pair ratios by prompt."""

import json
from pathlib import Path
from statistics import median

from ..titan2.cases import prompts


def report(arm):
    rows = [
        json.loads(line)
        for line in Path(__file__).with_name(arm + ".jsonl").read_text().splitlines()
    ]
    lengths = [31, 32, 33, 64, 95, 127, 128, 5]
    if rows[:8] != [
        {"rows": n, "state": True, "logits": True, "routes": True} for n in lengths
    ]:
        raise ValueError("failed or incomplete audit")
    calls = iter(rows[8:])
    checks = 0
    results = {"first": [], "wall": []}
    for j, (key, _) in enumerate(prompts()):
        pairs = []
        for turn in range(3):
            pair = {}
            for name in ("jet", arm)[:: 1 - 2 * ((turn + j) % 2)]:
                r = next(calls)
                if (r["case"], r["turn"], r["arm"]) != (key, turn, name) or not 0 < r[
                    "first"
                ] <= r["wall"]:
                    raise ValueError("bad call order or duration")
                pair[name] = r
                checks += 1
            if turn:
                pairs.append(pair)
        for k, values in results.items():
            values.append(median(100 * (1 - p[arm][k] / p["jet"][k]) for p in pairs))
    if next(calls, None) is not None:
        raise ValueError("unexpected calls")
    return dict(
        arm=arm,
        logits=sum(lengths) * 248320,
        routes=sum(lengths) * 40,
        state_bytes=8 * 30 * 32 * 128 * 128 * 4,
        mtp_calls=checks,
        **{
            k: {"median_saving": round(median(v), 3), "wins": sum(a > 0 for a in v)}
            for k, v in results.items()
        },
    )


if __name__ == "__main__":
    for arm in ("carry", "panel16"):
        print(json.dumps(report(arm)))
