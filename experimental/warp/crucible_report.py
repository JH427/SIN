"""Validate a complete CRUCIBLE run before reporting paired costs. CPU only."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .crucible import ARMS, VOCAB, order

CASES = ("cache", "story", "orders", "assignments")
RECORDS = Path(__file__).with_name("crucible_results") / "screen.jsonl"


def check(condition):
    if not condition:
        raise ValueError("missing, reordered or inconsistent CRUCIBLE records")


def summarize(rows):
    records = iter(rows)

    def get(**fields):
        r = next(records, None)
        check(r is not None and all(r.get(k) == v for k, v in fields.items()))
        return r

    for bits in (8, 6):
        get(bits=bits, bytes=VOCAB * (128 + 256 * bits))
    for arm in ARMS:
        get(arm=arm, positions=210, exact=True)
    quality = get(arm="coarse", positions=210)
    check(0 <= quality["winners"] <= 210 and math.isfinite(quality["mean_kl"]))
    head = {}
    for n in range(1, 7):
        names = ["jet", "pair", "coarse"]
        if n in (1, 6):
            names.append("twin")
        samples = {name: [] for name in names}
        for turn in range(1 + 2 * len(names)):
            for i in range(len(names)):
                arm = names[(turn + i) % len(names)]
                ms = get(n=n, arm=arm, turn=turn)["projection_ms"]
                check(0 < ms < math.inf)
                if turn:
                    samples[arm].append(ms)
        head[n] = {arm: median(values) for arm, values in samples.items()}
    calls = {}
    for case in CASES:
        baseline = None
        trials = []
        for turn in range(5):
            batch = {}
            for arm in order(turn):
                r = get(case=case, arm=arm, turn=turn)
                key = (r["sha256"], r["hits"], r["trials"])
                baseline = baseline or key
                check(
                    key == baseline
                    and 0 <= r["hits"] <= r["trials"]
                    and 0 < r["first_ms"] < r["wall_ms"] < math.inf
                )
                batch[arm] = r["wall_ms"]
            if turn:
                trials.append(batch)
        diff = get(case=case, arm="coarse")["first_difference"]
        check(diff is None or 0 <= diff < 64)
        calls[case] = {
            "wall_ms": {a: median(t[a] for t in trials) for a in ARMS},
            "saving_pct": {
                a: median(100 * (1 - t[a] / t["jet"]) for t in trials) for a in ARMS
            },
            "coarse_first_difference": diff,
        }
    check(next(records, None) is None)
    return {"projection_ms": head, "calls": calls, "coarse": quality}


def chart(result):
    # Different axes: individual kernel cost on the left, end-to-end on the right.
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 382" role="img" aria-labelledby="title desc">',
        '<title id="title">CRUCIBLE · Qwen4 on Strix Halo</title>',
        '<desc id="desc">Warm output projection timings and paired whole-request savings relative to Jet. Positive percentages are faster. Approximate Q6 is excluded from speed comparisons.</desc>',
        '<rect width="960" height="382" rx="16" fill="#101722"/>',
        '<g font-family="system-ui,sans-serif" fill="#e6edf5">',
    ]

    def text(x, y, value, size=14, color="#e6edf5"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{value}</text>'
        )

    text(26, 36, "CRUCIBLE   /   Qwen4-35B   ·   Radeon 8060S", 21)
    text(26, 65, "Output projection · median ms", 16)
    text(485, 65, "Complete request · paired median saving vs Jet", 16)
    colors = {
        "jet": "#aabbd1",
        "pair": "#54d9d2",
        "vector": "#e9bc74",
        "both": "#beabff",
    }
    for i, (arm, label) in enumerate(zip(ARMS, ["Jet", "Pair Q8", "VECTOR", "Both"])):
        text(26 + i * 103, 94, label, 14, colors[arm])
    for i, arm in enumerate(ARMS[1:]):
        text(640 + 100 * i, 94, arm.upper(), 14, colors[arm])
    for i, (n, row) in enumerate(result["projection_ms"].items()):
        y = 114 + 36 * i
        text(26, y + 13, f"{n} row" + ("s" if n > 1 else ""))
        for j, arm in enumerate(ARMS[:2]):
            width = (
                290
                * row[arm]
                / max(r[a] for r in result["projection_ms"].values() for a in ARMS[:2])
            )
            color = colors[arm]
            svg.append(
                f'<rect x="89" y="{y + 12 * j}" width="{width:.2f}" height="9" rx="2" fill="{color}"/>'
            )
            text(97 + width, y + 9 + 12 * j, f"{row[arm]:.3f}", 11, color)
    for i, (case, data) in enumerate(result["calls"].items()):
        y = 136 + 43 * i
        text(485, y, case.capitalize(), 16)
        for j, arm in enumerate(ARMS[1:]):
            text(640 + 100 * j, y, f"{data['saving_pct'][arm]:+.2f}%", 16, colors[arm])
    text(
        485,
        296,
        "Positive = faster. Four familiar prompts, 64 output IDs.",
        14,
        "#aabbd1",
    )
    text(485, 318, "Screen only · no change to shipping defaults.", 14, "#aabbd1")
    text(
        26,
        360,
        "Separate Q6 quality check: "
        + str(result["coarse"]["winners"])
        + "/210 forced winners matched. Not included above.",
        15,
        "#e9bc74",
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", nargs="?", type=Path, default=RECORDS)
    p.add_argument("--svg", type=Path)
    args = p.parse_args()
    data = summarize(map(json.loads, args.path.read_text().splitlines()))
    if args.svg:
        args.svg.write_text(chart(data))
    print(json.dumps(data, indent=2))
