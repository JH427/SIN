"""Offline paired, whole-prompt analysis for the fixed candidate pool study."""

import argparse
import json
import random
from pathlib import Path

from hybrid.inspect_model import require

from .__main__ import BUDGETS, NAMES, ROOTS
from .cases import CASES

RECORDS = Path(__file__).with_name("coverage.jsonl")


def read(path=RECORDS):
    data = {d: [] for d in CASES}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        d = r["domain"]
        n = r["nextn"]
        require(
            d in data
            and r["index"] == len(data[d])
            and set(r) == {"index", "domain", "nextn", *NAMES},
            "bad case or extra fields",
        )
        require(type(n) is int and 0 <= n <= 4 * ROOTS, "bad baseline")
        for policy in NAMES:
            prev = [0, 0, 0]
            require(len(r[policy]) == len(BUDGETS), "missing budget")
            for values in r[policy]:
                ceiling, kept, complete = values
                require(
                    all(
                        type(v) is int and v >= p
                        for p, v in zip(prev, values, strict=True)
                    )
                    and 4 * complete <= ceiling <= 3 * ROOTS + complete <= 4 * ROOTS
                    and kept <= min(ceiling, n)
                    and kept >= n + ceiling - 4 * ROOTS,
                    "invalid or nonmonotone coverage",
                )
                prev = values
        data[d].append(r)
    require(all(len(group) == 30 for group in data.values()), "incomplete pilot")
    return data


def interval(values):
    ordered = sorted(values)
    return [round(ordered[int(p * len(ordered))], 4) for p in (0.025, 0.975)]


def summary(group, draws):
    base = [r["nextn"] for r in group]
    n = sum(base)
    require(n > 0, "no matches")
    result = {"nextn": n, "max": 4 * ROOTS * len(group)}
    for policy in NAMES:
        result[policy] = {}
        for j, k in enumerate(BUDGETS):
            a, b, c = zip(*(r[policy][j] for r in group))
            x, y = sum(a), sum(b)
            item = {
                "ceiling": x,
                "preserved": y,
                "complete": sum(c),
                "ratio": round(x / n, 4),
                "retention": round(y / n, 5),
                "pass": 10 * x >= 11 * n and 100 * y >= 99 * n,
            }
            if draws:
                ratios = []
                retained = []
                for ids, denom in draws:
                    ratios.append(sum(a[i] for i in ids) / denom)
                    retained.append(sum(b[i] for i in ids) / denom)
                item.update(ratio_ci=interval(ratios), retention_ci=interval(retained))
            result[policy][k] = item
    return result


def report(data, reps=5000):
    rng = random.Random(427)
    out = {}
    for domain, group in data.items():
        draws = []
        for _ in range(reps):
            ids = rng.choices(range(len(group)), k=len(group))
            denom = sum(group[i]["nextn"] for i in ids)
            require(denom > 0, "undefined bootstrap ratio")
            draws.append((ids, denom))
        out[domain] = summary(group, draws)
    out["pooled"] = summary([row for group in data.values() for row in group], [])
    out["eligible"] = [
        [policy, k]
        for policy in NAMES
        for k in BUDGETS
        if all(out[d][policy][k]["pass"] for d in data)
    ]
    return out


def chart(result):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 690" role="img" aria-labelledby="chart-title desc">',
        '<title id="chart-title">GHOST II: How much of NextN survives a vocabulary filter?</title>',
        '<desc id="desc">Percent of correctly drafted prefix IDs still in each candidate pool before the first omission. Four domains, 30 prompts each. Not speed or accuracy of a new model.</desc>',
        '<rect width="1024" height="690" rx="18" fill="#101522"/>',
        '<g font-family="system-ui,sans-serif" fill="#e5edf9">',
    ]

    def text(x, y, label, size=14, color="#e5edf9", anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{label}</text>'
        )

    text(32, 36, "SIN  /  WARP III     •     GHOST II    /    QWEN4", 14, "#72e1cc")
    text(32, 72, "How much of NextN survives a vocabulary filter?", 29)
    text(
        32,
        101,
        "Correct prefix IDs retained (%)   ·   30 prompts per panel   ·   equal unique ID budgets   ·   green ≥ 99% before rounding",
        15,
        "#afbed7",
    )
    for idx, d in enumerate(CASES):
        left = 32 + idx % 2 * 493
        y = 146 + idx // 2 * 249
        group = result[d]
        title = {
            "language": "Multilingual",
            "structured": "Structured",
            "code": "Code",
            "prose": "Prose",
        }[d]
        text(left, y, title, 19)
        text(
            left + 457,
            y,
            f"NextN: {group['nextn']:,} / {group['max']:,}",
            14,
            "#afbed7",
            "end",
        )
        for j, k in enumerate(BUDGETS):
            text(left + 124 + j * 51, y + 26, f"{k // 1024}K", 13, "#afbed7", "middle")
        for i, name in enumerate(NAMES):
            row = y + 53 + i * 32
            text(left, row, name.title())
            for j, k in enumerate(BUDGETS):
                a = group[name][k]
                v = a["preserved"] / group["nextn"]
                x = left + 100 + j * 51
                color = (
                    "#116854"
                    if v >= 0.99
                    else "#36508b"
                    if v >= 0.9
                    else "#563c68"
                    if v >= 0.7
                    else "#773340"
                )
                svg.append(
                    f'<rect x="{x}" y="{row - 19}" width="48" height="28" rx="4" fill="{color}"/>'
                )
                text(x + 24, row, f"{v * 100:.1f}", 13, "#ffffff", "middle")
    text(
        32,
        640,
        "A missing ID also removes the rest of that draft. This filter does not rerank or regenerate tokens.",
        15,
    )
    text(
        32,
        666,
        "Diagnostic only  /  Not throughput  /  Synthetic prompts  /  Frozen target  /  32 overlapping positions per prompt",
        14,
        "#afbed7",
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path, nargs="?", default=RECORDS)
    cli.add_argument("--svg", type=Path)
    args = cli.parse_args()
    result = report(read(args.path))
    if args.svg:
        args.svg.write_text(chart(result))
    print(json.dumps(result, indent=2))
