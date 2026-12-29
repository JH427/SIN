"""Validate balanced rounds and summarize full-call comparisons without a GPU."""

import json
from pathlib import Path
from statistics import median

from hybrid.inspect_model import require

from .ignition import ARMS, order

ROOT = Path(__file__).parent / "results"


def summarize(path):
    rows = list(map(json.loads, path.read_text().splitlines()))
    for fixture in dict.fromkeys(r["fixture"] for r in rows):
        runs = [r for r in rows if r["fixture"] == fixture]
        require(
            len(runs) == 20
            and len({(r["sha256"], r["input"], r["count"]) for r in runs}) == 1,
            "incomplete or mixed inputs",
        )
        timed = []
        for turn in range(5):
            calls = [r for r in runs if r["turn"] == turn]
            require(tuple(r["arm"] for r in calls) == order(turn), "unbalanced order")
            if turn:
                timed.append({r["arm"]: r for r in calls})
        for a, b in (ARMS[:2], ARMS[2:]):
            require(
                len(
                    {
                        (r["hits"], r["trials"], r["checks"], r["workspace"])
                        for r in runs
                        if r["arm"] in (a, b)
                    }
                )
                == 1,
                "arm drift",
            )

        def saving(base, rounds=timed):
            return median(
                100 * (1 - p["ignition"]["wall_ms"] / p[base]["wall_ms"])
                for p in rounds
            )

        rates = [median(p[a]["decode_tps"] for p in timed) for a in ARMS]
        yield fixture, runs[0]["count"], rates, [saving(arm) for arm in ARMS[:-1]]


def coverage():
    records = list(map(json.loads, (ROOT / "tree.jsonl").read_text().splitlines()))
    require(len(records) == 4, "incomplete replay")
    for r in records:
        depths = [r.get(f"weak_depth_{i}", 0) for i in range(1, 5)]
        require(
            sum(depths) == r["forks"]
            and sum((8 - i) * n for i, n in enumerate(depths))
            == r["weak_unique_proposals"],
            "branch count mismatch",
        )
    for key in (
        "forks",
        "extra_ids",
        "second_matches",
        "weak_extra_ids",
        "weak_unique_proposals",
        "weak_wins",
    ):
        print(key, sum(r[key] for r in records))


def main():
    coverage()
    rows = [
        v for file in ("screen", "long") for v in summarize(ROOT / (file + ".jsonl"))
    ]
    require(len(rows) == 5, "missing results")
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 420" role="img" aria-labelledby="title desc">
<title id="title">IGNITION · Qwen4 four-way experiment</title>
<desc id="desc">Median generated IDs per second after the first token for Quad, Jet, Elastic and their combination.</desc>
<rect width="940" height="420" rx="16" fill="#10141d"/>
<g font-family="system-ui,sans-serif" fill="#ebeffa" font-size="15">
<text x="25" y="36" font-size="22" font-weight="bold">WARP / IGNITION · Qwen4 decode IDs/s</text>
<text x="25" y="64" fill="#c3cee2">Radeon 8060S · identical output IDs · four balanced rounds after warmup · higher is better</text>"""
    ]
    for j, arm in enumerate(ARMS):
        svg.append(
            f'<text x="{260 + 165 * j}" y="104" font-weight="bold">{arm.title()}</text>'
        )
    for i, (label, n, rates, savings) in enumerate(rows):
        print(
            "|",
            label,
            n,
            "|",
            " | ".join(
                [*(f"{v:.2f}" for v in rates), *(f"{v:+.2f}%" for v in savings)]
            ),
            "|",
        )
        y = 140 + 49 * i
        svg.append(f'<text x="25" y="{y + 4}">{label.title()} · {n}</text>')
        for j, v in enumerate(rates):
            x = 260 + 165 * j
            color = "#50e4bd" if v == max(rates) else "#adc3df"
            svg.append(
                f'<text x="{x}" y="{y}" fill="{color}">{v:.2f}</text><rect x="{x}" y="{y + 8}" width="{v * 0.78:.2f}" height="6" rx="3" fill="{color}"/>'
            )
    svg.append(
        '<text x="25" y="391" fill="#c3cee2">Fixed output lengths · the 512-ID follow-up repeats the assignments prompt · not an external comparison</text></g></svg>'
    )
    (ROOT.parents[2] / "assets/ignition.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    main()
