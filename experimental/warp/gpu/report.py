"""Recompute the FRACTAL GPU screen. Positive savings mean lower wall time."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def records(label):
    return list(map(json.loads, (ROOT / (label + ".jsonl")).read_text().splitlines()))


def cost():
    data = records("cost")
    assert len(data) == 8
    for r in data:
        rows = r["ms"]
        assert len(rows) == 6 and len({tuple(row) for row in rows}) == 6
        one, two, tree = [
            median(row[k] for row in rows) for k in ("one", "two", "tree")
        ]
        saving = median(100 * (1 - row["tree"] / row["two"]) for row in rows)
        extra = median(100 * (row["tree"] / row["one"] - 1) for row in rows)
        print(
            f"| {r['pos']} | {r['nodes']} | {one:.2f} | {two:.2f} | {tree:.2f} | {saving:.2f}% | {extra:.2f}% |"
        )


def calls():
    for label in ("full", "leaf"):
        data = records(label)
        assert len(data) == 24
        for name in dict.fromkeys(r["fixture"] for r in data):
            rows = [r for r in data if r["fixture"] == name]
            assert len({r["sha256"] for r in rows}) == 1 and all(
                r["leaf"] == (label == "leaf") for r in rows
            )
            pairs = []
            for turn in range(3):
                arms = [r for r in rows if r["turn"] == turn]
                assert [r["tree"] for r in arms] == [bool(turn % 2), not bool(turn % 2)]
                if turn:
                    pairs.append({r["tree"]: r for r in arms})
            a, b = [median(p[k]["decode_tps"] for p in pairs) for k in [False, True]]
            saving = median(
                100 * (1 - p[True]["wall_ms"] / p[False]["wall_ms"]) for p in pairs
            )
            x, y = pairs[0][False], pairs[0][True]
            print(
                f"| {label} | {name} | {a:.2f} | {b:.2f} | {x['checks']} → {y['checks']} | {x['nodes']} → {y['nodes']} | {saving:+.2f}% |"
            )


def budget():
    data = records("budget")
    assert len(data) == 40
    for fixture in dict.fromkeys(r["fixture"] for r in data):
        group = [r for r in data if r["fixture"] == fixture]
        assert (
            len(
                {
                    (r["sha256"], r["hits"], r["trials"], r["checks"], r["calls"])
                    for r in group
                }
            )
            == 1
        )
        pairs = []
        for i in range(5):
            a, b = [r for r in group if r["turn"] == i]
            assert a["replay"] == bool(i % 2) and a["replay"] != b["replay"]
            if i:
                pairs.append({r["replay"]: r["wall_ms"] for r in (a, b)})
        base, replay = [median(p[k] for p in pairs) for k in (False, True)]
        share = median(100 * (1 - p[True] / p[False]) for p in pairs)
        print(
            f"| {fixture} | {group[0]['calls']} | {group[0]['checks']} | {base:.1f} | {replay:.1f} | {share:.2f}% |"
        )


def chart():
    data = records("cost")
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 395" role="img" aria-labelledby="title desc">
<title id="title">FRACTAL · cost of five-input candidate paths</title>
<desc id="desc">Verifying two paths in a shared tree costs less than two passes but more than one. The gap narrows with more shared ancestors.</desc>
<rect width="920" height="395" rx="16" fill="#10141d"/>
<g font-family="system-ui,sans-serif" font-size="15" fill="#ebeffa">
<text x="24" y="36" font-size="22" font-weight="bold">FRACTAL · verification time in milliseconds</text>
<text x="24" y="64" fill="#c3cee2">Radeon 8060S · Qwen4 · two five-input paths · lower is better · excludes drafting</text>
<text x="24" y="99" fill="#adc3df">■ One path</text><text x="180" y="99" fill="#50e4bd">■ Tree + commit</text><text x="380" y="99" fill="#f9b475">■ Two separate paths</text>"""
    ]
    for panel, pos in enumerate((256, 1792)):
        x = 24 + 448 * panel
        svg.append(
            f'<text x="{x}" y="138" font-weight="bold">{pos:,} prior tokens</text>'
        )
        for i, r in enumerate(row for row in data if row["pos"] == pos):
            y = 155 + 56 * i
            svg.append(f'<text x="{x}" y="{y + 23}">{r["split"]} shared</text>')
            for j, (key, color) in enumerate(
                (("one", "#adc3df"), ("tree", "#50e4bd"), ("two", "#f9b475"))
            ):
                v = median(row[key] for row in r["ms"])
                w = v * 3.8
                top = y + j * 15
                svg.append(
                    f'<rect x="{x + 85}" y="{top}" width="{w:.2f}" height="10" rx="2" fill="{color}"/><text x="{x + 92 + w:.2f}" y="{top + 10}" font-size="13" fill="{color}">{v:.1f}</text>'
                )
    svg.append("</g></svg>")
    (ROOT.parents[2] / "assets/fractal.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    cases = records("verify")
    assert len(cases) == 16
    print(
        "tree logits",
        sum(r["nodes"] for r in cases) * 248320,
        "follow-ups",
        sum(r["compactions"] * 11 for r in cases) * 248320,
    )
    cost()
    calls()
    budget()
    chart()
