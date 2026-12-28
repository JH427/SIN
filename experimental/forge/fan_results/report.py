"""Verify recorded AB/BA samples and draw the target-window comparison."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def records(label):
    return list(map(json.loads, (ROOT / (label + ".jsonl")).read_text().splitlines()))


def values(samples):
    return [round(median(r[k] for r in samples), 2) for k in samples[0]]


def windows():
    data = records("windows")
    assert len(data) == 7
    print("logits", sum((r["rows"] + 1) * 248320 for r in data))
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 420" role="img" aria-labelledby="title desc">
<title id="title">Qwen4 · sparse attention head sharing</title>
<desc id="desc">Elapsed milliseconds per 128-token target window. Compare Quad's original attention with four query heads per block.</desc>
<rect width="920" height="420" rx="16" fill="#10141d"/>
<g font-family="system-ui,sans-serif" font-size="15" fill="#f3f5fc">
<text x="25" y="37" font-size="22" font-weight="bold">Qwen4 · 128-token target windows</text>
<text x="552" y="36" fill="#adc3df">■ Original Quad</text><text x="718" y="36" fill="#50e4bd">■ Shared K/V</text>
<text x="25" y="68" fill="#c3cee2">Radeon 8060S · milliseconds, lower is better · same starting state and selected positions</text>"""
    ]
    for i, r in enumerate(a for a in data if a["target_ms"]):
        rows = r["target_ms"]
        assert len(rows) == 6 and len({tuple(x) for x in rows}) == 6
        y = 107 + i * 73
        svg.append(
            f'<text x="25" y="{y + 4}">{r["pos"]:,} prior</text><text x="25" y="{y + 24}" fill="#c3cee2">tokens</text>'
        )
        saving = median(100 * (1 - a["quad"] / a["control"]) for a in rows)
        for j, (arm, color) in enumerate([("control", "#adc3df"), ("quad", "#50e4bd")]):
            val = median(a[arm] for a in rows)
            w = val * 1.35
            top = y + 24 * j
            svg.append(
                f'<rect x="147" y="{top - 11}" width="{w:.2f}" height="17" rx="3" fill="{color}"/><text x="{w + 157:.2f}" y="{top + 3}" fill="{color}">{val:.1f} ms</text>'
            )
        svg.append(
            f'<text x="890" text-anchor="end" y="{y + 15}" font-size="19" fill="#50e4bd">−{saving:.2f}%</text>'
        )
        print(r["pos"], values(rows), round(saving, 2))
    svg.append(
        '<text x="25" y="394" fill="#c3cee2">Six orders · median target time and median paired reduction · excludes history construction and restore</text></g></svg>'
    )
    (ROOT.parents[2] / "assets/fan.svg").write_text("\n".join(svg) + "\n")


def whole():
    data = records("whole")
    assert (
        len(data) == 6
        and len({(tuple(r["ids"]), r["hits"], r["trials"]) for r in data}) == 1
    )
    for key in ("prefill_ms", "wall_ms", "decode_tps"):
        rows = [{r["arm"]: r[key] for r in data if r["turn"] == i} for i in [1, 2]]
        print(
            key,
            "control then quad",
            *[round(median(r[k] for r in rows), 2) for k in ("control", "quad")],
            round(median(100 * (1 - r["quad"] / r["control"]) for r in rows), 2),
        )


def layouts():
    for name in ("layoutA", "layoutG"):
        head, *rows = records(name)
        assert head["mismatched_words"] == 0 and len(rows) == 5
        for kind in ["8", "208", "209", "210"]:
            print(
                name,
                kind,
                *[
                    round(median(r["arms"][kind][i] for r in rows[1:]), 2)
                    for i in range(3)
                ],
            )


if __name__ == "__main__":
    windows()
    whole()
    layouts()
