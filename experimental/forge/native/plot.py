"""Regenerate the paired startup screen from per-turn measurements."""

import json
from pathlib import Path
from statistics import median

root = Path(__file__).parent
svg = [
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 335" role="img" aria-labelledby="title desc">
<title id="title">Hybrid startup time, direct and staged loading</title>
<desc id="desc">Five warmed pairs per model. Loading into HIP, not inference. Shorter bars are faster.</desc>
<rect width="900" height="335" rx="14" fill="#10141d"/>
<g fill="#f3f5fc" font-family="system-ui,sans-serif" font-size="15">
<text x="28" y="40" font-size="23" font-weight="bold">SHNF · time to resident model</text>
<text x="620" y="40" fill="#adc3df">■ Direct</text><text x="725" y="40" fill="#50e4bd">■ Staged</text>"""
]
for i, (key, name) in enumerate(
    zip("ACG", ("Qwen3.6 · 35B", "Qwen3.8 · 27B", "Qwen4 · 35B"), strict=True)
):
    warm, *rows, report = map(
        json.loads, (root / f"load{key}.jsonl").read_text().splitlines()
    )
    assert len(rows) == 5 and all(
        r[m]["ids"] == warm["direct"]["ids"]
        for r in [warm, *rows]
        for m in ("direct", "staged")
    )
    y = 78 + 76 * i
    svg.append(f'<text x="28" y="{y + 19}">{name}</text>')
    for j, (mode, color) in enumerate([("direct", "#adc3df"), ("staged", "#50e4bd")]):
        val = median(r[mode]["startup_ms"] for r in rows) / 1000
        w = 80 * val
        top = y + j * 26
        svg.append(
            f'<rect x="180" y="{top - 10}" width="{w:.2f}" height="17" rx="3" fill="{color}"/><text x="{190 + w:.2f}" y="{top + 4}" fill="{color}">{val:.2f} s</text>'
        )
    saving = median(
        100 * (1 - r["staged"]["startup_ms"] / r["direct"]["startup_ms"]) for r in rows
    )
    svg.append(
        f'<text x="858" text-anchor="end" y="{y + 19}" fill="#50e4bd" font-size="20">−{saving:.1f}%</text>'
    )
svg.append(
    '<text x="28" y="310" fill="#adc3df">gfx1151 · five warm pairs · median seconds and median paired savings · excludes generation</text></g></svg>'
)
(root.parents[2] / "assets/staging.svg").write_text("\n".join(svg) + "\n")
