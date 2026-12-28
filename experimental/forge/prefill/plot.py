"""Two different screens; show only the exact 273-token pairs here."""

import json
from pathlib import Path
from statistics import median

root = Path(__file__).parent
svg = [
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 910 359" role="img" aria-labelledby="title desc">
<title id="title">Exact hybrid prefill · 16 vs 128 positions</title>
<desc id="desc">Time in milliseconds; lower is better. Median savings were 22.71, 19.75 and 5.05 percent.</desc>
<rect width="910" height="359" rx="16" fill="#10141d"/>
<g fill="#f3f5fc" font-family="system-ui,sans-serif" font-size="15">
<text x="26" y="38" font-size="22" font-weight="bold">SIN · time to first ID</text>
<text x="587" y="38" fill="#adc3df">■ 16 rows</text><text x="727" y="38" fill="#50e4bd">■ 128 rows</text>
<text x="26" y="67" fill="#adc3df">Same 273 input IDs · milliseconds, lower is better · exact FP32 path</text>"""
]
for i, (key, name) in enumerate(
    [("A", "Qwen3.6 · 35B"), ("G", "Qwen4 · 35B"), ("C", "Qwen3.8 · 27B")]
):
    result = json.loads((root / f"{key}.jsonl").read_text().splitlines()[1])
    pairs = result["samples"]
    assert len(pairs) == 5 and result["inputs"] == 273
    y = 105 + i * 74
    svg.append(f'<text x="26" y="{y + 17}">{name}</text>')
    for j, (tile, color) in enumerate([("16", "#adc3df"), ("128", "#50e4bd")]):
        val = median(p[tile][0] for p in pairs)
        w = val * 0.124
        top = y + 25 * j
        svg.append(
            f'<rect x="177" y="{top - 10}" width="{w:.2f}" height="17" rx="3" fill="{color}"/><text x="{188 + w:.2f}" y="{top + 4}" fill="{color}">{val:,.0f} ms</text>'
        )
    saving = result["prefill_saving_pct"]
    svg.append(
        f'<text x="875" text-anchor="end" y="{y + 17}" fill="#50e4bd" font-size="19">−{saving:.2f}%</text>'
    )
svg.append(
    '<text x="26" y="332" fill="#adc3df">gfx1151 · five alternating warmed pairs · median latency and median paired saving · no prefix reuse</text></g></svg>'
)
(root.parents[2] / "assets/prefill.svg").write_text("\n".join(svg) + "\n")
