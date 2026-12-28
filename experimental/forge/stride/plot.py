"""Paired panels keep prompt processing visible next to live decode."""

import json
from pathlib import Path

root = Path(__file__).parent
rows = [
    v
    for v in map(json.loads, (root / "contexts.jsonl").read_text().splitlines())
    if v["width"] == 4
]
svg = [
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 930 362" role="img" aria-labelledby="title desc">
<title id="title">Qwen4 · long-context MTP screen</title>
<desc id="desc">SIN decodes faster on three ledger prompts but Vulkan processes each prompt much faster. At 16K the outputs differ.</desc>
<rect width="930" height="362" rx="14" fill="#10141d"/>
<g fill="#ecf3ff" font-family="system-ui,sans-serif" font-size="15">
<text x="26" y="38" font-size="22" font-weight="bold">Qwen4 · long-context MTP</text>
<text x="597" y="38" fill="#adc3df">■ Vulkan b13097</text><text x="785" y="38" fill="#50e4bd">■ SIN</text>
<text x="26" y="78">Prompt IDs</text><text x="150" y="78">Prefill · seconds ↓</text><text x="536" y="78">Decode · tokens/s ↑</text>"""
]
for i, r in enumerate(rows):
    y = 104 + i // 2 * 66 + i % 2 * 25
    if not i % 2:
        svg.append(f'<text x="26" y="{y + 19}">{r["input"]:,}</text>')
    color = "#adc3df" if r["engine"] == "Vulkan" else "#50e4bd"
    for x, value, scale in [
        (150, r["prefill_ms"] / 1000, 3.65),
        (536, r["decode_tps"], 2.45),
    ]:
        w = value * scale
        svg.append(
            f'<rect x="{x}" y="{y - 9}" width="{w:.1f}" height="16" rx="3" fill="{color}"/><text x="{x + w + 9:.1f}" y="{y + 5}" fill="{color}">{value:.2f}</text>'
        )
svg.append("""<text x="26" y="313" fill="#adc3df">One pass each · 32 outputs · width 4 · no reuse · internal engine clocks, not end-to-end latency.</text>
<text x="26" y="340" fill="#adc3df">At 16,321 IDs the MTP outputs differ. SIN matches ordinary Vulkan on all three inputs.</text></g></svg>""")
(root.parents[2] / "assets/contexts4.svg").write_text("\n".join(svg) + "\n")
