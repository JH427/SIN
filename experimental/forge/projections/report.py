"""Regenerate the Qwen4 projection chart and check the paired screens."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def pairs(name):
    head, *data = map(json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines())
    assert head["positions"] == 223 and len(head["sha256"]) == 64
    assert [r["turn"] for r in data] == list(range(3 if name == "long" else 6))
    for r in data:
        assert all(
            r["bulk"][key] == r["quad"][key] for key in ("ids", "hits", "trials")
        )
    for key in ("prefill_ms", "wall_ms", "decode_tps"):
        old, new = ([r[variant][key] for r in data[1:]] for variant in ("bulk", "quad"))
        reduction = median(100 * (1 - b / a) for a, b in zip(old, new, strict=True))
        print(
            name, key, round(median(old), 2), round(median(new), 2), round(reduction, 2)
        )


def chart():
    profiles = [
        json.loads((ROOT / f"{name}.json").read_text()) for name in ("bulk", "quad")
    ]
    names = [
        "Q8 projections",
        "Routed products",
        "Other projections",
        "Recurrent update",
        "Attention",
        "Other",
    ]
    colors = ["#51e2c0", "#ffb279", "#8fb2fa", "#c5a0fe", "#e582a6", "#b9c4d8"]
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 367" role="img" aria-labelledby="title desc">
<title id="title">Qwen4 · GPU kernel time by operation</title>
<desc id="desc">Single 4,096-token prefill. Compare summed kernel time by family before and after activation sharing.</desc>
<rect width="940" height="367" rx="16" fill="#10141d"/>
<g fill="#f3f5fc" font-family="system-ui,sans-serif" font-size="15">
<text x="26" y="38" font-size="22" font-weight="bold">Qwen4 · where the GPU spends time</text>
<text x="26" y="67" fill="#c3cee2">Radeon 8060S · 4,096 prompt IDs · summed kernel seconds, lower is better</text>"""
    ]
    limit = max(sum(r["ns"] for r in data.values()) for data in profiles)
    for i, profile in enumerate(profiles):
        label = ["Bulk 128", "Quad 128"][i]
        x = 124
        y = 94 + 52 * i
        total = sum(r["ns"] for r in profile.values())
        print(label, sum(r["calls"] for r in profile.values()), total / 1e9)
        svg.append(f'<text x="26" y="{y + 21}">{label}</text>')
        for name, color in zip(names, colors, strict=True):
            value = profile[name]["ns"]
            w = 695 * value / limit
            print(
                name,
                profile[name]["calls"],
                round(value / 1e9, 3),
                round(100 * value / total, 2),
            )
            svg.append(
                f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="32" fill="{color}"/>'
            )
            x += w
        svg.append(f'<text x="{x + 12:.2f}" y="{y + 21}">{total / 1e9:.2f} s</text>')
    for i, (name, color) in enumerate(zip(names, colors, strict=True)):
        x = 26 + (i % 3) * 302
        y = 221 + (i // 3) * 54
        values = " → ".join(f"{r[name]['ns'] / 1e9:.2f} s" for r in profiles)
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}">■ {name}</text><text x="{x + 18}" y="{y + 21}">{values}</text>'
        )
    svg.append(
        '<text x="26" y="338" fill="#c3cee2">rocprofv3 · one trace per build · same weights and inputs · not wall time or physical memory traffic</text></g></svg>'
    )
    (ROOT.parents[2] / "assets/projections.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    for name in ("A", "G", "C", "long"):
        pairs(name)
    chart()
