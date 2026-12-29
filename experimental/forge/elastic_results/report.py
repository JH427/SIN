"""Offline paired summary. Results are fixed-length, not EOS-terminated."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def rows(path, count=256):
    data = list(map(json.loads, path.read_text().splitlines()))
    for fixture in dict.fromkeys(r["fixture"] for r in data):
        group = [r for r in data if r["fixture"] == fixture]
        assert len({r["sha256"] for r in group}) == 1
        assert all(
            r["reused"] == 0
            and r["count"] == count
            and r["width"] == 4
            and r["tile"] == 128
            for r in group
        )
        pairs = []
        for turn in range(3):
            a = [r for r in group if r["turn"] == turn]
            assert [r["banks"] for r in a] == ([16, 6] if turn == 1 else [6, 16])
            if turn:
                pairs.append({r["banks"]: r for r in a})

        def value(key, arm, pairs=pairs):
            return median(p[arm][key] for p in pairs)

        def speed(arm):
            return value("decode_tps", arm)

        saving = median(100 * (1 - p[16]["wall_ms"] / p[6]["wall_ms"]) for p in pairs)
        calls = count - 1 - value("hits", 6)
        expanded = value("checks", 16)
        assert expanded == count - 1 - value("hits", 16)
        yield (
            group[0]["arch"],
            fixture,
            speed(6),
            speed(16),
            calls,
            expanded,
            value("extended", 16),
            saving,
        )


def chart(records):
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 548" role="img" aria-labelledby="title desc">
<title id="title">Elastic verification on two 35B hybrid models</title>
<desc id="desc">Median decode rates across four fixed-length fixtures. The largest change is on Qwen4 repeated assignments.</desc>
<rect width="940" height="548" rx="16" fill="#10141d"/>
<g font-family="system-ui,sans-serif" fill="#ebeffa" font-size="15">
<text x="24" y="35" font-size="22" font-weight="bold">Elastic verification · decode IDs/s</text>
<text x="610" y="35" fill="#adc3df">■ Fixed width 4</text><text x="765" y="35" fill="#50e4bd">■ Elastic 4–15</text>
<text x="24" y="65" fill="#c3cee2">Radeon 8060S · 256 forced outputs · two warmed pairs · longer bars are faster</text>"""
    ]
    for i, (arch, fixture, base, wide, *_) in enumerate(records):
        y = 95 + i * 51 + (i // 4) * 15
        if i % 4 == 0:
            label = "Qwen4" if arch == "qwen4exp" else "Qwen3.6"
            svg.append(f'<text x="24" y="{y + 13}" font-weight="bold">{label}</text>')
        svg.append(f'<text x="118" y="{y + 13}">{fixture.title()}</text>')
        for j, (val, color) in enumerate(((base, "#adc3df"), (wide, "#50e4bd"))):
            top = y + j * 19
            w = val * 3.7
            svg.append(
                f'<rect x="245" y="{top - 9}" width="{w:.2f}" height="14" rx="3" fill="{color}"/><text x="{255 + w:.2f}" y="{top + 3}" fill="{color}">{val:.2f}</text>'
            )
    svg.append(
        '<text x="24" y="525" fill="#c3cee2">Experimental only · extra 600 MiB of recurrent state · greedy IDs checked against serial generation</text></g></svg>'
    )
    (ROOT.parents[2] / "assets/elastic.svg").write_text("\n".join(svg) + "\n")


def main():
    chart([v for name in ("qwen36", "qwen4") for v in rows(ROOT / (name + ".jsonl"))])
    print(
        "| Model | Fixture | Fixed IDs/s | Elastic IDs/s | Target calls | Extended | Full time saved |"
    )
    print("|---|---|---:|---:|---:|---:|---:|")
    for name in ("qwen36", "qwen4", "long"):
        for arch, fixture, base, wide, old, new, ext, saving in rows(
            ROOT / (name + ".jsonl"), 1024 if name == "long" else 256
        ):
            if name == "long":
                fixture += " (1024)"
            print(
                f"| {arch} | {fixture} | {base:.2f} | {wide:.2f} | {old:g} → {new:g} | {ext:g} | {saving:+.2f}% |"
            )


if __name__ == "__main__":
    main()
