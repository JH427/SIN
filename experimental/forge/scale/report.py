"""Summarize warm runs and check published IDs. No GPU or model required."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def read(label):
    return list(map(json.loads, (ROOT / f"{label}.jsonl").read_text().splitlines()))


def metrics(rows, ms="wall_ms"):
    return [median(r[k] for r in rows) for k in ("prefill_ms", "decode_tps", ms)]


def exact(label):
    rows = read(label)
    forced = rows[:3]
    samples = rows[3:]
    assert [r["tile"] for r in forced] == [128, 256, 512] and len(
        {r["digest"] for r in forced}
    ) == 1
    assert len(samples) == 16 and all(r["reused"] == 0 for r in samples)
    ref = samples[0]
    result = {}
    for variant, tile in [("bulk", 128), ("span", 256), ("span", 512), ("expert", 512)]:
        cohort = [r for r in samples if (r["variant"], r["tile"]) == (variant, tile)]
        assert [r["turn"] for r in cohort] == [0, 1, 2, 3]
        same = all(
            all(r[k] == ref[k] for k in ("ids", "hits", "trials")) for r in cohort
        )
        assert same or variant == "expert"
        key = "WMMA" if variant == "expert" else str(tile)
        result[key] = metrics(cohort[1:])
        print(label, key, *[round(v, 2) for v in result[key]], "agreement", same)
    return result


def dense():
    rows = read("dense")
    for label in ["code", "multilingual"]:
        group = [
            r for r in rows if r["case"].startswith(label + "-") and not r["warmup"]
        ]
        assert len(group) == len({r["case"] for r in group}) == 30
        same = [r["case"] for r in group if r["bulk"]["ids"] != r["correct"]["ids"]]
        print(
            label,
            "divergences",
            same,
            "output tokens",
            sum(len(r["bulk"]["ids"]) for r in group),
        )
        for field in ("prefill_ms", "wall_ms"):
            saving = median(
                100 * (1 - r["correct"][field] / r["bulk"][field]) for r in group
            )
            print(
                field,
                *[
                    round(median(r[arm][field] for r in group), 2)
                    for arm in ("bulk", "correct")
                ],
                round(saving, 2),
            )


def race():
    rows = read("race")
    result = {}
    for label in ("orders", "source"):
        group = [r for r in rows if r["case"] == label and r["width"] == 4]
        assert len(group) == 9 and len({r["input"] for r in group}) == 1
        assert all(len(r["ids"]) == 24 for r in group)
        print(label, "MTP distinct sequences", len({tuple(r["ids"]) for r in group}))
        for tile in (0, 128, 512):
            timed = [r for r in group if r.get("tile", 0) == tile and r["turn"]]
            assert len(timed) == 2
            values = metrics(timed, "wall_ms" if tile else "client_ms")
            result[label, tile] = values
            print(label, tile, *[round(v, 2) for v in values])
    return result


def plot(results):
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 405" role="img" aria-labelledby="title desc">
<title id="title">Qwen4 · two fresh prompts on Strix Halo</title>
<desc id="desc">Separate scales for prompt processing seconds and decode tokens per second. Compare the Vulkan and SIN MTP paths.</desc>
<rect width="920" height="405" rx="16" fill="#10141d"/>
<g fill="#f3f5fc" font-family="system-ui,sans-serif" font-size="15">
<text x="25" y="37" font-size="22" font-weight="bold">Qwen4 · uncached MTP</text>
<text x="25" y="71" fill="#c3cee2">Radeon 8060S</text>
<text x="205" y="71" fill="#c3cee2">Prompt · seconds ↓</text>
<text x="565" y="71" fill="#c3cee2">Decode · tokens/s ↑</text>"""
    ]
    for i, (case, name) in enumerate(
        [("orders", "Orders · 4,702 input IDs"), ("source", "Source · 3,874 input IDs")]
    ):
        y = 104 + 137 * i
        svg.append(f'<text x="25" y="{y}" font-weight="bold">{name}</text>')
        for j, (label, tile, color) in enumerate(
            [
                ("Vulkan b13097", 0, "#f1b773"),
                ("SIN · 128 rows", 128, "#adc3df"),
                ("SIN · 512 rows", 512, "#50e4bd"),
            ]
        ):
            yy = y + 27 + j * 29
            svg.append(f'<text x="25" y="{yy}" fill="{color}">{label}</text>')
            for x, k, scale in [(205, 0, 1000), (565, 1, 1)]:
                value = results[case, tile][k] / scale
                width = 250 * value / max(r[k] / scale for r in results.values())
                svg.append(
                    f'<rect x="{x}" y="{yy - 13}" width="{width:.2f}" height="15" rx="3" fill="{color}"/><text x="{x + width + 8:.2f}" y="{yy}">{value:.2f}</text>'
                )
    svg.append(
        '<text x="25" y="384" fill="#c3cee2">24 outputs · two timed runs after warmup · internal timers differ · no prefix reuse · separate scales</text></g></svg>'
    )
    (ROOT.parents[2] / "assets/scale.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    for m in ("A", "G"):
        exact(m)
    dense()
    plot(race())
