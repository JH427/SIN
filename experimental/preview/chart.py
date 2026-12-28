"""Regenerate the README chart from the two raw runs. Standard library only."""

import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CASES = {"prose": "Prose", "code": "Code", "sequence": "Counting"}


def results(path, external):
    with path.open() as f:
        rows = [x for x in map(json.loads, f) if "case" in x]
    widths = range(6) if external else (0, 3, 5)
    if len(rows) != 6 * len(widths) * len(CASES):
        raise ValueError("incomplete run")
    for width in widths:
        rates = []
        times = []
        matches = []
        for case in CASES:
            series = [r for r in rows if r["case"] == case and r["width"] == width]
            if [r["turn"] for r in series] != list(range(6)) or any(
                len(r["ids"]) != 64 for r in series
            ):
                raise ValueError("bad trial")
            if external:
                data = [r["timings"] for r in series[1:]]
                rates.append(median(r["predicted_per_second"] for r in data))
                times.append(median(r["prompt_ms"] + r["predicted_ms"] for r in data))
                matches.append(sum(r["same"] for r in series[1:]))
            else:
                if not all(r["match"] for r in series):
                    raise ValueError("target mismatch")
                rates.append(median(r["decode_tps"] for r in series[1:]))
                times.append(median(r["wall_ms"] for r in series[1:]))
        name = ("Vulkan" if external else "SIN") + (
            " plain" if width == 0 else f" MTP {width}"
        )
        if not external and width == 5:
            name += " · gap"
        print(
            name, " ".join(f"{r:.2f} / {t:.0f}" for r, t in zip(rates, times)), matches
        )
        yield (
            name,
            rates,
            "#92c8da" if external else ("#ff713d" if width == 5 else "#ffb688"),
        )


def chart():
    rows = [*results(HERE / "sin.jsonl", False), *results(HERE / "vk.jsonl", True)]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="684" viewBox="0 0 1080 684" role="img" aria-labelledby="title desc">',
        '<title id="title">Qwen3.6 35B · median decode throughput</title><desc id="desc">Five timed runs per configuration. 0 to 140 tokens per second, higher is better. Different timers and continuations.</desc>',
        '<rect width="1080" height="684" fill="#0b0c0e"/><g font-family="DejaVu Sans,sans-serif">',
    ]

    def rect(x, y, w, h, c):
        lines.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')

    def text(x, y, value, size=21, c="#fff3d7", end=False, bold=False):
        anchor = "end" if end else "start"
        weight = 700 if bold else 400
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{weight}">{value}</text>'
        )

    rect(0, 0, 9, 80, "#ff713d")
    text(32, 51, "35B  /  Median decode rate", 29, bold=True)
    text(1046, 50, "tok/s  ·  higher is better", 21, "#ff713d", True, True)
    for y in [80, 291, 612]:
        rect(32, y, 1016, 1, "#373a40")
    for j, label in enumerate(CASES.values()):
        text(230 + 275 * j, 120, label, 22, bold=True)
    for i, (name, rates, color) in enumerate(rows):
        y = 164 + 49 * i + (17 if i >= 3 else 0)
        text(32, y, name)
        for j, r in enumerate(rates):
            if not 0 < r <= 140:
                raise ValueError("adjust chart scale")
            x = 230 + 275 * j
            rect(x, y - 16, 168, 16, "#282b30")
            rect(x, y - 16, r * 168 / 140, 16, color)
            text(x + 262, y, f"{r:.2f}", 21, color, True, True)
    text(
        32,
        654,
        "0–140 tok/s  •  64 outputs  •  SIN HIP vs llama.cpp Vulkan  •  Different timers and continuations",
        19,
        "#c2c6cb",
    )
    return "\n".join(lines + ["</g></svg>", ""])


if __name__ == "__main__":
    (HERE.parents[1] / "assets/decode.svg").write_text(chart())
