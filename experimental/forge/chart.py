"""Render the offline compiler chart from the four archived measurements."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def chart():
    data = json.loads((HERE / "results.json").read_text())
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="385" viewBox="0 0 960 385" role="img" aria-labelledby="t d">',
        '<title id="t">FORGE · one-time compilation and verification</title>',
        '<desc id="d">Four local models took 159 seconds combined. Times do not include GPU tuning.</desc>',
        '<rect width="960" height="385" fill="#151318" rx="14"/>',
        '<g font-family="system-ui,sans-serif" fill="#fff3ef">',
    ]

    def text(x, y, s, size=17, c="#fff3ef"):
        items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}">{s}</text>')

    text(32, 43, "FORGE   /   GGUF → SHNF v2", 26)
    total = sum(r["total_s"] for r in data)
    size = sum(r["compiled_bytes"] for r in data) / 2**30
    text(646, 43, f"{size:.2f} GiB   ·   {total:.1f} s total", 21)
    for i, (row, name) in enumerate(
        zip(
            data,
            [
                "Qwen3.6 · 35B",
                "Qwen3.8 · 27B",
                "Qwen4 · 35B + MTP",
                "Qwen3-Coder · 30B",
            ],
            strict=True,
        )
    ):
        top = 88 + 53 * i
        text(32, top + 18, name)
        text(218, top + 18, f"{row['compiled_bytes'] / 2**30:.2f} GiB", 16, "#bcb7c6")
        w = row["pack_s"] * 8
        v = (row["total_s"] - row["pack_s"]) * 8
        items.append(
            f'<rect x="337" y="{top}" width="{w:.1f}" height="22" fill="#ff7460"/><rect x="{337 + w:.1f}" y="{top}" width="{v:.1f}" height="22" fill="#a397c4"/>'
        )
        text(862, top + 18, f"{row['total_s']:.1f} s")
    text(32, 326, "■  Read, relocate and write", 17, "#ff7460")
    text(315, 326, "■  Check and publish", 17, "#c0b3e7")
    text(679, 326, "Ryzen AI Max+ 395 · NVMe", 16)
    text(
        32,
        359,
        "One run per model. No downloads, inference or tuning included in the totals.",
        16,
        "#c5becd",
    )
    return "\n".join([*items, "</g></svg>", ""])


if __name__ == "__main__":
    (HERE.parents[1] / "assets/forge.svg").write_text(chart())
