"""Render matched comparison records; no third-party packages."""

import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
CASES = ["prose", "code", "sequence"]


def data(name):
    rows = [
        r
        for r in map(json.loads, (HERE / f"{name}.jsonl").read_text().splitlines())
        if r["turn"]
    ]
    vk = name.startswith("q4")
    widths = {"q4": [0, 2, 3, 5], "q4extra": [0, 1, 4]}.get(name, [0, 3, 5])
    rounds = 3 if vk else 5
    result = {}
    for case in CASES:
        for w in widths:
            samples = [r for r in rows if r["case"] == case and r["width"] == w]
            if [r["turn"] for r in samples] != list(range(1, rounds + 1)) or any(
                len(r["ids"]) != 64 or not r.get("match", True) for r in samples
            ):
                raise ValueError("bad group")
            result[case, w] = median(
                r["timings"]["predicted_per_second"] if vk else r["decode_tps"]
                for r in samples
            )
    return result


def chart():
    native = data("final4")
    external = data("q4") | {k: v for k, v in data("q4extra").items() if k[1]}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" viewBox="0 0 960 398" width="960" height="398">',
        '<title id="title">Stock Qwen4 35B-A3B · decode tokens per second</title>',
        '<desc id="desc">Best measured sidecar width per task. Counting outputs agree; prose and code differ between engines.</desc>',
        '<rect width="960" height="398" rx="14" fill="#141218"/>',
        '<g font-family="system-ui,sans-serif" fill="#fff1ee">',
    ]

    def text(x, y, s, size=17):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')

    text(28, 40, "Qwen4 35B-A3B   /   stock UD-Q4_K_M", 25)
    text(741, 40, "Decode · tokens/s")
    for i, c in enumerate(CASES):
        y = 74 + i * 88
        text(28, y + 31, ["Prose", "Code", "Counting"][i], 20)
        for j, (d, label, color) in enumerate(
            [(native, "SIN", "#ff705e"), (external, "Vulkan", "#aaa7bd")]
        ):
            v, w = max((v, k) for (case, k), v in d.items() if case == c and k)
            text(158, y + 17, label + " · " + str(w))
            length = round(v * 4.1, 1)
            parts.append(
                f'<rect x="264" y="{y}" width="{length}" height="21" fill="{color}"/>'
            )
            text(274 + length, y + 17, f"{v:.2f}")
            y += 30
    text(
        28,
        352,
        "Best tested MTP width per prompt · same sidecar · 64 outputs · Radeon 8060S",
        18,
    )
    text(
        28,
        379,
        "Only counting matched across engines. Different timers and limits. Development prompts, not a ranking.",
        16,
    )
    return "\n".join([*parts, "</g></svg>", ""])


if __name__ == "__main__":
    (HERE.parents[1] / "assets/qwen4.svg").write_text(chart())
