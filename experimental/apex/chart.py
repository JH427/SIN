"""Validate the archived draft recall study, then regenerate the README figure."""

import json
from pathlib import Path
from statistics import median

from experimental.heldout.report import interval

HERE = Path(__file__).resolve().parent


def summarize(model):
    rows = [
        json.loads(line)
        for line in (HERE / f"code{model}.jsonl").read_text().splitlines()
    ]
    summary = rows.pop()
    if len(rows) != 180 or summary["rounds"] != 5 or summary["prompts"] != 30:
        raise ValueError("expected thirty complete cases")
    deltas = []
    times = {"base": [], "recall": []}
    wins = 0
    for i in range(30):
        case = rows[i * 6 : i * 6 + 6]
        ref = case[0]["base"]["ids"]
        paired = []
        if len(ref) != 16:
            raise ValueError("expected 16 outputs")
        for t, r in enumerate(case):
            if (
                r["case"] != f"code-{i + 1:02}"
                or r["turn"] != t
                or r["input_ids"] != case[0]["input_ids"]
            ):
                raise ValueError("input drift")
            for key, cap in (("base", 65536), ("recall", 8192)):
                a = r[key]
                if (
                    a["ids"] != ref
                    or a["reused"]
                    or a["draft_vocab"] != cap
                    or a["width"] != 3
                    or a["tile"] != 16
                    or a["min_gap"]
                    or a["mode"] != "mtp"
                    or a.get("recall_slots", 0) != (4096 if key == "recall" else 0)
                ):
                    raise ValueError("mismatched arm")
                if t:
                    times[key].append(a["wall_ms"])
            if t:
                paired.append(100 * (1 - r["recall"]["wall_ms"] / r["base"]["wall_ms"]))
        deltas.append(median(paired))
        wins += deltas[-1] > 0
    change = median(deltas)
    lo, hi = interval(deltas)
    if summary["median_saving_pct"] != change or summary["bootstrap_95_ci_pct"] != [
        lo,
        hi,
    ]:
        raise ValueError("inconsistent summary")
    return median(times["base"]), median(times["recall"]), change, lo, hi, wins


def render():
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="375" viewBox="0 0 960 375" role="img" aria-labelledby="t d">',
        '<title id="t">APEX · draft recall on Strix Halo</title>',
        '<desc id="d">Median time for a 16-token code completion. Both paths use width-three MTP. Lower is better.</desc>',
        '<rect width="960" height="375" rx="14" fill="#141218"/>',
        '<g font-family="system-ui,sans-serif" fill="#fff1ee">',
    ]

    def text(x, y, label, size=17, color="#fff1ee"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{label}</text>'
        )

    text(30, 42, "APEX    /    Draft recall", 26)
    text(630, 40, "Whole call · ms · lower is better")
    data = [summarize("35"), summarize("4")]
    scale = 375 / max(max(v[:2]) for v in data)
    for i, (a, b, change, lo, hi, wins) in enumerate(data):
        print(["Qwen3.6", "Qwen4"][i], a, b, change, lo, hi, wins)
        y = 78 + i * 116
        text(30, y + 23, ["Qwen3.6", "Qwen4"][i], 21)
        text(30, y + 50, "35B-A3B", 16, "#c2b9c8")
        for j, (name, value, color) in enumerate(
            [("Fixed prefix", a, "#aaa7bd"), ("Recall", b, "#ff705e")]
        ):
            top = y + j * 34
            w = value * scale
            text(170, top + 17, name)
            parts.append(
                f'<rect x="295" y="{top}" width="{w:.1f}" height="21" rx="3" fill="{color}"/>'
            )
            text(306 + w, top + 17, f"{value:.1f}")
        text(765, y + 23, f"{wins}/30 faster", 19)
        text(765, y + 49, "by prompt", 15, "#c2b9c8")
    text(
        30,
        319,
        "30 code prompts · 16 output IDs · five warmed pairs · Radeon 8060S",
        18,
    )
    text(
        30,
        348,
        "SIN vs SIN, width 3. Both arms returned identical IDs. No loading, tokenization or HTTP.",
        16,
        "#c2b9c8",
    )
    return "\n".join([*parts, "</g></svg>", ""])


if __name__ == "__main__":
    (HERE.parents[1] / "assets/apex.svg").write_text(render())
