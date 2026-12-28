"""Check the paired time-to-first-text and end-to-end streaming sample."""

import json
from pathlib import Path
from statistics import median


def report(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != 120:
        raise ValueError("expected warmup and one timed call per arm")
    pairs = []
    for i in range(1, 31):
        case = [r for r in records if r["case"] == f"code-{i:02}"]
        pair = []
        for engine in ["SIN", "Vulkan"]:
            arm = [r for r in case if r["engine"] == engine]
            if [r["turn"] for r in arm] != [0, 1]:
                raise ValueError("incomplete case")
            pair.append(arm[1])
        pairs.append(pair)
    print(
        "same prompt count",
        sum(a["prompt"] == b["prompt"] for a, b in pairs),
        "same output count",
        sum(a["outputs"] == b["outputs"] for a, b in pairs),
    )
    for name, group in [
        ("all", pairs),
        (
            "matched",
            [
                (a, b)
                for a, b in pairs
                if all(a[k] == b[k] for k in ["text", "prompt", "outputs"])
            ],
        ),
    ]:
        for key in ["first_ms", "wall_ms"]:
            print(
                name,
                len(group),
                key,
                "SIN",
                round(median(a[key] for a, b in group), 2),
                "Vulkan",
                round(median(b[key] for a, b in group), 2),
                "SIN wins",
                sum(a[key] < b[key] for a, b in group),
                "median paired saving %",
                round(median(100 * (1 - a[key] / b[key]) for a, b in group), 2),
            )


if __name__ == "__main__":
    for filename in ("stream4.jsonl", "early4.jsonl"):
        print(filename)
        report(Path(__file__).with_name(filename))
