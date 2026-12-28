"""Describe the 30-prompt Qwen4 screen, excluding each warmup."""

import json
from pathlib import Path
from statistics import median


def report(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    arms = [("SIN", 0), ("SIN", 3), ("llama.cpp Vulkan", 0), ("llama.cpp Vulkan", 4)]
    groups = {a: [] for a in arms}
    for i in range(1, 31):
        case = [r for r in rows if r["case"] == f"code-{i:02}"]
        if len(case) != 8 or len({tuple(r["input_ids"]) for r in case}) != 1:
            raise ValueError(f"incomplete or mismatched case {i}")
        for a in arms:
            pair = [r for r in case if (r["engine"], r["width"]) == a]
            if [r["turn"] for r in pair] != [0, 1]:
                raise ValueError("bad schedule")
            groups[a].append(pair[1])

    def wall(r):
        return r["wall_ms"] if "wall_ms" in r else r["client"] * 1000

    def rate(r):
        return (
            r["decode_tps"]
            if "decode_tps" in r
            else r["timings"]["predicted_per_second"]
        )

    for a, g in groups.items():
        print(
            a,
            "median ms",
            round(median(map(wall, g)), 2),
            "median tok/s",
            round(median(map(rate, g)), 2),
            "full length",
            sum(len(r["ids"]) == 16 for r in g),
        )
    for i, j in ((1, 0), (3, 2), (0, 2), (1, 3), (1, 2)):
        pairs = list(zip(groups[arms[i]], groups[arms[j]], strict=True))
        matched = [(x, y) for x, y in pairs if x["ids"] == y["ids"]]
        print(
            arms[i],
            "vs",
            arms[j],
            "wall wins",
            sum(wall(x) < wall(y) for x, y in pairs),
            "exact",
            len(matched),
            "matched wall wins",
            sum(wall(x) < wall(y) for x, y in matched),
            "decode wins",
            sum(rate(x) > rate(y) for x, y in pairs),
        )


if __name__ == "__main__":
    report(Path(__file__).with_name("cohort4.jsonl"))
