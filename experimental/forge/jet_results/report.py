"""Report fixed-length medians and separate profiler diagnostics."""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def compare(path):
    header, *records = map(json.loads, path.read_text().splitlines())
    assert header["positions"] == 67
    for fixture in dict.fromkeys(r["fixture"] for r in records):
        cohort = [r for r in records if r["fixture"] == fixture]
        if len(cohort) != 10:
            raise ValueError("missing pair")
        assert len({(r["sha256"], r["hits"], r["trials"]) for r in cohort}) == 1
        timed = []
        for i in range(5):
            calls = [r for r in cohort if r["turn"] == i]
            assert [r["arm"] for r in calls] == (
                ["jet", "quad"] if i % 2 else ["quad", "jet"]
            )
            if i:
                timed.append({r["arm"]: r for r in calls})
        rates = [
            median(pair[k]["decode_tps"] for pair in timed) for k in ("quad", "jet")
        ]
        ms = [median(pair[k]["wall_ms"] for pair in timed) for k in ("quad", "jet")]
        saving = median(
            100 * (1 - p["jet"]["wall_ms"] / p["quad"]["wall_ms"]) for p in timed
        )
        yield fixture, *rates, *ms, saving


def profile():
    arms = [
        json.loads((ROOT / (name + ".json")).read_text()) for name in ("quad", "jet")
    ]
    for k in arms[0]:
        print(k, [(a[k]["calls"], round(a[k]["ns"] / 1e6, 2)) for a in arms])
    print(
        "total",
        [
            (
                sum(r["calls"] for r in a.values()),
                round(sum(r["ns"] for r in a.values()) / 1e6, 2),
            )
            for a in arms
        ],
    )


if __name__ == "__main__":
    results = list(compare(ROOT / "timings.jsonl"))
    assert len(results) == 4
    for fixture, a, b, c, d, s in results:
        print(f"| {fixture} | {a:.2f} | {b:.2f} | {c:.1f} | {d:.1f} | {s:+.2f}% |")
    profile()
