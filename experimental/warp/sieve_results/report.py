"""Recompute SIEVE forced and rollout screens with the standard library."""

import json
from itertools import permutations
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent


def records(name):
    return list(map(json.loads, (ROOT / (name + ".jsonl")).read_text().splitlines()))


def forced():
    data = records("probe")
    timings = []
    for name in ("code", "multilingual"):
        rows = [r for r in data if r.get("case", "").startswith(name)]
        assert len({r["case"] for r in rows}) == 30 and sum(r["n"] for r in rows) == 180
        a, b, c = [sum(r["hits"][k] for r in rows) for k in ("8", "32", "4")]
        print(
            f"| {name} | {sum(r['screen_hits'] for r in rows)}/180 | {a}/180 | {b}/180 | {c}/180 | {mean(r['screen_l2'] for r in rows):.5f} | {mean(r['screen_kl'] for r in rows):.5f} |"
        )
    for n in range(1, 7):
        runs = [r["ms"] for r in data if r.get("width") == n]
        assert len(runs) == 6 and set(map(tuple, runs)) == set(
            permutations(("0", "8", "4"))
        )
        times = [median(r[k] for r in runs) for k in ("0", "8", "4")]
        a, b, c = times
        timings.append(times)
        s, t = [median(100 * (1 - r[k] / r["0"]) for r in runs) for k in ("8", "4")]
        print(f"| {n} | {a:.3f} | {b:.3f} | {c:.3f} | {s:.2f}% | {t:.2f}% |")
    return timings


def calls():
    data = records("rescue")[1:]
    arms = ("control", "wave", "rescue")
    assert len(data) == 84
    for fixture in ("cache", "story", "orders", "assignments"):
        rows = [r for r in data if r["fixture"] == fixture]
        pairs = []
        for turn in range(7):
            triplet = {r["arm"]: r for r in rows if r["turn"] == turn}
            assert set(triplet) == set(arms)
            if turn:
                pairs.append(triplet)
        assert set(map(tuple, pairs)) == set(permutations(arms))
        for arm in arms:
            group = [r for r in rows if r["arm"] == arm]
            assert len({(r["sha256"], r["first_diff"]) for r in group}) == 1
            assert (group[0]["sha256"] == pairs[0]["control"]["sha256"]) == (
                group[0]["first_diff"] is None
            )
        rate = [median(p[k]["decode_tps"] for p in pairs) for k in arms]

        def delta(k, pairs=pairs):
            diff = pairs[0][k]["first_diff"]
            if diff is not None:
                return f"drift at {diff + 1}"
            return f"{median(100 * (1 - p[k]['wall_ms'] / p['control']['wall_ms']) for p in pairs):+.2f}%"

        print(
            f"| {fixture} | {rate[0]:.2f} | {rate[1]:.2f} | {rate[2]:.2f} | {delta('wave')} | {delta('rescue')} |"
        )


def quality():
    data = records("quality")[1:]
    assert len(data) == 60 and {r["case"] for r in data} == {
        r["case"] for r in records("probe") if "case" in r
    }
    for name in ("code", "multilingual"):
        rows = [r for r in data if r["case"].startswith(name)]
        for r in rows:
            a, b = r["sha256"]
            i = r["first_diff"]
            assert (i is None) == (a == b) and (i is None or 0 <= i < 32)
        print(
            name,
            sum(r["first_diff"] is None for r in rows),
            "of",
            len(rows),
            "same 32-ID continuation",
        )


def stripe():
    first, second = [records(name)[1:] for name in ("quality", "stripe")]
    for r, a in zip(first, second, strict=True):
        assert r["case"] == a["case"] and r["sha256"][0] == a["sha256"][0]
        assert (a["first_diff"] is None) == (a["sha256"][0] == a["sha256"][1])
    for name in ("code", "multilingual"):
        rows = [a for a in second if a["case"].startswith(name)]
        print(
            "Stripe",
            name,
            sum(r["first_diff"] is None for r in rows),
            "of",
            len(rows),
            "same 32-ID continuation",
        )
    data = records("ab")[1:]
    assert len(data) == 24
    for name in ("cache", "story", "orders", "assignments"):
        rows = [r for r in data if r["fixture"] == name]
        pairs = []
        for t in range(3):
            a, b = [r for r in rows if r["turn"] == t]
            if t == 2:
                a, b = b, a
            assert (
                a["arm"] == "control"
                and b["arm"] == "stripe"
                and (a["sha256"] == b["sha256"]) == (b["first_diff"] is None)
            )
            if t:
                pairs.append((a, b))
        base, trial = [median(p[k]["decode_tps"] for p in pairs) for k in (0, 1)]
        saving = median(100 * (1 - b["wall_ms"] / a["wall_ms"]) for a, b in pairs)
        result = (
            f"{saving:+.2f}%" if all(r["first_diff"] is None for r in rows) else "drift"
        )
        print(f"| {name} | {base:.2f} | {trial:.2f} | {result} |")


def chart(times):
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 420" role="img" aria-labelledby="title desc">
<title id="title">SIEVE · approximate Qwen4 output projection and selection</title>
<desc id="desc">Median GPU event times in milliseconds for one through six input rows. The two approximate shortlist policies cost less than the complete Q8 scan. Not full generation throughput.</desc>
<rect width="920" height="420" rx="16" fill="#10141d"/>
<g font-family="system-ui,sans-serif" font-size="15" fill="#ebeffa">
<text x="26" y="37" font-size="22" font-weight="bold">SIEVE · Qwen4 vocabulary projection + selection</text>
<text x="26" y="65" fill="#c3cee2">Radeon 8060S · 248,320 tokens · median GPU ms · lower is better</text>
<text x="26" y="99" fill="#adc3df">■ Full Q8</text><text x="195" y="99" fill="#50e4bd">■ Wave · 2,048</text><text x="412" y="99" fill="#f9b475">■ Rescue · 8,192</text>"""
    ]
    for i, row in enumerate(times):
        x = 32 + 145 * i
        for j, (v, color) in enumerate(
            zip(row, ("#adc3df", "#50e4bd", "#f9b475"), strict=True)
        ):
            h = v * 72
            cx = x + j * 44
            svg.append(
                f'<rect x="{cx}" y="{338 - h:.1f}" width="32" height="{h:.1f}" rx="3" fill="{color}"/><text x="{cx + 16}" y="{330 - h:.1f}" text-anchor="middle" font-size="13" fill="{color}">{v:.2f}</text>'
            )
        svg.append(
            f'<text x="{x + 60}" y="364" text-anchor="middle">{i + 1} row{"s" if i else ""}</text>'
        )
    svg.append(
        '<text x="26" y="400" fill="#f9b475">Approximate shortlist, original Q8 rescore. Not exact inference or a full-request benchmark.</text></g></svg>'
    )
    (ROOT.parents[2] / "assets/sieve.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    chart(forced())
    calls()
    quality()
    stripe()
