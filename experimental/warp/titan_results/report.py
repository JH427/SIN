"""Offline summaries. Positive savings mean lower elapsed time."""

import json
from itertools import permutations
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent


def load(name):
    return list(map(json.loads, (ROOT / (name + ".jsonl")).read_text().splitlines()))


def saving(pairs, key, metric):
    return median(100 * (1 - p[key][metric] / p["jet"][metric]) for p in pairs)


def triples(rows, arms):
    groups = [{r["arm"]: r for r in rows if r["turn"] == i} for i in range(1, 7)]
    assert set(map(tuple, groups)) == set(permutations(arms))
    return groups


def screens():
    for name in ("probe", "prompt"):
        data = load(name)
        rows = [r for r in data if "ms" in r]
        for n in sorted({r["width"] for r in rows}):
            pairs = [r["ms"] for r in rows if r["width"] == n]
            assert len(pairs) == 6 and len(set(map(tuple, pairs))) == 6
            a, b, c = [median(p[k] for p in pairs) for k in ("jet", "byte", "split")]
            s = median(100 * (1 - p["split"] / p["jet"]) for p in pairs)
            print(f"| {name} | {n} | {a:.3f} | {b:.3f} | {c:.3f} | {s:+.2f}% |")
        for arm in ("byte", "split"):
            if name == "probe":
                stats = [(r["n"], r[arm]) for r in data if "case" in r]
            else:
                stats = [(r["width"], r) for r in data if r.get("arm") == arm]
            count = sum(n for n, r in stats)
            hits = sum(r["hits"] for n, r in stats)
            kl = sum(n * r["kl"] for n, r in stats) / count
            print(name, arm, hits, count, kl)
    calls = load("calls")[1:]
    for f in ("cache", "story", "orders", "assignments"):
        group = [r for r in calls if r["fixture"] == f]
        p = triples(group, ("jet", "byte", "split"))
        rates = [
            median(r[k]["decode_tps"] for r in p) for k in ("jet", "byte", "split")
        ]
        assert all(r["first_diff"] is None for r in group if r["arm"] != "byte")
        print(
            f"| {f} | {rates[0]:.2f} | {rates[1]:.2f} | {rates[2]:.2f} | {saving(p, 'split', 'wall_ms'):+.2f}% |"
        )
    for n in (128, 512):
        group = [r for r in load("wide") if r.get("length") == n]
        assert len(group) == 21 and all(r["match"] for r in group)
        pairs = triples(group, ("jet", "input", "wide"))
        a, b, c = [
            median(p[k]["prefill_ms"] for p in pairs) for k in ("jet", "input", "wide")
        ]
        print(
            f"| {n} | {a:.1f} | {b:.1f} | {c:.1f} | {saving(pairs, 'wide', 'prefill_ms'):.2f}% | {saving(pairs, 'wide', 'wall_ms'):.2f}% |"
        )


def rollout():
    records = {}
    for name in ("quality", "fine", "guard", "long"):
        rows = [r for r in load(name) if "case" in r]
        assert len(rows) == (3 if name == "long" else 60)
        for r in rows:
            a, b = r["sha256"]["jet"], r["sha256"]["wide"]
            assert (a == b) == (r["first_diff"] is None)
            assert records.setdefault(r["case"], a) == a
        for cohort in ("orders",) if name == "long" else ("code", "multilingual"):
            group = [
                r
                for r in rows
                if r["case"].startswith(cohort) and (name != "long" or r["turn"])
            ]
            pairs = [r["timing"] for r in group]
            same = [r["timing"] for r in group if r["first_diff"] is None]
            p = saving(pairs, "wide", "prefill_ms")
            w = saving(same, "wide", "wall_ms")
            print(
                f"| {name} | {cohort} | {len(same)}/{len(group)} | {p:.2f}% | {w:.2f}% |"
            )


def chart():
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 409" role="img" aria-labelledby="title desc">
<title id="title">TITAN · time to first token versus continuation agreement</title>
<desc id="desc">Faster prefill does not imply identical generation. Three approximate matrix policies compared with Jet on 60 overlapping 128-token contexts.</desc>
<rect width="920" height="409" rx="16" fill="#10141d"/>
<g font-family="system-ui,sans-serif" font-size="15" fill="#ebeffa">
<text x="25" y="38" font-size="23" font-weight="bold">TITAN · Qwen4 integer matrix engine</text>
<text x="25" y="67" fill="#c3cee2">Radeon 8060S · 128 input IDs / 16 outputs · 60 overlapping contexts · one pair each</text>
<text x="170" y="114" fill="#50e4bd">Median first-token time saved vs Jet</text>
<text x="636" y="114" fill="#f9b475">Matching continuations</text>"""
    ]
    for i, (source, name) in enumerate(
        (("quality", "Split"), ("fine", "Fine"), ("guard", "Guard"))
    ):
        rows = [r for r in load(source) if "case" in r]
        correct = sum(r["first_diff"] is None for r in rows)
        s = saving([r["timing"] for r in rows], "wide", "prefill_ms")
        y = 142 + 68 * i
        w = 17 * s
        svg.append(
            f'<text x="25" y="{y + 20}" font-size="18">{name}</text><rect x="170" y="{y}" width="{w:.2f}" height="26" rx="3" fill="#50e4bd"/><text x="{180 + w:.2f}" y="{y + 19}">{s:.2f}%</text><rect x="636" y="{y}" width="164" height="26" rx="3" fill="#343f55"/><rect x="636" y="{y}" width="{164 * correct / 60:.2f}" height="26" rx="3" fill="#f9b475"/><text x="820" y="{y + 19}">{correct}/60</text>'
        )
    svg.append("""<text x="25" y="353" fill="#c3cee2">Split: 2 activation bytes · Fine: 3 bytes · Guard: Fine except recurrent input projections</text>
<text x="25" y="383" fill="#f9b475">All three use the original Q8 weight values. None guarantees exact greedy output.</text></g></svg>""")
    (ROOT.parents[2] / "assets/titan.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    screens()
    rollout()
    chart()
