"""Compare complete sessions, including priming and revision misses."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from hybrid.inspect_model import require

from .__main__ import ARMS, KEYS, PROJECTS

RECORDS = Path(__file__).with_name("sessions.jsonl")


def summary(path=RECORDS):
    sessions = {}
    ok = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        project, arm, turn = r["project"], r["arm"], r["turn"]
        steps = r["steps"]
        key = (project, arm, turn)
        require(
            project in PROJECTS
            and arm in ARMS
            and turn in range(3)
            and key not in sessions
            and len(steps) == len(KEYS)
            and r["ms"] >= sum(x["wall"] for x in steps),
            "bad session",
        )
        sessions[key] = r
        for j, x in enumerate(steps):
            require(
                0 < x["first"] < x["wall"] and 0 <= x["restored"] < x["length"],
                "bad timing",
            )
            if arm == "pinned":
                require(bool(x["restored"]) == (j not in (0, 3)), "cache drift")
            if arm == "cold":
                require(not x["restored"], "cold hit")
            require(
                ok.setdefault((project, j), x["edit"]) == x["edit"],
                "changed edit outcome",
            )
    require(len(sessions) == 3 * len(PROJECTS) * len(ARMS), "missing session")
    report = {"unique_edits": sum(ok.values()), "total": len(ok)}
    for arm in ARMS:
        rows = [sessions[p, arm, t] for p in PROJECTS for t in (1, 2)]
        requests = [s for r in rows for s in r["steps"]]
        ratios = [
            mean(
                100 * (1 - sessions[p, "pinned", t]["ms"] / sessions[p, arm, t]["ms"])
                for t in (1, 2)
            )
            for p in PROJECTS
        ]
        report[arm] = {
            "session_ms": [
                round(mean(sessions[p, arm, t]["ms"] for t in (1, 2)), 2)
                for p in PROJECTS
            ],
            "pinned_saving_pct": round(median(ratios), 2),
            "hits": sum(x["restored"] > 0 for x in requests),
            "restored": sum(x["restored"] for x in requests),
            "input": sum(x["length"] for x in requests),
            "first_ms": round(median(x["first"] for x in requests), 2),
            "warm_first_ms": round(
                median(r["steps"][j]["first"] for r in rows for j in (1, 2, 4)), 2
            ),
        }
    return report


def chart(data):
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 408" role="img" aria-labelledby="title desc">',
        '<title id="title">FORGELINK: five synthetic edits, including two cold starts</title>',
        '<desc id="desc">Mean time in seconds over two timed sessions per project on Radeon 8060S. Shorter bars are better. Not an end-to-end coding agent benchmark.</desc>',
        '<rect width="860" height="408" rx="14" fill="#111928"/>',
        '<g font-family="system-ui,sans-serif" fill="#e6f0fc">',
        '<text x="24" y="34" font-size="20">FORGELINK  /  Five synthetic edits, two cold starts</text>',
        '<text x="24" y="60" font-size="14" fill="#aec0d5">Radeon 8060S  ·  Qwen4 35B  ·  seconds per in-memory session  ·  lower is better</text>',
    ]
    scale = 505 / max(max(data[a]["session_ms"]) for a in ARMS)
    for j, name in enumerate(PROJECTS):
        y = 92 + j * 95
        out.append(f'<text x="24" y="{y + 26}" font-size="16">{name.title()}</text>')
        for i, (arm, color) in enumerate(
            zip(ARMS, ("#8997b1", "#9ea3fb", "#50ddbe"), strict=True)
        ):
            val = data[arm]["session_ms"][j]
            w = round(val * scale)
            pos = y + i * 24
            out.extend(
                [
                    f'<text x="138" y="{pos}" font-size="14">{arm}</text>',
                    f'<rect x="201" y="{pos - 13}" width="{w}" height="16" rx="3" fill="{color}"/>',
                    f'<text x="{212 + w}" y="{pos}" font-size="14">{val / 1000:.2f} s</text>',
                ]
            )
    out.append(
        '<text x="24" y="384" font-size="13" fill="#aec0d5">Mean of two timed sessions after warmup. Includes priming and a revision miss. No agent, tool or file I/O.</text></g></svg>'
    )
    return "\n".join([*out, ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=RECORDS)
    p.add_argument("--svg", type=Path)
    args = p.parse_args()
    result = summary(args.path)
    if args.svg:
        args.svg.write_text(chart(result))
    print(json.dumps(result, indent=2))
