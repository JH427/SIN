"""CPU audit of printed study rows. Readiness is never inferred from acceptance."""

import json
from pathlib import Path
from random import Random
from statistics import median

PILOT = {
    "index": 256,
    "wire": 128,
    "stride": 128,
    "countdown": 128,
    "break": 64,
    "code": 64,
    "prose": 64,
}
TRIAL = {str(i): 96 for i in range(30)}
ARMS = ("wide", "ruler")


def require(ok):
    if not ok:
        raise ValueError("invalid RULER receipt")


def records(name):
    return map(
        json.loads, Path(__file__).with_name(name + ".jsonl").read_text().splitlines()
    )


def audit(rows, items, turns):
    data = {}
    for i, (label, count) in enumerate(items.items()):
        keys = {}
        rounds = []
        n = None
        for t in range(turns):
            pair = {}
            for arm in ARMS[:: 1 - 2 * ((i + t) % 2)]:
                r = next(rows, None)
                require(r is not None)
                n = n or r["n"]
                require(
                    (label, arm, t, n, count)
                    == (r["case"], r["arm"], r["turn"], r["n"], r["count"])
                    and 0 < n <= 16385 - count
                    and 0 < r["first"] < r["wall"] < 1e6
                )
                h, c, p, b, d, a = r["counters"]
                require(keys.setdefault(arm, r["counters"]) == r["counters"])
                require(
                    0 <= a <= h <= p
                    and c + h == count - 1
                    and 0 <= b <= c
                    and b <= d <= 15 * b
                    and a <= d <= p
                    and (arm == "ruler" or b == 0)
                )
                pair[arm] = r
            if t:
                rounds.append(pair)
        require(next(rows, None) == {"case": label, "stops": 3, "resume": 24})
        data[label] = rounds
    require(next(rows, None) is None)
    return data


def summary(data):
    pairs = [p for case in data.values() for p in case]
    per_case = [
        median(100 * (1 - p["ruler"]["wall"] / p["wide"]["wall"]) for p in case)
        for case in data.values()
    ]
    result = {
        "saving": median(per_case),
        "wins": sum(x > 0 for x in per_case),
        "worst": min(per_case),
    }
    if len(data) >= 30:
        rng = Random(427)
        boot = sorted(
            median(rng.choices(per_case, k=len(per_case))) for _ in range(10000)
        )
        result["ci"] = [boot[249], boot[9749]]
    for arm in ARMS:
        calls = [p[arm] for p in pairs]
        intervals = sum(c["count"] - 1 for c in calls)
        hits, checks, trials, blocks, drafts, accepted = (
            sum(c["counters"][k] for c in calls) for k in range(6)
        )
        result[arm] = {
            "ms": median(c["wall"] for c in calls),
            "decode": 1000 * intervals / sum(c["wall"] - c["first"] for c in calls),
            "per_check": intervals / checks,
            "hits": hits,
            "trials": trials,
            "blocks": blocks,
            "pattern_drafts": drafts,
            "accepted": accepted,
        }
    return result


def show(name, sizes, turns):
    data = audit(records(name), sizes, turns)
    for label, case in data.items():
        s = summary({label: case})
        print(
            label,
            *(round(s[k]["decode"], 2) for k in ARMS),
            round(s["saving"], 3),
            *case[0]["ruler"]["counters"][3:],
        )
    print(json.dumps(summary(data)))


if __name__ == "__main__":
    show("pilot", PILOT, 5)
    show("trial", TRIAL, 6)
