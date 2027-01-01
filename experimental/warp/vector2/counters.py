"""Allowlisted rocprofv3 extraction and known-load validation for gfx1151."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

FIELDS = (
    "SQ_WAVES",
    "GL2C_MC_RDREQ",
    "GL2C_EA_RDREQ_32B",
    "GL2C_EA_RDREQ_64B",
    "GL2C_EA_RDREQ_128B",
)


def check(ok):
    if not ok:
        raise ValueError("invalid vector probe")


def extract(path):
    launches = {}
    with open(path, newline="") as stream:
        for r in csv.DictReader(stream):
            name = r["Kernel_Name"]
            if "solo_stream(" in name:
                arm = "stream"
            elif "::solo_run<14, false, 5>" in name:
                arm = "solo"
            elif "::run<14, false, 5>" in name:
                arm = "wide"
            else:
                continue
            entry = launches.setdefault(
                r["Dispatch_Id"],
                {
                    "arm": arm,
                    "lanes": int(r["Grid_Size"]),
                    "vgpr": int(r["VGPR_Count"]),
                },
            )
            field = r["Counter_Name"]
            value = float(r["Counter_Value"])
            check(field in FIELDS and field not in entry and value.is_integer())
            entry[field] = int(value)
    return list(launches.values())


def inspect(rows):
    check([r["arm"] for r in rows] == ["stream"] * 4 + ["wide", "solo", "solo", "wide"])
    ratios = []
    for i, r in enumerate(rows):
        check(all(type(r[f]) == int and r[f] >= 0 for f in FIELDS))
        check(r["SQ_WAVES"] * 32 == r["lanes"])
        sizes = [r[k] for k in FIELDS[2:]]
        check(sum(sizes) == r["GL2C_MC_RDREQ"])
        if i < 4:
            size = 1 << (26 + i)
            check(r["lanes"] * 16 == size)
            ratios.append(
                sum(a * b for a, b in zip(sizes, (32, 64, 128), strict=True)) / size
            )
        else:
            check(r["lanes"] == (40960 if r["arm"] == "solo" else 81920) * 32)
    return ratios


def timings(rows):
    pairs = []
    for i in range(31):
        times = {}
        for arm in ("wide", "solo")[:: 1 - 2 * (i % 2)]:
            r = next(rows, None)
            check(r and r["arm"] == arm and r["turn"] == i and 0 < r["us"] < 1e6)
            times[arm] = r["us"]
        if i:
            pairs.append(times)
    check(next(rows, None) == {"equal": 81920} and next(rows, None) is None)
    return [median(t[arm] for t in pairs) for arm in ("wide", "solo")] + [
        median(100 * (1 - t["solo"] / t["wide"]) for t in pairs)
    ]


def read(name):
    return map(
        json.loads, Path(__file__).with_name(name + ".jsonl").read_text().splitlines()
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        stream, micro = sys.argv[1:]
        data = extract(stream) + extract(micro)
        inspect(data)
        for row in data:
            print(json.dumps(row))
    else:
        ratios = inspect(list(read("events")))
        print("nominal bytes / known bytes", ratios)
        print(
            "traffic calibration",
            "pass" if all(abs(1 - x) <= 0.05 for x in ratios) else "REJECT",
        )
        print("wide us, solo us, paired saving %", timings(read("micro")))
