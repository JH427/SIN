"""Shape screen only: Surge or Panel 12 against Wide, not the qualification comparison."""

from statistics import median

from .report import ROOT, check, read


def report(arm):
    rows = read(ROOT / (arm + ".jsonl"))
    header = next(rows)
    check(header["rows"] == sum(header["lengths"]) == 957 and header["equal"] is True)
    lengths = (
        (16, 19, 23, 24, 29, 31, 32, 40, 47, 56, 127, 128)
        if arm == "surge"
        else (256,) * 12
    )
    values = []
    for i, n in enumerate(lengths):
        pairs = []
        key = None
        for turn in range(5):
            trial = {}
            for name in ("wide", arm)[:: 1 - 2 * ((i + turn) % 2)]:
                row = next(rows)
                key = key or row["counters"]
                if arm == "panel12":
                    check(row["task"] == i)
                check(
                    (row["n"], row["turn"], row["arm"], row["counters"])
                    == (n, turn, name, key)
                    and 0 < row["first"] < row["wall"]
                    and key[0] + key[2] == 15
                )
                trial[name] = row
            if turn:
                pairs.append(trial)
        savings = [
            median(100 * (1 - p[arm][k] / p["wide"][k]) for p in pairs)
            for k in ("first", "wall")
        ]
        values.append(savings)
        print(arm, i, n, *(round(x, 3) for x in savings))
    check(next(rows, None) is None)
    if arm == "panel12":
        print("median", *(median(group) for group in zip(*values, strict=True)))
        print(
            "wins", *(sum(x > 0 for x in group) for group in zip(*values, strict=True))
        )


if __name__ == "__main__":
    for name in ("surge", "panel12"):
        report(name)
