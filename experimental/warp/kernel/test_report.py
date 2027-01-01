"""Model-free receipt checks; synthetic records are not measured results."""

import unittest

from .report import ARMS, DEV, TEST, audit


def fixture(winner=1):
    rows = [{"arm": i, "r": r, "n": n, "block": b} for i, (r, n, b) in enumerate(ARMS)]
    for i, (r, c, t) in enumerate(DEV + TEST):
        held = i >= len(DEV)
        if i == len(DEV):
            rows.append({"winner": winner})
        ids = (
            list(range(len(ARMS))) if not held else list(dict.fromkeys([0, 1, winner]))
        )
        times = [
            [1 if a == winner else 2 for a in ids] for _ in range(9 if held else 7)
        ]
        rows.append(
            {
                "shape": i,
                "rows": r,
                "cols": c,
                "tokens": t,
                "arms": ids,
                "exact_per_arm": 4 * r * t,
                "cpu_samples": 128,
                "us": times,
            }
        )
    return rows


class TestReceipt(unittest.TestCase):
    def test_holdout_cannot_change_winner(self):
        for winner in (1, 5, 24):
            rows = fixture(winner)
            for row in rows[-len(TEST) :]:
                for round_ in row["us"]:
                    round_[-1] = 100
            self.assertEqual(audit(rows)[0][0][1], winner)

    def test_fail_closed(self):
        rows = fixture(2)
        for data in (rows[:-1], rows + [{}], rows[1:]):
            with self.assertRaises(ValueError):
                audit(data)
        for key, value in [
            ("arms", [1, 0, 2]),
            ("exact_per_arm", 0),
            ("cpu_samples", 0),
        ]:
            rows = fixture(2)
            rows[-1][key] = value
            with self.assertRaises(ValueError):
                audit(rows)
        for x in (0, -1, float("inf"), float("nan"), True):
            rows = fixture(2)
            rows[-1]["us"][0][1] = x
            with self.assertRaises(ValueError):
                audit(rows)
        rows = fixture(2)
        rows[-1 - len(TEST)]["winner"] = 1
        with self.assertRaises(ValueError):
            audit(rows)
