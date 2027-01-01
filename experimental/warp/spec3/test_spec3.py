"""CPU-only checks for proposal decisions, order and malformed receipts."""

import json
import unittest
from collections import Counter
from pathlib import Path

from .policy import ARMS, CASES, COUNT, Control, order
from .report import audit, summary


class SpecTests(unittest.TestCase):
    def test_brake(self):
        c = Control("brake")
        c.verified([3], [2, 1])
        self.assertEqual(c.threshold, 1)
        c.verified([1, 2, 3, 4], [9, 2, 3, 4, 5])
        self.assertEqual(c.hits, 0)
        self.assertEqual(c.threshold, 2.25)
        c.verified([1, 2, 3, 4], [0, 0, 0, 0, 0])
        self.assertEqual(c.threshold, 2.5)
        c.verified([1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6])
        self.assertEqual(c.threshold, 1)
        self.assertEqual((c.active, c.hits, c.proposals, c.prefix), (2, 5, 14, 8192))

    def test_burst(self):
        c = Control("burst")
        for token in (8191, 65536, 240000):
            c.verified([1], [token, 12000])
            self.assertEqual(c.prefix, 8192)
        c.verified([1, 2], [1, 8192, 60000])
        self.assertEqual(c.prefix, 16384)
        c.verified([3], [65535, 5])
        self.assertEqual(c.prefix, 65536)
        c.verified([1], [1, 42000])
        self.assertEqual(c.prefix, 65536)
        c.verified([1], [1, 18000])
        self.assertEqual(c.prefix, 8192)
        self.assertEqual(c.threshold, 1)
        with self.assertRaises(ValueError):
            c.verified([1], [3])
        with self.assertRaises(ValueError):
            Control("unknown")

    def test_ignored_rows(self):
        for arm in ARMS[1:]:
            a = Control(arm)
            b = Control(arm)
            a.verified([1, 2, 3, 4], [1, 9, 60000, 4, 1])
            b.verified([1, 2, 3, 4], [1, 9, 0, 0, 0])
            self.assertEqual(vars(a), vars(b))

    def test_schedule(self):
        prompts = [s for cases in CASES.values() for s in cases]
        self.assertEqual(len(set(prompts)), 12)
        for index in range(len(prompts)):
            rounds = [order(index, t) for t in range(1, 7)]
            self.assertEqual(len(set(rounds)), 6)
            for column in zip(*rounds, strict=True):
                self.assertEqual(Counter(column), dict.fromkeys(ARMS, 2))

    def test_audit(self):
        data = list(
            map(
                json.loads,
                Path(__file__).with_name("run.jsonl").read_text().splitlines(),
            )
        )
        groups = audit(data)
        self.assertEqual(len(groups), 12)
        metrics = summary(groups)
        for r in metrics.values():
            self.assertEqual(r["checks"] + r["hits"], 12 * (COUNT - 1))
        for bad in [data[:-1], data + data[:1], data[::-1]]:
            with self.assertRaises(ValueError):
                audit(bad)
        for changes in [
            {"wall_ms": float("nan")},
            {"counts": [0, 0, 1, 0, 0]},
            {"input": 0},
            {"turn": 3},
        ]:
            with self.assertRaises(ValueError):
                audit([data[0] | changes, *data[1:]])
