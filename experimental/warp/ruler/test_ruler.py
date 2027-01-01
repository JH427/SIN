import unittest

from .pattern import Ruler
from .trial import requests


def encode(s):
    return list(s.encode("ascii"))


class TestRuler(unittest.TestCase):
    def setUp(self):
        self.r = Ruler(encode("0123456789"))

    def test_templates(self):
        self.assertEqual(len(set(requests().values())), 30)
        for fmt in ["item={};", "[{0:03d}] at {0}\n", "base/{}/index.csv\n"]:
            data = encode("".join(fmt.format(i) for i in range(6, 22)))
            for cut in range(len(data) // 2, len(data) - 15):
                self.assertEqual(
                    self.r.proposal(data[:cut], 15), data[cut : cut + 15], (fmt, cut)
                )

    def test_literals(self):
        seq = encode("the same.\n")
        for limit in range(16):
            self.assertEqual(self.r.proposal(seq * 4, limit), (seq * 2)[:limit])
        self.assertEqual(self.r.proposal(encode("No repeating suffix."), 15), [])
        self.assertEqual(self.r.proposal(encode("a1ba4ba8b"), 15), [])
        self.assertEqual(self.r.proposal(encode("a2ba1ba0b"), 15), [])
        self.assertEqual(self.r.proposal(encode("a3ba4ba5ba9"), 15), [])
        with self.assertRaises(ValueError):
            self.r.proposal([], 16)
        with self.assertRaises(ValueError):
            Ruler([1] * 10)


class Receipts(unittest.TestCase):
    def test_cases(self):
        from .report import PILOT, TRIAL, audit, records

        for name, items, turns in [("pilot", PILOT, 5), ("trial", TRIAL, 6)]:
            rows = list(records(name))
            audit(iter(rows), items, turns)
            with self.assertRaises(ValueError):
                audit(iter(rows[:-1]), items, turns)
            rows[2]["counters"][0] += 1
            with self.assertRaises(ValueError):
                audit(iter(rows), items, turns)
