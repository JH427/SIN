import unittest

from .counters import inspect, read, timings


class TestCounters(unittest.TestCase):
    def test_stream(self):
        rows = list(read("events"))
        ratios = inspect(rows)
        self.assertTrue(all(0.49 < r < 0.51 for r in ratios))
        rows[0]["SQ_WAVES"] += 1
        with self.assertRaises(ValueError):
            inspect(rows)

    def test_pairs(self):
        rows = list(read("micro"))
        timings(iter(rows))
        rows.pop()
        with self.assertRaises(ValueError):
            timings(iter(rows))
