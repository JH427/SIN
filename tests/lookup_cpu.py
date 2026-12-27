"""Run after scheduler/build.sh: PYTHONPATH=. .venv/bin/python -BP tests/lookup_cpu.py"""

import random
import unittest

from qwen.lookup import Lookup


def reference(history, limit):
    # Most recent occurrence of the longest matching suffix, excluding itself.
    for length in range(len(history) - 1, 0, -1):
        suffix = history[-length:]
        for end in range(len(history) - 1, length - 1, -1):
            if history[end - length : end] == suffix:
                return history[end : end + limit]
    return []


class LookupTest(unittest.TestCase):
    def setUp(self):
        self.lookup = Lookup()
        self.addCleanup(self.lookup.close)

    def test_contract(self):
        propose = self.lookup.propose
        self.assertEqual(propose([], 3), [])
        self.assertEqual(propose([1], 3), [])
        self.assertEqual(propose([1, 2, 3], 3), [])
        self.assertEqual(propose([1, 2, 1], 0), [])
        self.assertEqual(propose([1, 2, 3, 1], 2), [2, 3])
        self.assertEqual(propose([1, 2, 3, 2, 4, 1, 2], 2), [3, 2])
        self.assertEqual(propose([1, 2, 1, 3, 1], 1), [3])
        self.assertEqual(propose([1, 2] * 4, 10), [1, 2])
        self.assertEqual(propose([0, 151643, 0], 2), [151643, 0])
        self.lookup.close()
        with self.assertRaises(RuntimeError):
            propose([1, 1], 1)

    def test_schedules(self):
        rng = random.Random(37)
        for n in (2, 9, 35, 63, 64, 65, 96, 128):
            for vocab in (1, 2, 4, 16, 256):
                for _ in range(10):
                    history = rng.choices(range(vocab), k=n)
                    limit = rng.randrange(1, n + 1)
                    self.assertEqual(
                        self.lookup.propose(history, limit), reference(history, limit)
                    )

    def test_large_frames_and_fallback(self):
        propose = self.lookup.propose
        # Sparse sample, but repeated motifs force budget exhaustion.
        motif = list(range(64))
        history = (motif * 4 + [999]) * 1024 + motif * 4
        self.assertEqual(propose(history, 65), [999] + motif)
        self.assertEqual(propose([1] * 100000, 8), [1])
        unique = list(range(100000))
        self.assertEqual(propose(unique + [0], 99999), unique[1:])
        self.assertEqual(propose([1, 7, 1], 1), [7])


if __name__ == "__main__":
    unittest.main()
