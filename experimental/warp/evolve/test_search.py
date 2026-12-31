"""The proposal space must not admit a model path, shell or larger verifier."""

import unittest

from .search import SEED, candidates, scores


class SearchTests(unittest.TestCase):
    def test_domain(self):
        initial = candidates(0, SEED)
        self.assertEqual(initial, [SEED, (2, 4), (6, 4), (8, 4)])
        for w, r in initial:
            self.assertEqual(candidates(1, (w, r)), [(w, 4), (w, 0), (w, 2), (w, 8)])
        for stage, parent in [(2, SEED), (1, (16, 4)), (0, (4, 0)), (1, ("path", 4))]:
            with self.assertRaises(ValueError):
                candidates(stage, parent)

    def test_measured_only(self):
        arms = candidates(0, SEED)
        rows = [[100, 50, 200, 100]] * 4
        self.assertEqual(scores(arms, rows), [1, 2, 0.5, 1])
        for invalid in [
            rows[:3],
            [[1] * 3] * 4,
            [[1, 2, 3, float("nan")]] * 4,
            [[1, 2, 3, 0]] * 4,
        ]:
            with self.assertRaises(ValueError):
                scores(arms, invalid)
