"""CPU invariants for the experimental WARP references."""

import unittest
from collections import Counter
from itertools import pairwise, permutations

from .fractal import resolve
from .ignition import ARMS, order


class WarpTests(unittest.TestCase):
    def test_balanced_orders(self):
        turns = [order(i) for i in range(1, 5)]
        for row in [*turns, *zip(*turns, strict=True)]:
            self.assertCountEqual(row, ARMS)
        self.assertEqual(
            Counter(pair for row in turns for pair in pairwise(row)),
            Counter(permutations(ARMS, 2)),
        )

    def test_branch_selection(self):
        paths = [([2, 4], [3, 4, 99]), ([3, 5], [3, 5, 7])]
        for plan in (paths, paths[::-1]):
            self.assertEqual(resolve(plan, 9, set()), [3, 5, 7])
            self.assertEqual(resolve(plan, 1, set()), [3])
            self.assertEqual(resolve(plan, 9, {5}), [3, 5])
            self.assertEqual(resolve(plan, 9, {3}), [3])
        self.assertEqual(resolve(paths[:1], 9, set()), [3])

    def test_shared_prefix(self):
        paths = [([2, 4], [2, 5, 99]), ([2, 5], [2, 5, 7])]
        self.assertEqual(resolve(paths, 9, set()), [2, 5, 7])
        with self.assertRaises(ValueError):
            resolve(paths + [([2], [2, 6])], 9, set())
        with self.assertRaises(ValueError):
            resolve([([2], [2])], 2, set())

    def test_every_rejection_depth(self):
        draft = list(range(1, 16))
        for k in range(16):
            answers = draft[:k] + [42] * (16 - k)
            self.assertEqual(resolve([(draft, answers)], 16, set()), draft[:k] + [42])


if __name__ == "__main__":
    unittest.main()
