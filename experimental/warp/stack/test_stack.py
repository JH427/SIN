"""Independent small-tree oracles, standard library only."""

import unittest
from functools import cache
from itertools import product

from . import __main__ as stack


def minimum(parent):
    # Try every legal next row, including interleaved subtrees. A live parent
    # with no other pending child can donate its slot to the next update.
    @cache
    def search(todo):
        if not todo:
            return 0
        live = {parent[i] for i in todo} - todo - {-1}
        best = len(parent)
        for i in todo:
            if parent[i] in todo:
                continue
            rest = todo - {i}
            kept = live & {parent[j] for j in rest}
            best = min(best, max(1 + len(kept), search(rest)))
        return best

    return search(frozenset(range(len(parent))))


class StackTests(unittest.TestCase):
    def check_tree(self, parent):
        program = stack.schedule(parent)
        peak, steps = program
        self.assertEqual(peak, minimum(parent))
        self.assertEqual(peak, 1 + max(dst for _, _, dst in steps))
        self.assertEqual(sorted(i for i, _, _ in steps), list(range(len(parent))))
        actual = {}
        tape = tuple(range(len(parent)))
        stack.verify(program, tape, actual.__setitem__, -8)
        # Unbounded snapshot reference: compute in physical order, not DFS.
        banks = {-1: (-8,)}
        for i, p in enumerate(parent):
            banks[i] = banks[p] + (i,)
            self.assertEqual(actual[i], banks[i])
            state, updates, moves = stack.commit(parent, i, tape, -8)
            self.assertEqual(state, banks[i])
            self.assertEqual(updates, len(state) - 1)
            rows = list(tape)
            for j, src in enumerate(state[1:]):
                rows[j] = rows[src]
            self.assertEqual(tuple(rows[:updates]), state[1:])
            self.assertEqual(moves, sum(a != b for a, b in zip(tape, rows)))

    def test_exhaustive(self):
        for n in range(1, 8):
            for tail in product(*(range(i) for i in range(1, n))):
                self.check_tree((-1, *tail))

    def test_examples(self):
        for parent in stack.examples().values():
            self.check_tree(parent)

    def test_limits(self):
        for bad in ((), (0,), (-1, -1), (-1, 1), (-1, False), (-1,) + (0,) * 15):
            with self.assertRaises(ValueError):
                stack.schedule(bad)
        with self.assertRaises(ValueError):
            stack.commit((-1,), -1, (0,))

    def test_bytes(self):
        self.assertEqual(stack.FIXED + 6 * stack.BANK, 1_812_975_108)
        self.assertEqual(stack.MOVE, 1_089_536)
        self.assertEqual(stack.TAPE, 744_960)
