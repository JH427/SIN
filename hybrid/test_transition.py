"""Numerical comparison of the C++ transition and independent Python matrix loop."""

import random
import unittest
from array import array

from .decode import Native, rotate
from .delta import Reference


class TestStep(unittest.TestCase):
    def test_native(self):
        gen = random.Random(617)
        a, b = Reference(), Native()
        for _ in range(3):
            q, k, v, g, beta = [
                array("f", (gen.uniform(lo, hi) for _ in range(n)))
                for n, lo, hi in (
                    (2048, -1, 1),
                    (2048, -1, 1),
                    (4096, -1, 1),
                    (32, -2, 0),
                    (32, 0, 1),
                )
            ]
            x = a.step(q, k, v, g, beta)
            y = b.step(q, k, v, g, beta)
            self.assertLess(max(abs(j - i) for i, j in zip(x, y, strict=True)), 2e-6)
            self.assertLess(
                max(abs(j - i) for i, j in zip(a.state(), b.state(), strict=True)), 2e-6
            )

    def test_rotary(self):
        x = array("f", range(256))
        w = array("f", [1]) * 256
        before = rotate(x, w, 0, 1e-6)
        after = rotate(x, w, 17, 1e-6)
        self.assertEqual(before[64:], after[64:])
        self.assertNotEqual(before[:64], after[:64])
        self.assertAlmostEqual(
            sum(t * t for t in before), sum(t * t for t in after), places=5
        )


if __name__ == "__main__":
    unittest.main()
