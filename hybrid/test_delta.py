"""Standalone recurrence correctness checks. Add --hip for device differential."""

import argparse
import math
import os
import random
import subprocess
import unittest
from array import array
from pathlib import Path

from .delta import D, Device, Reference

LIB = None


def build():
    root = Path(__file__).resolve().parents[1]
    dest = root / "build/delta"
    dest.mkdir(parents=True, exist_ok=True)
    library = dest / "libdelta.so"
    subprocess.run(
        [
            "hipcc",
            "-O2",
            "-fPIC",
            "--shared",
            "--offload-arch=gfx1151",
            root / "hybrid/delta.hip",
            "-o",
            library,
        ],
        check=True,
        env=dict(os.environ, TMPDIR=str(dest)),
    )
    return library


def token(rng, heads):
    def sample(n, low=-1, high=1):
        return array("f", (rng.uniform(low, high) for _ in range(n)))

    return (
        sample(16 * D),
        sample(16 * D),
        sample(heads * D),
        sample(heads, -2, 0),
        sample(heads, 0, 1),
    )


class DeltaTest(unittest.TestCase):
    def test_analytic(self):
        # First write, then read with no write. Include a zero-norm key.
        layers = [Reference(1, 2)]
        if LIB:
            layers.append(self.enterContext(Device(LIB, 1, 2)))
        zero = array("f", [0]) * D
        x = zero[:]
        x[0] = 1
        for layer in layers:
            y = layer.step(x, x, x + x, array("f", [0, 0]), array("f", [1, 0]))
            self.assertAlmostEqual(y[0], 1 / (1.000001 * math.sqrt(D)), places=6)
            self.assertEqual(y[D:], zero)
            z = layer.step(
                x, zero, zero + zero, array("f", [-math.log(2), 0]), array("f", [1, 1])
            )
            self.assertAlmostEqual(z[0], y[0] / 2, places=6)
            before = layer.checkpoint()
            with self.assertRaises(ValueError):
                layer.restore(Reference(2, 2).checkpoint())
            self.assertEqual(before, layer.checkpoint())

    def test_branches(self):
        for heads in (32, 48):
            with self.subTest(heads=heads):
                self.branch(heads)

    def branch(self, heads):
        rng = random.Random(211 + heads)
        layers = [Reference(16, heads)]
        if LIB:
            layers.append(self.enterContext(Device(LIB, 16, heads)))
        peaks = {"output": 0, "state": 0}

        def compare(name, a, b):
            self.assertEqual(len(a), len(b))
            self.assertTrue(all(map(math.isfinite, a)))
            self.assertTrue(all(map(math.isfinite, b)))
            err = max(abs(x - y) for x, y in zip(a, b))
            peaks[name] = max(peaks[name], err)
            self.assertLessEqual(err, 2e-6)

        def advance(inputs):
            out = [layer.step(*inputs) for layer in layers]
            if LIB:
                compare("output", *out)
                compare("state", *(layer.state() for layer in layers))
            return [x.tobytes() for x in out]

        def save():
            return [layer.checkpoint() for layer in layers]

        def restore(checkpoints):
            for layer, snap in zip(layers, checkpoints):
                layer.restore(snap)
            self.assertEqual(save(), checkpoints)

        prefix, a, b, c, other = (token(rng, heads) for _ in range(5))
        advance(prefix)
        advance(a)
        fork = save()
        expected = advance(b), advance(c)
        end = save()
        restore(fork)
        alternate = advance(other)
        for x, y in zip(alternate, expected[0]):
            self.assertNotEqual(x, y)
        restore(fork)
        self.assertEqual((advance(b), advance(c)), expected)
        self.assertEqual(save(), end)
        for layer in layers:
            self.assertEqual(layer.position, 4)
        if LIB:
            print(f"16/{heads} heads: peak absolute error {peaks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hip", action="store_true")
    if parser.parse_args().hip:
        LIB = build()
    unittest.main(argv=["hybrid.test_delta"])
