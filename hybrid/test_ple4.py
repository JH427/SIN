"""CPU-only PLE tests; synthetic packed rows live in an anonymous sparse file."""

import os
import unittest

from . import ple4 as p
from .test_qwen4 import fixture, metadata

# Last-position indices from the local reference n-gram forward with a
# row-ID embedding instead of weights (base 10M, seed 1234, ordinal zero).
FIRST = (
    5097905, 16381525, 21449311, 37957787, 46786705, 51985063, 66657877, 76448629,
    85379535, 92528020, 103389005, 110147972, 126786392, 139840695, 147128010, 155762002,
)
TRIPLE = (
    1764879, 10601432, 26138404, 37791997, 49446328, 57408059, 68871835, 78489922,
    86709308, 91127701, 104383366, 118802336, 121360669, 132058981, 142294433, 158812204,
)
END = (
    3168473, 11415394, 28970740, 38483287, 47720969, 57125588, 61395000, 78852240,
    80458097, 96232244, 108354711, 117329257, 123873163, 139053556, 146565360, 157220186,
)


class Lookup(unittest.TestCase):
    def test_parameters(self):
        self.assertEqual(p.MULT, (23703573157769, 20109073645365, 8052911324071))
        self.assertEqual(p.OFFSETS, (
            0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
            80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444,
            150002747,
        ))
        self.assertEqual(sum(p.SIZES), 160003086)
        self.assertEqual(p.ROWS - sum(p.SIZES), 498)

    def test_hash(self):
        self.assertEqual(p._rows([1]), FIRST)
        self.assertEqual(p._rows([1, 2, 3]), TRIPLE)
        self.assertEqual(p._rows([248319, 248044]), END)
        self.assertEqual(p._rows([9, 248044, 1]), FIRST)
        self.assertEqual(p._rows([248044, 1, 2]), p._rows([1, 2]))
        self.assertEqual(p._rows([0] * 2045 + [1, 2, 3]), TRIPLE)
        self.assertEqual(p._rows([0, 0, 0]), p.OFFSETS)
        for bad in ([], [1] * 2049, [-1], [248320], [True], [1.0], [None, 1, 2, 3]):
            with self.assertRaises(ValueError):
                p._rows(bad)

    def test_packed(self):
        with fixture(metadata(1), {p.TABLE: ((128, p.ROWS), "IQ4_NL")}) as f:
            base = os.fstat(f.fileno()).st_size - 11520258048
            for i, row in enumerate(TRIPLE):
                os.pwrite(f.fileno(), bytes([i + 1]) * 72, base + row * 72)
            ple = p.PLE(f"/proc/self/fd/{f.fileno()}")
            self.addCleanup(ple.close)
            expected = b"".join(bytes([i]) * 72 for i in range(1, 17))
            self.assertEqual(ple.gather([1, 2, 3]), expected)
            self.assertEqual(ple.gather([0, 0, 0]), bytes(1152))
            f.truncate(base + TRIPLE[-1] * 72 + 71)
            with self.assertRaises(ValueError):
                ple.gather([1, 2, 3])
            ple.close()
            ple.close()
            with self.assertRaises(ValueError):
                ple.gather([1])

    def test_wrong_shard(self):
        for part, fmt in ((0, "IQ4_NL"), (1, "Q4_0")):
            with (
                fixture(metadata(part), {p.TABLE: ((128, p.ROWS), fmt)}) as f,
                self.assertRaises(ValueError),
            ):
                p.PLE(f"/proc/self/fd/{f.fileno()}")
