import unittest
from collections import Counter
from itertools import pairwise

from .design import ARMS, LENGTHS, order
from .report import records, report


class VelocityTests(unittest.TestCase):
    def test_order(self):
        for i in range(12):
            counts = Counter(p for t in range(1, 5) for p in pairwise(order(i, t)))
            self.assertEqual(counts, {(x, y): 1 for x in ARMS for y in ARMS if x != y})

    def test_byte_table(self):
        code = [
            -127,
            -104,
            -83,
            -65,
            -49,
            -35,
            -22,
            -10,
            1,
            13,
            25,
            38,
            53,
            69,
            89,
            113,
        ]
        words = [0xBFAD9881, 0xF6EADDCF, 0x26190D01, 0x71594535]
        table = b"".join(x.to_bytes(4, "little") for x in words)
        self.assertEqual(table, bytes(x & 255 for x in code))
        for i in range(65536):
            indexes = [(i >> (4 * j)) & 15 for j in range(4)]
            pair = bytes(table[b + (x & 7)] for b in (0, 8) for x in indexes)
            self.assertEqual(
                [pair[j + ((x & 8) >> 1)] for j, x in enumerate(indexes)],
                [table[x] for x in indexes],
            )

    def test_owners(self):
        for glu in (True, False):
            for size in (2, 4, 8):
                k = [int(f"{x:05b}"[::-1], 2) for x in range(32)]
                for active in range(1, size + 1):
                    writes = []
                    rows = 2 if glu else 4
                    for lane, key in enumerate(k):
                        if glu:
                            self.assertEqual(k[lane ^ 16], key ^ 1)
                            if key % 2:
                                continue
                            key //= 2
                        r, b = divmod(key, size)
                        if b < active and r < rows:
                            writes.append((r, b))
                    self.assertEqual(
                        sorted(writes),
                        [(r, b) for r in range(rows) for b in range(active)],
                    )

    def test_receipts(self):
        summary, hist = report(records())
        self.assertEqual(len(hist), len(LENGTHS))
        self.assertEqual(set(summary), set(ARMS[1:]))
