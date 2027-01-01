import unittest

from .policy import Structure
from .report import audit, records


class TestStructure(unittest.TestCase):
    def test_suffix(self):
        s = Structure(range(10))
        key = list(range(20, 29))
        value = list(range(50, 60))
        self.assertEqual(s.proposal(key + value + key, 15), value[:9])
        self.assertEqual(
            s.proposal(key + value + key + value[:5] + [99] + key, 15), value[:5]
        )
        self.assertEqual(s.proposal(key + value + key + [90] * 8 + key, 15), [])
        self.assertEqual(s.proposal(key + value + [80] * 4096 + key, 15), [])
        self.assertEqual(s.proposal(key + value + key, 3), [])
        self.assertEqual(s.proposal([20, 1, 21, 20, 2, 21, 20, 3, 21], 3), [20, 4, 21])

    def test_receipt(self):
        rows = list(records())
        self.assertEqual(len(audit(iter(rows))), 16)
        with self.assertRaises(ValueError):
            audit(iter(rows[:-1]))
        rows[1]["counters"][1] += 1
        with self.assertRaises(ValueError):
            audit(iter(rows))

    def test_descriptor(self):
        for n in range(1, 6):
            for expert in range(256):
                slots = [8 * i + (expert + i) % 8 for i in range(n)]
                desc = expert | (n << 8)
                packed = sum(v << (6 * i) for i, v in enumerate(slots))
                self.assertEqual(desc & 255, expert)
                self.assertLess(packed, 1 << 30)
                self.assertEqual(
                    [(packed >> (6 * i)) & 63 for i in range(desc >> 8)], slots
                )

    def test_rewrite(self):
        from .score import records, score

        rows = list(records())
        self.assertEqual(len(score(iter(rows))), 12)
        with self.assertRaises(ValueError):
            score(iter(rows[1:]))
