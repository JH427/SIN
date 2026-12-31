"""Ordered, not commutative, binary trees; every leaf carries output and lane."""

import unittest


def tree(outputs):
    lane = [[(j, i) for j in range(outputs)] for i in range(32)]
    control = lane
    for bit in (16, 8, 4, 2, 1):
        control = [
            list(zip(control[i], control[i + bit], strict=True)) for i in range(bit)
        ]

        # Simultaneously send odd entries from low lanes and even from high.
        def partner(i, j, bit=bit, lane=lane):
            even, odd = lane[i][j], lane[i][j + 1] if j + 1 < len(lane[i]) else None
            peer = lane[i ^ bit]
            if i & bit:
                return (peer[j + 1] if j + 1 < len(peer) else None, odd)
            return even, peer[j]

        lane = [[partner(i, j) for j in range(0, len(lane[i]), 2)] for i in range(32)]
    return [lane[int(f"{j:05b}"[::-1], 2)][0] for j in range(outputs)], control[0]


class Trees(unittest.TestCase):
    def test_ordered(self):
        for n in range(1, 33):
            with self.subTest(n=n):
                self.assertEqual(*tree(n))
