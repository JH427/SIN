"""Model-free native layout, offset and round trip checks. Run after make wave32-test."""

import io
import random
import unittest

from .wave import HEAD, bind_weight, convert, transforms


class Wave(unittest.TestCase):
    def test_pair(self):
        for kind, stride, width in (
            (23, 1088, 2048),
            (12, 1152, 2048),
            (13, 1408, 2048),
            (14, 4200, 5120),
            (8, 5440, 5120),
        ):
            rows = 4097
            size = stride * rows
            names = ["blk.0.ffn_" + k + "_exps.weight" for k in ("gate", "up")]
            entries = [
                [name, 24 + 8 * i, i * size, size, kind, i * size]
                for i, name in enumerate(names)
            ]
            ops = transforms({"rows": entries, "wave32": width})
            src = random.Random(123).randbytes(2 * size)
            packed = b"".join(convert(io.BytesIO(src), 0, ops[names[0]]))
            self.assertEqual(
                packed[: 2 * stride], src[:stride] + src[size : size + stride]
            )
            for side, name in enumerate(names):
                self.assertEqual(
                    bind_weight(name, kind, side * size, (width, rows), stride, ops),
                    (kind, side * stride, stride * 2),
                )
                recovered = b"".join(convert(io.BytesIO(packed), 0, ops[name], True))
                self.assertEqual(recovered, src[side * size : (side + 1) * size])
            entries[1][-1] += 1
            with self.assertRaises(ValueError):
                transforms({"rows": entries, "wave32": width})

    def test_head(self):
        src = random.Random(33).randbytes(HEAD * 2001)
        op = (["output.weight", 24, 0, len(src), 8, 0], None, HEAD, 0)
        packed = b"".join(convert(io.BytesIO(src), 0, op))
        self.assertEqual(
            packed[:128], b"".join(src[i : i + 2] for i in range(0, HEAD, 34))
        )
        self.assertEqual(packed[128:160], src[2:34])
        self.assertEqual(b"".join(convert(io.BytesIO(packed), 0, op, True)), src)
        with self.assertRaises(ValueError):
            list(convert(io.BytesIO(src[:-1]), 0, op))


if __name__ == "__main__":
    unittest.main()
