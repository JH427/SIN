import tempfile
import unittest
from pathlib import Path

from qwen.policy import Policy, SourceIndex


class Tests(unittest.TestCase):
    def test_explicit_only(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "module.txt"
            path.write_text("abcdefg abcdeXY")
            source = SourceIndex([path], lambda t: list(t.encode()))
            self.assertEqual(source.propose(list(b" abcde"), 2), list(b"XY"))
            self.assertEqual(source.propose(list(b"abc"), 3), [])
            self.assertEqual(source.propose(list(b"bcde"), 1), [ord("f")])
            path.write_bytes(b"a" * 65537)
            with self.assertRaises(ValueError):
                SourceIndex([path], list)

    def test_cost_controls_width(self):
        p = Policy(5, False)
        p.observe("plain", 0, 0, 1)
        for _ in range(3):
            p.observe("gpu", 3, 3, 2)
        self.assertEqual(p.width, 4)
        for _ in range(4):
            p.observe("gpu", 3, 0, 4)
        self.assertLess(p.width, 4)
        self.assertGreater(p.cooldown["gpu"], 0)
        for _ in range(48):
            p.observe("plain", 0, 0, 1)
        self.assertEqual(p.cooldown["gpu"], 0)

    def test_suffix(self):
        p = Policy(3, False)
        h = [1, 2, 3, 4, 1, 2, 3]
        p.index(h)
        self.assertIn((1, 2, 3), p.seen)
        self.assertNotIn((3, 4, 4), p.seen)


if __name__ == "__main__":
    unittest.main()
