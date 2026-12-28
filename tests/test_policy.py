import tempfile
import unittest
from pathlib import Path

from qwen.policy import Policy, PredictivePolicy, SourceIndex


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


class SyntheticDraft:
    def __init__(self, keep=0):
        self.keep = keep
        self.calls = []

    def reusable(self, history):
        return min(self.keep, len(history) - 1)

    def propose(self, history, limit):
        self.calls.append(limit)
        return [17] * limit


class PredictiveTests(unittest.TestCase):
    def calibrated(self, moe=False):
        p = PredictivePolicy(7, moe)
        for _ in range(2):
            p.observe("plain", 0, 0, 1.0)
        return p

    def test_survival_censors_unverified_positions(self):
        for hits in range(8):
            p = self.calibrated()
            p.observe("lookup", 7, hits, 2.0)
            survival = list(p.survival("lookup", 7))
            expected = 1.0
            for i in range(7):
                if i < hits:
                    expected *= 2.5 / 3
                elif i == hits:
                    expected *= 1.5 / 3
                else:
                    expected *= 0.75
                self.assertAlmostEqual(survival[i], expected)
        p.observe("gpu", 0, 0, 1.1)
        self.assertEqual(p.trials["gpu", 0], 0)

    def test_gate_before_startup(self):
        history = list(range(512))
        for moe, keep, remaining, expected in [
            (False, 0, 8, "plain"),
            (False, 0, 128, "gpu"),
            (False, 510, 8, "gpu"),
            (True, 510, 128, "plain"),
        ]:
            with self.subTest(moe=moe, keep=keep, remaining=remaining):
                p = self.calibrated(moe)
                draft = SyntheticDraft(keep)
                lane, guesses = p.choose(
                    history, 7, None, None, draft, remaining=remaining
                )
                self.assertEqual(lane, expected)
                self.assertEqual(draft.calls, [2] if lane == "gpu" else [])
                self.assertEqual(len(guesses), sum(draft.calls))
                if lane == "plain":
                    reason = "gpu_skip_rate" if moe else "gpu_skip_catchup"
                    self.assertEqual(p.metrics()["predictive"]["gates"][reason], 1)

    def test_lane_competition_and_tail(self):
        p = self.calibrated()
        h = [1, 2, 3] * 3
        p.index(h)
        gpu, lookup, source = SyntheticDraft(), SyntheticDraft(), SyntheticDraft()
        self.assertEqual(
            p.choose(h, 1, source, lookup, gpu, remaining=2), ("source", [17])
        )
        p.observe("source", 1, 1, 8.0)
        self.assertEqual(
            p.choose(h, 1, source, lookup, gpu, remaining=2), ("lookup", [17])
        )
        self.assertEqual(
            p.choose(h, 0, source, lookup, gpu, remaining=1), ("plain", [])
        )
        self.assertEqual(gpu.calls, [])

    def test_expensive_even_when_accepted(self):
        p = self.calibrated()
        p.observe("gpu", 3, 3, 8.0)
        self.assertEqual(p.best("gpu", 7, 128), (1.0, 0))
        self.assertEqual(self.calibrated().best("gpu", 7, 128)[1], 2)

    def test_synthetic_rollout(self):
        # Arbitrary cost units, not measured time. Commit the verified prefix
        # and one correction/bonus, including in the final partial window.
        for matches, expected_widths in [(0, [2, 2, 1]), (7, [2, 3, 3, 2])]:
            p = PredictivePolicy(3, False)
            gpu = SyntheticDraft(keep=100)
            remaining = 16
            total = 0.0
            while remaining:
                h = list(range(20 - remaining))
                lane, proposal = p.choose(
                    h, min(3, remaining - 1), None, None, gpu, remaining=remaining
                )
                n = len(proposal)
                hits = min(n, matches)
                cost = 1.0 + 0.28 * n
                p.observe(lane, n, hits, cost)
                total += cost
                remaining -= hits + 1
                self.assertGreaterEqual(remaining, 0)
            self.assertEqual(gpu.calls, expected_widths)
            self.assertAlmostEqual(total, 8.8 if matches else 17.4)


if __name__ == "__main__":
    unittest.main()
