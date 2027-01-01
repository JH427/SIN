"""Scripted target, no model or GPU. Needs the normal tokenizer dependencies."""

import unittest
from types import SimpleNamespace

from .engine import generate


class Oracle:
    snapshot = cached = None
    verification_banks = 16
    draft_tail = draft_recall = early_text = True
    draft_ramp = 4
    ops = SimpleNamespace(pipeline_reset=lambda _: 0)
    mem = None
    context = 16384
    gap = 2
    min_gap = 1

    def __init__(self, history):
        self.ids = {str(i): 48 + i for i in range(10)}
        self.history = history
        self.corrected = []
        self.ranges = []

    def forward(self, pos, tokens, bank, predict=False, score=True):
        assert 0 <= bank < 16 and pos + len(tokens) <= self.context
        if predict == 2:
            return [255]
        if predict:
            assert pos == len(self.corrected)
            assert self.history[pos + 1 : pos + len(tokens) + 1] == tokens
            self.corrected.extend(tokens)
            return [255] if score else []
        self.ranges.append((pos, len(tokens)))
        assert self.history[pos] == tokens[0]
        out = self.history[pos + 1 : pos + len(tokens) + 1]
        return out if score else []


class EngineTest(unittest.TestCase):
    def test_wrong_suffix(self):
        prompt = list("".join(f"frame[{i}] = {i};\n" for i in range(18)).encode())
        for keep in range(1, 17):
            output = list(
                b"frame[18] = 18;\n"[:keep] + b"! broken sequence. Back to normal."
            )
            for stop in (set(), {33}, {output[0]}):
                e = Oracle(prompt + output)
                result = generate(e, e, prompt, len(output), stop)
                end = next(
                    (i + 1 for i, k in enumerate(output) if k in stop), len(output)
                )
                self.assertEqual(result["ids"], output[:end])
                self.assertEqual(result["checks"] + result["hits"], end - 1)
                if not stop:
                    self.assertGreaterEqual(result["pattern"][0], 1)
                self.assertTrue(
                    all(n <= 16 for pos, n in e.ranges if pos >= len(prompt))
                )

    def test_last_slot(self):
        for count in range(1, 19):
            prefix = list(b"A1;A2;A3;A4;")
            out = list(b"A5;A6;A7;A8;A9;A10;")[:count]
            e = Oracle(prefix + out)
            e.context = len(prefix) + count - 1
            self.assertEqual(generate(e, e, prefix, count, set())["ids"], out)
