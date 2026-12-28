"""Scheduling checks independent of GPU timing, models and HIP libraries."""

import unittest

from .pipeline import LAST_PROMPT_WINNER, Pipeline, Pipeline27, Twin27, pipeline_type


class Trace:
    """A deterministic next-ID oracle; records target and predictor boundaries."""

    stream = Pipeline.stream
    generate = Pipeline.generate
    context = 4096
    cached = snapshot = mem = None
    draft_vocab = 65536
    early_text = True
    min_gap = gap = 0

    def __init__(self):
        self.ops = self
        self.calls = []

    def pipeline_reset(self, mem):
        self.calls.clear()
        return 0

    def forward(self, pos, tokens, bank, predict=False, score=True):
        self.calls.append((pos, len(tokens), predict, score))
        if not score:
            return []
        if predict or score == LAST_PROMPT_WINNER:
            return [tokens[-1] + 1]
        return [t + 1 for t in tokens]


class PromptTiles(unittest.TestCase):
    def test_first_id_precedes_final_draft(self):
        for tail in range(1, 17):
            with self.subTest(tail=tail):
                model = Trace()
                n = 16 + tail
                stream = model.stream(range(n), 7, set(), "mtp", width=3, tile=16)
                self.assertEqual(next(stream), n)
                self.assertEqual(
                    model.calls,
                    [
                        (0, 16, False, False),
                        (0, 16, True, False),
                        (16, tail, False, LAST_PROMPT_WINNER),
                    ],
                )
                self.assertEqual(list(stream), list(range(n + 1, n + 7)))
                self.assertEqual(model.calls[3], (16, tail, True, True))
                self.assertTrue(
                    all(c[3] != LAST_PROMPT_WINNER for c in model.calls[3:])
                )

    def test_twin_only_for_dense_short_context(self):
        meta = {"general.architecture": "qwen35"}
        self.assertIs(pipeline_type(meta), Pipeline27)
        self.assertIs(pipeline_type(meta, twin=True), Twin27)
        with self.assertRaises(ValueError):
            pipeline_type(meta, 4097, twin=True)
        with self.assertRaises(ValueError):
            pipeline_type({"general.architecture": "qwen35moe"}, twin=True)

    def test_cancel_and_restart(self):
        m = Trace()
        stream = m.stream(range(15), 8, set(), "mtp", width=3, tile=16)
        self.assertEqual(next(stream), 15)
        stream.close()
        self.assertEqual(len(m.calls), 1)
        self.assertIsNone(m.cached)
        result = m.generate(range(9), 4, {10}, "mtp", width=3, tile=16)
        self.assertEqual(result["ids"], [9, 10])
        self.assertEqual(result["reused"], 0)

    def test_default_keeps_original_schedule(self):
        m = Trace()
        m.early_text = False
        result = m.generate(range(15), 1, set(), tile=16)
        self.assertEqual(result["ids"], [15])
        self.assertEqual([c[1] for c in m.calls], [8, 4, 3])


if __name__ == "__main__":
    unittest.main()
