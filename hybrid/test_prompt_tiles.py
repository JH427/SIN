"""Scheduling checks independent of GPU timing, models and HIP libraries."""

import unittest
from unittest.mock import patch

from .pipeline import (
    LAST_PROMPT_WINNER,
    Pipeline,
    Pipeline27,
    Twin27,
    bulk_library,
    pipeline_type,
)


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
    def test_quad_library(self):
        with patch("hybrid.pipeline.Path.is_file", return_value=True):
            for base, lib in [
                ("pipeline", "pipeline"),
                ("pipeline-long", "pipeline-long"),
                ("pipeline27-long", "pipeline27-long"),
                ("four-long", "four"),
                ("pipeline27-twin", "pipeline27"),
            ]:
                self.assertEqual(
                    bulk_library(base + ".so", True, False, quad=True), lib + "-quad.so"
                )
            for wide, wave, span in [
                (False, False, False),
                (True, True, False),
                (True, False, True),
            ]:
                with self.assertRaises(ValueError):
                    bulk_library("pipeline.so", wide, wave, span, True)
        with (
            patch("hybrid.pipeline.Path.is_file", return_value=False),
            self.assertRaisesRegex(ValueError, "make quad"),
        ):
            bulk_library("pipeline.so", True, False, quad=True)

    def test_wide_prompt_boundaries(self):
        model = Trace()
        with self.assertRaises(ValueError):
            model.generate(range(150), 4, set(), tile=128)
        model.prompt_rows = 128
        with self.assertRaises(ValueError):
            model.generate(range(520), 4, set(), tile=512)
        model.prompt_rows = 512
        for tile in (32, 64, 128, 256, 512):
            for tail in (
                1,
                7,
                16,
                17,
                31,
                32,
                63,
                64,
                127,
                128,
                255,
                256,
                257,
                511,
                512,
            ):
                if tail > tile:
                    continue
                n = tile * 2 + tail
                r = model.generate(range(n), 9, set(), "mtp", tile=tile, width=4)
                self.assertEqual(r["ids"], list(range(n, n + 9)))
                self.assertEqual(
                    model.calls[4], (tile * 2, tail, False, LAST_PROMPT_WINNER)
                )
                self.assertEqual(model.calls[5], (tile * 2, tail, True, True))
        model.early_text = False
        with self.assertRaises(ValueError):
            model.generate(range(150), 4, set(), tile=128)

    def test_wide_snapshot_keeps_last_short_boundary(self):
        model = Trace()
        model.prompt_rows = 128
        model.snapshot = True
        records = []
        model.checkpoint = lambda pos, bank, restore: records.append((pos, restore))
        model.generate(range(255), 6, set(), "mtp", tile=128, width=3)
        hit = model.generate(range(269), 6, set(), "mtp", tile=128, width=3)
        self.assertEqual(hit["reused"], 240)
        self.assertEqual(records, [(240, False), (240, True), (256, False)])
        self.assertEqual(hit["ids"], list(range(269, 275)))

    def test_layered_prefix(self):
        m = Trace()
        m.prompt_rows = 128
        m.snapshot = True
        records = []
        m.checkpoint = lambda pos, bank, restore, root=False: records.append(
            (pos, restore, root)
        )
        ids = list(range(255))
        opts = {"tile": 128, "width": 3, "prefix_boundary": 160, "layered": True}

        def call(mode="mtp"):
            return m.generate(ids, 6, set(), mode, **opts)["reused"]

        with self.assertRaisesRegex(ValueError, "layered reuse"):
            call()
        m.root_snapshot = True
        self.assertEqual(call(), 0)
        self.assertEqual(records, [(160, False, True), (240, False, False)])
        self.assertEqual(call(), 240)
        self.assertEqual(records[-1], (240, True, False))
        ids[240] += 1
        self.assertEqual(call(), 160)
        self.assertEqual(records[-2:], [(160, True, True), (240, False, False)])
        ids[160] += 1
        self.assertEqual(call(), 0)
        self.assertEqual(call("serial"), 0)
        self.assertEqual(call("serial"), 240)
        stream = m.stream(ids, 6, set(), "serial", **opts)
        next(stream)
        stream.close()
        self.assertIsNone(m.root_cached)
        self.assertIsNone(m.cached)
        self.assertEqual(call("serial"), 0)
        opts["prefix_boundary"] = 176
        self.assertEqual(call("serial"), 0)
        ids[:] = ids[:184]
        self.assertEqual(call("serial"), 176)
        self.assertIsNone(m.cached)
        self.assertEqual(call("serial"), 176)
        m.generate(ids, 6, set(), "serial", tile=128)
        self.assertIsNone(m.root_cached)
        self.assertEqual(call("serial"), 0)

    def test_repository_boundary(self):
        m = Trace()
        m.prompt_rows = 128
        m.snapshot = True
        records = []
        m.checkpoint = lambda pos, bank, restore: records.append((pos, restore))
        ids = list(range(367))

        def call(at=160, mode="mtp"):
            return m.generate(
                ids, 8, set(), mode, tile=128, width=4, prefix_boundary=at
            )

        for bad in (0, 3, 17, 160.0, 368, 384):
            with self.assertRaisesRegex(ValueError, "invalid prefix boundary"):
                call(bad)
        self.assertEqual(call()["reused"], 0)
        ids[161] += 2
        self.assertEqual(call()["reused"], 160)
        self.assertEqual(records, [(160, False), (160, True)])
        ids[160] += 1
        self.assertEqual(call()["reused"], 0)
        self.assertEqual(call(192)["reused"], 0)
        self.assertEqual(call(192, "serial")["reused"], 0)
        stream = m.stream(ids, 8, set(), "serial", tile=128, prefix_boundary=192)
        next(stream)
        stream.close()
        self.assertEqual(call(192, "serial")["reused"], 0)
        m.snapshot = None
        with self.assertRaisesRegex(ValueError, "invalid prefix boundary"):
            call()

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

    def test_elastic_rollback_guard(self):
        m = Trace()
        m.draft_ramp = 4
        with self.assertRaisesRegex(ValueError, "16-bank"):
            m.generate([0], 64, set(), "mtp", width=4)
        m.verification_banks = 16
        m.pipeline_banks = lambda: 6
        with self.assertRaisesRegex(ValueError, "16-bank"):
            m.generate([0], 64, set(), "mtp", width=4)
        m.pipeline_banks = lambda: 16
        result = m.generate([0], 64, set(), "mtp", width=4)
        self.assertEqual(result["ids"], list(range(1, 65)))
        self.assertEqual(
            [c[1] for c in m.calls if not c[2]], [1, 5, 5, 5, 9, 13, 16, 10]
        )
        self.assertEqual(result["extended"], 4)
        result = m.generate([0], 64, {19}, "mtp", width=4)
        self.assertEqual(result["ids"], list(range(1, 20)))
        result = m.generate([0], 32, set(), "perturb", width=4)
        self.assertEqual(result["ids"], list(range(1, 33)))
        self.assertEqual(result["hits"], 0)
        self.assertEqual(result["extended"], 0)

    def test_elastic_reset_after_miss(self):
        m = Trace()
        m.verification_banks = 16
        m.pipeline_banks = lambda: 16
        m.draft_ramp = 4
        oracle = m.forward

        def miss(pos, tokens, bank, predict=False, score=True):
            result = oracle(pos, tokens, bank, predict, score)
            if predict and pos == 16:
                result[0] += 1
            return result

        m.forward = miss
        result = m.generate([0], 52, set(), "mtp", width=4)
        self.assertEqual(result["ids"], list(range(1, 53)))
        self.assertEqual(
            [c[1] for c in m.calls if not c[2]][:8], [1, 5, 5, 5, 9, 5, 5, 5]
        )

    def test_default_keeps_original_schedule(self):
        m = Trace()
        m.early_text = False
        result = m.generate(range(15), 1, set(), tile=16)
        self.assertEqual(result["ids"], [15])
        self.assertEqual([c[1] for c in m.calls], [8, 4, 3])


if __name__ == "__main__":
    unittest.main()
