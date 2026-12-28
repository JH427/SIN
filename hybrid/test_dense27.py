"""Synthetic shape/dispatch tests; optionally check actual GGUFs via argv."""

import io
import sys
import unittest
from unittest.mock import patch

from .dense27 import DIMS, GROUPED, UNGROUPED, Dense27, layout


def fixture():
    meta = {"qwen35." + key: value for key, value in DIMS.items()}
    meta.update(
        {
            "general.architecture": "qwen35",
            "general.file_type": 15,
            "general.quantization_version": 2,
            "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        }
    )
    shapes, raw = {}, {}

    def add(name, kind, *shape):
        shapes[name] = shape
        raw[name] = (kind, len(raw) << 30)

    add("token_embd.weight", 12, 5120, 248320)
    add("output.weight", 14, 5120, 248320)
    add("output_norm.weight", 0, 5120)
    for i in range(65):
        p = f"blk.{i}."
        mixed = 14 if i in (*range(8), *range(10, 56, 3), *range(56, 65)) else 12
        for norm in ("attn_norm", "post_attention_norm"):
            add(p + norm + ".weight", 0, 5120)
        add(p + "ffn_gate.weight", 12, 5120, 17408)
        add(p + "ffn_up.weight", 12, 5120, 17408)
        add(p + "ffn_down.weight", mixed, 17408, 5120)
        if i == 64 or i % 4 == 3:
            add(p + "attn_q.weight", 12, 5120, 12288)
            add(p + "attn_k.weight", 12, 5120, 1024)
            add(p + "attn_v.weight", mixed, 5120, 1024)
            add(p + "attn_output.weight", 12, 6144, 5120)
            for norm in ("q", "k"):
                add(p + "attn_" + norm + "_norm.weight", 0, 256)
        else:
            add(p + "attn_qkv.weight", mixed, 5120, 10240)
            add(p + "attn_gate.weight", 12, 5120, 6144)
            add(p + "ssm_a", 0, 48)
            add(p + "ssm_dt.bias", 0, 48)
            for op in ("alpha", "beta"):
                add(p + "ssm_" + op + ".weight", 0, 5120, 48)
            add(p + "ssm_conv1d.weight", 0, 4, 10240)
            add(p + "ssm_norm.weight", 0, 128)
            add(p + "ssm_out.weight", 13, 6144, 5120)
    for norm in ("enorm", "hnorm", "shared_head_norm"):
        add("blk.64.nextn." + norm + ".weight", 0, 5120)
    add("blk.64.nextn.eh_proj.weight", 8, 10240, 5120)
    return meta, shapes, raw


def parse(meta, shapes, raw):
    # Stub only the shared GGUF parser; its bounds tests live in test_inspect.
    def directory(f, bindings):
        bindings.update(raw)
        f.seek(33)
        return meta, shapes, {}

    with patch("hybrid.dense27.directory", directory):
        return layout(io.BytesIO())


class Tests(unittest.TestCase):
    def test_plan(self):
        info, tensors = parse(*fixture())
        self.assertEqual(info["tensor_bytes"], 17095778304)
        self.assertEqual(info["nextn_tensor_bytes"], 289527808)
        self.assertEqual(info["backbone_state_f32_bytes"], 156893184)
        self.assertEqual(info["backbone_kv_f16_bytes_per_token"], 65536)
        self.assertEqual(info["attention"], list(range(3, 64, 4)))
        self.assertEqual(info["max_projection_columns"], 17408)
        self.assertEqual(info["max_projection_rows"], 248320)
        self.assertEqual(tensors["blk.0.ssm_out.weight"].stride, 24 * 176)
        self.assertEqual(tensors["blk.64.nextn.eh_proj.weight"].stride, 320 * 34)
        model = Dense27.__new__(Dense27)
        model.tensors = tensors
        self.assertEqual(model.rows("token_embd.weight", 1, 2), (64 + 2880, 5760))
        for args in [(-1,), (True,), (0, 0), (248319, 2)]:
            with self.assertRaises(ValueError):
                model.rows("token_embd.weight", *args)
        with self.assertRaises(ValueError):
            model.rows("output_norm.weight", 1)

    def test_reject(self):
        meta, shapes, raw = fixture()
        for key, value in [
            ("general.file_type", 17),
            ("qwen35.rope.dimension_count", 128),
            ("qwen35.attention.layer_norm_rms_epsilon", float("nan")),
        ]:
            with self.assertRaises(ValueError):
                parse({**meta, key: value}, shapes, raw)
        for name in (
            "blk.0.ssm_out.weight",
            "blk.64.nextn.eh_proj.weight",
            "blk.8.ffn_down.weight",
            "output_norm.weight",
        ):
            with self.assertRaises(ValueError):
                parse(meta, shapes, {**raw, name: (8 if raw[name][0] != 8 else 14, 0)})
            with self.assertRaises(ValueError):
                parse(meta, {**shapes, name: (1,)}, raw)
        with self.assertRaises(ValueError):
            parse(meta, {**shapes, "extra": (1,)}, {**raw, "extra": (0, 0)})

    def test_schedule(self):
        meta, shapes, raw = fixture()

        def swap(table):
            rename = {"blk.0.": "blk.3.", "blk.3.": "blk.0."}
            return {rename.get(k[:6], k[:6]) + k[6:]: v for k, v in table.items()}

        with self.assertRaisesRegex(ValueError, "schedule"):
            parse(meta, swap(shapes), swap(raw))

    def test_order(self):
        for i, h in enumerate(GROUPED):
            self.assertEqual(h % 16, i // 3)
            self.assertEqual(UNGROUPED[h], i)

    def test_real(self):
        if not models:
            self.skipTest("pass model files to python -m hybrid.test_dense27")
        expected = {
            "Q4_K_M": (17095778304, 289527808),
            "Q5_K_M": (19823058944, 324261888),
            "Q6_K": (22873411584, 361166848),
            "Q8_0": (29036089344, 451319808),
        }
        for path in models:
            with Dense27(path) as model:
                info = model.info
                print(info["profile"])
                self.assertEqual(
                    (info["tensor_bytes"], info["nextn_tensor_bytes"]),
                    expected[info["profile"]],
                )
                for name, t in model.tensors.items():
                    last = t.shape[1] - 1 if len(t.shape) == 2 else 0
                    self.assertLessEqual(sum(model.rows(name, last)), len(model.data))
            self.assertTrue(model.data.closed)


models = []
if __name__ == "__main__":
    models = sys.argv[1:]
    unittest.main(argv=sys.argv[:1])
