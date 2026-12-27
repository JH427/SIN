"""CPU-only structural and native branch selection tests."""

import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from .inspect_model import directory, plan

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/hybridmap"


def setUpModule():
    BUILD.mkdir(parents=True, exist_ok=True)


def string(value):
    return struct.pack("<Q", len(value)) + value


def fixture(offset=32):
    data = struct.pack("<4sIQQ", b"GGUF", 3, 2, 1)
    data += string(b"general.architecture") + struct.pack("<I", 8) + string(b"qwen35")
    for key, pos in [(b"a", 0), (b"b", offset)]:
        data += string(key) + struct.pack("<IQIQ", 1, 8, 0, pos)
    return data + bytes(-len(data) % 32 + 64)


class Inspector(unittest.TestCase):
    def parse(self, data):
        with tempfile.TemporaryFile(dir=BUILD) as f:
            f.write(data)
            f.seek(0)
            return directory(f)

    def test_bounds(self):
        self.assertEqual(self.parse(fixture())[2], {"F32": 2})
        for bad in [
            fixture(0),
            fixture(1),
            fixture()[:-1],
            fixture()[:24] + b"\xff" * 8,
            fixture()[:8] + b"\xff" * 16,
            b"",
        ]:
            with self.assertRaises(ValueError):
                self.parse(bad)

    def test_layout(self):
        dims = {
            "block_count": 3,
            "nextn_predict_layers": 1,
            "embedding_length": 1,
            "attention.head_count": 1,
            "attention.head_count_kv": 1,
            "attention.key_length": 1,
            "attention.value_length": 1,
            "feed_forward_length": 1,
            "full_attention_interval": 2,
        }
        dims.update(
            {
                "ssm." + k: 1
                for k in (
                    "group_count",
                    "time_step_rank",
                    "state_size",
                    "inner_size",
                    "conv_kernel",
                )
            }
        )
        meta = {"qwen35." + k: v for k, v in dims.items()}
        meta["general.architecture"] = "qwen35"
        t = {
            "token_embd.weight": (1, 2),
            "output.weight": (1, 2),
            "output_norm.weight": (1,),
        }
        for i in range(3):
            prefix = f"blk.{i}."
            vectors = ["attn_norm", "post_attention_norm"]
            matrices = ["ffn_down", "ffn_up", "ffn_gate"]
            if i == 1:  # deliberately disagree with full_attention_interval
                vectors.append("ssm_norm")
                matrices += ["attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"]
                t[prefix + "ssm_a"] = t[prefix + "ssm_dt.bias"] = (1,)
                t[prefix + "attn_qkv.weight"] = t[prefix + "ssm_conv1d.weight"] = (1, 3)
            else:
                vectors += ["attn_q_norm", "attn_k_norm"]
                matrices += ["attn_output", "attn_k", "attn_v"]
                t[prefix + "attn_q.weight"] = (1, 2)
            if i == 2:
                vectors += ["nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm"]
                t[prefix + "nextn.eh_proj.weight"] = (2, 1)
            for key in vectors + matrices:
                t[prefix + key + ".weight"] = (1,) if key in vectors else (1, 1)
        result = plan(meta, t, {})
        self.assertFalse(result["interval_matches"])
        self.assertEqual(
            [result[k] for k in ("attention", "recurrent", "mtp")], [[0], [1], [2]]
        )
        for bad in [
            {"blk.2.nextn.eh_proj.weight": (1, 2)},
            {"blk.0.ssm_a": (1,)},
            {"blk.1.ssm_conv1d.weight": (3, 1)},
        ]:
            with self.assertRaises(ValueError):
                plan(meta, t | bad, {})

    def test_native_tree(self):
        with tempfile.TemporaryDirectory(dir=BUILD) as folder:
            exe = Path(folder) / "test"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    ROOT / "hybrid/mtp_test.cpp",
                    "-o",
                    exe,
                ],
                check=True,
                env=dict(os.environ, TMPDIR=folder),
            )
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
