"""CPU-only checks with sparse, anonymous GGUF fixtures (Linux)."""

import contextlib
import io
import math
import os
import struct
import tempfile
import unittest

from . import qwen4 as q
from .inspect_model import TYPES, directory
from .ple4 import MULT, OFFSETS, SIZES


def string(s):
    return struct.pack("<Q", len(s)) + s.encode()


def fixture(meta, layout):
    data = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(layout), len(meta)))
    for key, value in meta.items():
        data += string(key)
        if isinstance(value, str):
            data += struct.pack("<I", 8) + string(value)
        elif isinstance(value, tuple):
            subtype, elements = value
            data += struct.pack("<IIQ", 9, subtype, len(elements))
            data += struct.pack(
                "<" + {5: "i", 10: "Q"}[subtype] * len(elements), *elements
            )
        else:
            data += struct.pack("<II", 4, value)
    offset = 0
    ids = {v[0]: k for k, v in q.FORMATS.items()}
    for name, (shape, label) in layout.items():
        offset += -offset % 32
        data += string(name) + struct.pack("<I", len(shape))
        data += struct.pack("<" + "Q" * len(shape), *shape)
        kind = ids[label]
        data += struct.pack("<IQ", kind, offset)
        _, block, size = q.FORMATS[kind]
        offset += math.prod(shape) // block * size
    # Some standalone Linux Python builds omit the optional memfd wrapper.
    f = (
        os.fdopen(os.memfd_create("fixture"), "w+b")
        if hasattr(os, "memfd_create")
        else tempfile.TemporaryFile()
    )
    f.write(data)
    f.truncate(len(data) + -len(data) % 32 + offset)
    f.seek(0)
    return f


def metadata(part):
    meta = {}
    if part != 2:
        meta.update({"split.no": part, "split.count": 2, "split.tensors.count": 912})
    if part != 1:
        meta["general.architecture"] = "qwen4exp"
        dims = q.DIMS | q.PLE if part == 0 else q.DIMS
        meta.update({"qwen4exp." + key: val for key, val in dims.items()})
    if part == 0:
        meta.update(
            {
                "qwen4exp.ple.eos_token_id": 248044,
                "qwen4exp.ple.layers": (5, (1,)),
                "qwen4exp.ple.layer_multipliers": (10, MULT),
                "qwen4exp.ple.head_offsets": (10, OFFSETS),
                "qwen4exp.ple.head_vocab_sizes": (10, SIZES),
            }
        )
    return meta


class Inspector(unittest.TestCase):
    def make(self, part, layout, overrides=None):
        f = fixture(metadata(part) | (overrides or {}), layout)
        self.addCleanup(f.close)
        return f"/proc/self/fd/{f.fileno()}"

    def test_stock(self):
        first = self.make(0, q.manifest())
        second = self.make(1, {q.TABLE: ((128, 160003584), "IQ4_NL")})
        sidecar = self.make(2, q.manifest(True))
        report = q.inspect_model(first, second, sidecar)
        self.assertFalse(report["executable"])
        self.assertEqual(report["shard_tensors"], [911, 1])
        self.assertEqual(report["tensors_by_type"]["IQ4_XS"], 16)
        self.assertEqual(report["ple_table_bytes"], 11520258048)
        self.assertEqual(report["sidecar_matching_shapes"], 32)
        self.assertEqual(report["sidecar_by_type"]["Q4_K"], 17)
        self.assertEqual(len(report["recurrent"]), 30)
        for paths in (
            (second, first, sidecar),
            (first, first, sidecar),
            (first, second, first),
        ):
            with self.assertRaises(ValueError):
                q.inspect_model(*paths)

    def test_ple_opt_in(self):
        meta = metadata(0) | {"qwen4exp.ple.other": (10, MULT)}
        with fixture(meta, {"a": ((8,), "F32")}) as f:
            default = directory(f, allow_split=True)[0]
            f.seek(0)
            enabled = directory(f, allow_split=True, qwen4_ple=True)[0]
        for key, value in meta.items():
            if isinstance(value, tuple):
                self.assertIsNone(default[key])
                self.assertEqual(
                    enabled[key], None if key.endswith("other") else value[1]
                )

    def test_bad_ple(self):
        for name, value in [
            ("layers", (5, (0,))),
            ("layers", (10, (1,))),
            ("layers", 1),
            ("layer_multipliers", (10, MULT[::-1])),
            ("head_offsets", (10, OFFSETS[:-1])),
            ("head_offsets", (10, OFFSETS[::-1])),
            ("head_vocab_sizes", (10, SIZES[::-1])),
            ("eos_token_id", 0),
        ]:
            path = self.make(0, q.manifest(), {"qwen4exp.ple." + name: value})
            with self.subTest(name=name), self.assertRaises(ValueError):
                q.read_part(path, 0)

    def test_bad_layout(self):
        for part, layout, overrides in [
            (0, q.manifest(), {"split.tensors.count": 911}),
            (1, {q.TABLE: ((128, 160003583), "IQ4_NL")}, {}),
            (2, q.manifest(True), {"qwen4exp.hyper_connection.count": 2}),
            (2, q.manifest(True) | {"blk.40.nextn.hnorm.weight": ((2048,), "F32")}, {}),
            (2, q.manifest(True) | {"output.weight": ((2048, 248320), "Q5_K")}, {}),
        ]:
            with self.assertRaises(ValueError):
                q.read_part(self.make(part, layout, overrides), part)

    def test_opt_in_and_bounds(self):
        self.assertNotIn(20, TYPES)
        self.assertNotIn(23, TYPES)
        for meta, shape, fmt, size in [
            (metadata(1), (8,), "F32", 32),
            (metadata(2), (2**20 + 1,), "F32", 4194308),
            (metadata(2), (256,), "IQ4_XS", 136),
            (metadata(2), (32,), "IQ4_NL", 18),
        ]:
            with fixture(meta, {"a": (shape, fmt)}) as f:
                with self.assertRaises(ValueError):
                    directory(f)
                f.seek(0)
                opts = {
                    "types_by_id": q.FORMATS,
                    "allow_split": True,
                    "max_extent": q.ROWS,
                }
                directory(f, **opts)
                self.assertEqual(
                    os.fstat(f.fileno()).st_size - size, (f.tell() + 31) // 32 * 32
                )
                f.truncate(os.fstat(f.fileno()).st_size - 1)
                f.seek(0)
                with self.assertRaises(ValueError):
                    directory(f, **opts)

    def test_private_errors(self):
        bad = self.make(
            0, {"secret": ((8,), "F32")}, {"general.architecture": "secret"}
        )
        for args in ([bad] * 3, ["secret"] * 3, ["secret"]):
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
                self.assertNotEqual(q.main(args), 0)
            self.assertNotIn("secret", buf.getvalue())
            self.assertNotIn(bad, buf.getvalue())
