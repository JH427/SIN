"""Model-free relocation tests, including gaps and multi-section positional reads."""

import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from .format import compile_model, inspect, restore, verify
from .io import HEADER, Part, encode, manifest, mapping, model_open


def fake_plan(path, part=0):
    # Two opaque tensor payloads in reverse execution order, nonzero gaps.
    return {
        "decoder": "four" if path.name.startswith("four") else "qwen",
        "architecture": "qwen4exp" if path.name.startswith("four") else "qwen3",
        "size": path.stat().st_size,
        "start": 64,
        "tensors": [["b", 32, 96, 12, 0], ["a", 24, 64, 16, 0]],
    }


class Images(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.fixture("source")
        self.out = self.root / "result.shnf"
        fake = patch("forge.plan.plan", fake_plan)
        fake.start()
        self.addCleanup(fake.stop)

    def fixture(self, name):
        path = self.root / name
        buf = bytearray(os.urandom(115))
        buf[:8] = b"GGUF\3\0\0\0"
        struct.pack_into("<QQ", buf, 24, 0, 32)
        path.write_bytes(buf)
        return path

    def test_reversible(self):
        r = compile_model(self.src, self.out)
        self.assertTrue(r["verified"])
        self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
        with model_open(self.out) as f, mapping(f) as d:
            self.assertEqual(struct.unpack_from("<QQ", d, 24), (8192 - 64, 4096 - 64))
            self.assertEqual(d[4096:4108], self.src.read_bytes()[96:108])
        self.assertTrue(verify(self.out, self.src)["against"])
        raw = self.src.read_bytes()
        self.src.unlink()
        restore(self.out, self.src)
        self.assertEqual(self.src.read_bytes(), raw)
        with self.assertRaises(ValueError):
            verify(self.out, self.fixture("other"))

    def test_no_overwrite(self):
        self.out.write_bytes(b"original")
        with self.assertRaises(ValueError):
            compile_model(self.src, self.out)
        self.assertEqual(self.out.read_bytes(), b"original")
        with (
            patch("forge.format.reconstruct", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            compile_model(self.src, self.root / "cancel")
        self.assertEqual(len(list(self.root.iterdir())), 2)

    def test_sections(self):
        files = [self.fixture("four" + str(i)) for i in range(3)]
        compile_model(files[0], self.out, *files[1:])
        self.assertEqual(len(inspect(self.out)["parts"]), 3)
        for i, file in enumerate(files):
            with model_open(Part(self.out, i)) as f:
                self.assertEqual(
                    os.pread(f.fileno(), 16, f.base + 8192), file.read_bytes()[64:80]
                )
                self.assertEqual(len(f.read(1 << 24)), f.size)
        result = restore(self.out, self.root / "first.gguf")
        self.assertEqual(
            [Path(p).read_bytes() for p in result["restored"]],
            [p.read_bytes() for p in files],
        )

    def test_corruption(self):
        compile_model(self.src, self.out)
        data = self.out.read_bytes()
        for off in (0, 17, 64, HEADER, HEADER + 4096, len(data) - 1):
            bad = bytearray(data)
            bad[off] ^= 1
            self.out.write_bytes(bad)
            with self.assertRaises(ValueError):
                verify(self.out)
        self.out.write_bytes(data[:-1])
        with self.assertRaises(ValueError):
            inspect(self.out)

    def test_forged_range(self):
        compile_model(self.src, self.out)
        with self.out.open("r+b") as f:
            m = manifest(f)
            m["parts"][0]["offset"] = 0
            f.write(encode(m))
        with self.assertRaises(ValueError):
            inspect(self.out)


if __name__ == "__main__":
    unittest.main()
