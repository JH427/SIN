"""CPU-only one-layer cache checks, with the synchronous HIP copy stubbed."""

import ctypes as C
import mmap
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qwen.gguf import Config, Tensor
from qwen.shnf import HEADER, ROW, SIZE, D, E, K, R, verify
from qwen.shnf_cache import open_cached


class CacheTest(unittest.TestCase):
    def test_lifecycle(self):
        base = Path("build/shnf")
        base.mkdir(parents=True, exist_ok=True)
        with (
            tempfile.TemporaryDirectory(dir=base) as tmp,
            mmap.mmap(-1, 2 * SIZE) as src,
        ):
            root = Path(tmp)
            address = C.addressof(C.c_char.from_buffer(src))
            model = SimpleNamespace(
                data=src,
                address=address,
                start=0,
                cfg=Config(D, 16, 2, R, 1, 1, 16, E, K),
            )
            ts = [Tensor() for _ in range(15)]
            ts[11] = Tensor(address, 12, D, R, E, 32)
            ts[12] = Tensor(address + SIZE, 12, D, R, E, 32)
            src[0], src[SIZE], src[-1] = 1, 2, 3

            def launch(cfg, tensors, count, read):
                p = read(0)
                if not p:
                    return None
                self.assertEqual(C.string_at(p, 1), src[:1])
                self.assertEqual(C.string_at(p + ROW, 1), b"\x02")
                self.assertEqual(C.string_at(p + 2 * SIZE - 1, 1), b"\x03")
                return 42

            lib = SimpleNamespace(wf_q_open_shnf=Mock(side_effect=launch))

            def load():
                return open_cached(lib, model, ts, root)

            ts[12].type = 14
            with self.assertRaisesRegex(ValueError, "Q4_K"):
                load()
            lib.wf_q_open_shnf.assert_not_called()
            ts[12].type = 12
            with (
                patch("qwen.shnf_cache.write_layer", side_effect=OSError("full")),
                self.assertRaisesRegex(OSError, "full"),
            ):
                load()
            self.assertFalse(list(root.iterdir()))
            self.assertEqual(load(), 42)
            (path,) = root.glob("*.shnf")
            with (
                path.open("rb") as file,
                mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data,
                memoryview(src)[:SIZE] as gate,
                memoryview(src)[SIZE:] as up,
            ):
                verify(data, (gate, up), 0)
            with patch("qwen.shnf_cache.write_layer", side_effect=AssertionError):
                self.assertEqual(load(), 42)
            with path.open("r+b") as file:
                file.seek(HEADER + 2 * SIZE - 1)
                file.write(b"\x00")
            with self.assertRaisesRegex(ValueError, "payload mismatch"):
                load()
            with path.open("r+b") as file:
                file.write(b"BAD!")
            with self.assertRaisesRegex(ValueError, "header mismatch"):
                load()
            path.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "length"):
                load()
            src[0] = 4
            self.assertEqual(load(), 42)
            self.assertEqual(len(list(root.glob("*.shnf"))), 2)


if __name__ == "__main__":
    unittest.main()
