import ctypes as C
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

from forge.io import model_open

from .gguf import BLOCKS, BPE, GGUF, Config, Tensor, require

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "runtime/lib/libsin.so"
lib = C.CDLL(str(LIB))
P, I, FP = C.c_void_p, C.c_int, C.POINTER(C.c_float)
for name, ret, args in [
    ("open", P, [C.POINTER(Config), C.POINTER(Tensor), I]),
    ("verify", I, [P, C.POINTER(I), I, I, C.POINTER(I)]),
    ("pairs", I, [P, I]),
    ("branch", I, [P, I]),
    ("exchange", I, [P, I, I]),
    ("online", I, [P, I]),
    ("wmma", I, [P, I]),
    ("grouped", I, [P, I]),
    ("rewind", I, [P, I]),
    ("batch", I, [P, C.POINTER(I), I, I, I, FP]),
    ("step", I, [P, I, I, FP]),
    ("trial", C.c_float, [P, I, I, FP, FP]),
    ("set", I, [P, I, I]),
    ("close", None, [P]),
    ("best", I, [P, FP]),
]:
    fn = getattr(lib, "wf_q_" + name)
    fn.restype, fn.argtypes = ret, args


def dot(model, tensor, row, x):
    # Independent scalar decoder; do not select a launch geometry until its
    # sampled rows agree with full precision accumulation on host.
    t = tensor.type
    n, size = BLOCKS[t]
    offset = tensor.p - model.address + row * tensor.cols // n * size
    data = model.data
    total = 0.0
    for j in range(0, tensor.cols, n):
        a = data[offset : offset + size]
        offset += size
        if t == 0:
            total += struct.unpack("<f", a)[0] * x[j]
        elif t in (2, 3):
            scale = struct.unpack_from("<e", a)[0]
            bias = -8 * scale if t == 2 else struct.unpack_from("<e", a, 2)[0]
            for i, pair in enumerate(a[-16:]):
                total += (scale * (pair % 16) + bias) * x[j + i] + (
                    scale * (pair // 16) + bias
                ) * x[j + 16 + i]
        elif t == 12:
            d, m = struct.unpack_from("<ee", a)
            sc = [v % 64 for v in a[4:8]] + [
                v % 16 + 16 * (h // 64) for v, h in zip(a[12:16], a[4:8])
            ]
            mn = [v % 64 for v in a[8:12]] + [
                v // 16 + 16 * (h // 64) for v, h in zip(a[12:16], a[8:12])
            ]
            for i in range(256):
                pair = a[16 + 32 * (i // 64) + i % 32]
                total += (
                    sc[i // 32] * d * (pair % 16 if i % 64 < 32 else pair // 16)
                    - mn[i // 32] * m
                ) * x[j + i]
        else:
            d = struct.unpack_from("<e", a, 208)[0]
            sc = struct.unpack_from("<16b", a, 192)
            for i in range(128):
                idx = i // 64 * 128 + i % 64
                high = a[128 + i // 64 * 32 + i % 32] >> (2 * ((i // 32) % 2))
                for v, k in (
                    (a[i] % 16 + 16 * (high % 4), idx),
                    (a[i] // 16 + 16 * ((high >> 4) % 4), idx + 64),
                ):
                    total += d * (v - 32) * sc[k // 16] * x[j + k]
    return total


def identity(file, model):
    st = os.fstat(file.fileno())
    # Use local immutable snapshot identity + GGUF header, not just the model name.
    key = hashlib.sha256(
        repr(
            (
                st.st_dev,
                st.st_ino,
                st.st_size,
                st.st_mtime_ns,
                st.st_ctime_ns,
                os.uname().release,
                model.cfg.ctx,
                "gfx1151",
                os.environ.get("HIP_VISIBLE_DEVICES"),
            )
        ).encode()
    )
    for path in [
        LIB,
        Path(__file__),
        Path(__file__).with_name("gguf.py"),
        Path("/opt/rocm/lib/libamdhip64.so"),
    ]:
        key.update(path.read_bytes())
    key.update(model.data[: model.start])
    return key.hexdigest()


class Engine:
    def __init__(self, path, context=2048, retune=False, *, shnf_cache=None):
        self.handle = None
        self.ascend = None
        self.mode = os.environ.get("SIN_Q_MODE", os.environ.get("WF_Q_MODE", "fast"))
        require(
            self.mode in ("legacy", "packed", "fast", "graph", "unfused", "serial"),
            "unknown SIN_Q_MODE",
        )
        self.group_min = 0
        self.cached_pairs = shnf_cache is not None
        require(
            not self.cached_pairs or self.mode == "fast",
            "SHNF cache requires fast mode",
        )
        self.path = Path(path).resolve()
        with model_open(self.path) as f:
            model = GGUF(f, context)
            try:
                self.cfg = model.cfg
                self.name = self.path.stem
                self.bpe = BPE(model.meta)
                self.logits = (C.c_float * self.cfg.vocab)()
                ts = model.tensors
                if self.cached_pairs:
                    from .shnf_cache import open_cached

                    self.handle = open_cached(lib, model, ts, Path(shnf_cache))
                else:
                    self.handle = lib.wf_q_open(
                        self.cfg, (Tensor * len(ts))(*ts), len(ts)
                    )
                require(
                    self.handle,
                    "HIP model init failed: invalid shape, incompatible device or insufficient memory",
                )
                self.profile(model, identity(f, model), retune)
            except BaseException:
                self.close()
                raise
            finally:
                model.data.close()

    def profile(self, model, key, retune):
        packed = self.mode != "legacy"
        if packed:
            key += "-packed"
        if self.cached_pairs:
            key += "-shnf"
        root = ROOT / "profiles"
        root.mkdir(exist_ok=True)
        self.profile_path = path = root / (key + ".json")
        choices = {}
        if not retune and path.exists():
            try:
                profile = json.loads(path.read_bytes())
                if profile["key"] == key and isinstance(profile["shapes"], dict):
                    choices = profile["shapes"]
            except (KeyError, TypeError, ValueError):
                pass
        changed = False
        for i, t in enumerate(model.tensors):
            if self.cached_pairs and i >= 3 and (i - 3) % 12 in (8, 9):
                continue
            if not i or t.rows <= 1:
                continue
            widths = (8, 64) if packed and t.type else (128,) if packed else (32, 128)
            name = t.key()
            item = choices.get(name)
            if not isinstance(item, dict) or item.get("width") not in widths:
                changed = True
                x = (C.c_float * t.cols)(
                    *(((j * 37) % 251 - 125) / 128 for j in range(t.cols))
                )
                y = (C.c_float * t.rows)()
                ref = {r: dot(model, t, r, x) for r in [0, t.rows // 2, t.rows - 1]}
                times = {k: [] for k in widths}
                for turn in range(6):
                    for width in widths[::-1] if turn % 2 else widths:
                        us = lib.wf_q_trial(self.handle, i, width, x, y)
                        require(us > 0, f"HIP timing failure {name}")
                        for r, val in ref.items():
                            require(
                                math.isclose(y[r], val, rel_tol=0.0002, abs_tol=0.0005),
                                f"{name} row {r}: got {y[r]}, expected {val}",
                            )
                        times[width].append(us)
                med = {w: median(a) for w, a in times.items()}
                item = choices[name] = {
                    "width": min(med, key=med.get),
                    "median_us": med,
                }
            require(
                lib.wf_q_set(self.handle, i, int(item["width"])) == 0,
                "bad launch geometry",
            )
        if changed:
            with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as tmp:
                json.dump(
                    {"key": key, "model": self.name, "shapes": choices}, tmp, indent=2
                )
            os.replace(tmp.name, path)
        print(
            f"{self.name}: {self.cfg.layers} layers, {self.cfg.experts} experts; profile {'built' if changed else 'reused'} {path.name}",
            file=sys.stderr,
        )

    def online(self, enabled=True):
        require(
            self.mode == "fast" and self.ascend is None,
            "set online attention on fast path before caching",
        )
        require(
            lib.wf_q_rewind(self.handle, 0) == 0
            and lib.wf_q_online(self.handle, int(enabled)) == 0,
            "online attention unavailable",
        )

    def wmma(self, enabled=True):
        require(
            self.mode == "fast" and self.ascend is None,
            "configure WMMA before drafting on fast path",
        )
        require(lib.wf_q_rewind(self.handle, 0) == 0, "failed to reset")
        require(
            lib.wf_q_wmma(self.handle, int(enabled)) == 0,
            "WMMA requires Qwen3 8B Q4_1 projections",
        )

    def grouped(self, minimum=4):
        require(
            self.mode == "fast" and not self.cached_pairs and self.ascend is None,
            "configure grouping before drafting, on split fast weights only",
        )
        require(minimum == 0 or 2 <= minimum <= 32, "minimum must be 0 or 2..32")
        require(lib.wf_q_rewind(self.handle, 0) == 0, "failed to reset")
        count = lib.wf_q_grouped(self.handle, minimum)
        require(
            count > 0 if minimum else count == 0,
            f"grouping requires Coder 128x8 split weights and eligible wave32 profile ({count})",
        )
        self.group_min = minimum
        return count

    def native_pairs(self, enabled=True):
        require(not self.group_min, "disable grouping before SHNF")
        require(
            self.mode == "fast" and self.ascend is None and not self.cached_pairs,
            "configure SHNF before caching or drafting",
        )
        require(lib.wf_q_rewind(self.handle, 0) == 0, "failed to reset")
        rc = lib.wf_q_pairs(self.handle, int(enabled))
        require(
            rc == (self.cfg.layers if enabled else 0),
            f"SHNF needs Coder 128x8 Q4_K with 32-thread packed gate and free memory ({rc})",
        )
        return rc

    def accelerate(
        self,
        cache=False,
        draft=None,
        width=3,
        *,
        adaptive=False,
        sources=(),
        predictive=False,
        branch_mib=0,
    ):
        from .ascend import Ascend

        if self.ascend:
            self.ascend.close()
        self.ascend = None
        if cache or draft or adaptive or sources or predictive or branch_mib:
            self.ascend = Ascend(
                self,
                cache,
                draft,
                width,
                adaptive=adaptive,
                sources=sources,
                predictive=predictive,
                branch_mib=branch_mib,
            )

    def generate(self, ids, count):
        require(
            ids and 0 < count <= self.cfg.ctx - len(ids) + 1,
            "invalid length or context exceeded",
        )
        if self.ascend:
            yield from self.ascend.generate(ids, count)
            return
        start = time.perf_counter()
        legacy = self.mode in ("legacy", "packed")
        chunk = 1 if legacy or self.mode == "serial" else 32

        def step(tokens, pos, head):
            if legacy:
                rc = lib.wf_q_step(
                    self.handle, tokens[0], pos, self.logits if head else None
                )
                require(rc == 0, f"step failed {rc}")
                return lib.wf_q_best(self.handle, self.logits) if head else 0
            flags = (
                int(head)
                | (2 if self.mode == "graph" else 0)
                | (0 if self.mode == "unfused" else 4)
            )
            rc = lib.wf_q_batch(
                self.handle, (I * len(tokens))(*tokens), len(tokens), pos, flags, None
            )
            require(rc >= 0, f"batch failed {rc}")
            return rc

        for pos in range(0, len(ids), chunk):
            t = step(ids[pos : pos + chunk], pos, pos + chunk >= len(ids))
        first = time.perf_counter()
        for index in range(count):
            require(t >= 0, "nonfinite logits")
            yield t
            if t in self.bpe.end or index + 1 == count:
                break
            t = step([t], len(ids) + index, True)
        self.metrics = {
            "prompt": len(ids),
            "generated": index + 1,
            "prefill_ms": (first - start) * 1000,
            "decode_tps": index / (time.perf_counter() - first) if index else 0,
        }

    def close(self):
        if self.ascend:
            self.ascend.close()
            self.ascend = None
        if self.handle:
            lib.wf_q_close(self.handle)
            self.handle = None
