"""Opt-in SHNF v1 gate/up cache. No HIP dependency until open_cached."""

import ctypes as C
import hashlib
import mmap
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

from .gguf import Config, Tensor, require
from .shnf import HEADER, ROW, SIZE, D, E, K, R, layer_header, write_layer

ReadPair = C.CFUNCTYPE(C.c_void_p, C.c_int)


def _checked(file, header, pair):
    require(os.fstat(file.fileno()).st_size == HEADER + 2 * SIZE, "SHNF length")
    data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
    try:
        # The canonical header includes both live GGUF hashes and the plan.
        # Compare the payload too: a matching header alone proves nothing.
        require(data[:HEADER] == header, "SHNF header mismatch")
        gate, up = pair
        for i in range(0, SIZE, ROW):
            j = HEADER + 2 * i
            if (
                data[j : j + ROW] != gate[i : i + ROW].tobytes()
                or data[j + ROW : j + 2 * ROW] != up[i : i + ROW].tobytes()
            ):
                raise ValueError(f"SHNF payload mismatch at row {i // ROW}")
        return data
    except BaseException:
        data.close()
        raise


def cached_layer(root, pair, layer):
    header = layer_header(pair, layer)
    path = root / (hashlib.sha256(header).hexdigest() + ".shnf")
    try:
        file = path.open("rb")
    except FileNotFoundError:
        # Keep the checked inode mapped even if another builder wins the race.
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                write_layer(tmp, header, pair)
                tmp.flush()
                data = _checked(tmp, header, pair)
                try:
                    name.replace(path)
                except BaseException:
                    data.close()
                    raise
                return data, False
            finally:
                name.unlink(missing_ok=True)
    with file:
        try:
            return _checked(file, header, pair), True
        except ValueError as exc:
            raise ValueError(f"{exc}; remove invalid SHNF cache entry {path}") from exc


def open_cached(lib, model, ts, directory):
    cfg = model.cfg
    require(
        (cfg.d, cfg.f, cfg.experts, cfg.used) == (D, R, E, K)
        and 1 <= cfg.layers <= 80
        and len(ts) == 3 + 12 * cfg.layers,
        "SHNF cache requires compatible Qwen3 Coder dimensions",
    )
    offsets = []
    for layer in range(cfg.layers):
        i = 11 + 12 * layer
        pair = ts[i : i + 2]
        require(
            all(t.key() == f"12:{R}x{D}x{E}" for t in pair),
            f"SHNF needs Q4_K gate/up at layer {layer}",
        )
        starts = [t.p - model.address for t in pair]
        require(
            all(model.start <= j <= len(model.data) - SIZE for j in starts),
            "SHNF tensor outside GGUF",
        )
        offsets.append(starts)

    launch = lib.wf_q_open_shnf
    launch.restype = C.c_void_p
    launch.argtypes = [C.POINTER(Config), C.POINTER(Tensor), C.c_int, ReadPair]
    root = Path(directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    hits = 0
    error = None
    with ExitStack() as active:

        @ReadPair
        def read(layer):
            nonlocal hits, error
            try:
                active.close()  # Previous blocking H2D copy has finished.
                with ExitStack() as views:
                    pair = [
                        views.enter_context(memoryview(model.data)[i : i + SIZE])
                        for i in offsets[layer]
                    ]
                    data, hit = cached_layer(root, pair, layer)
                active.enter_context(data)
                hits += hit
                return C.addressof(C.c_char.from_buffer(data, HEADER))
            except BaseException as exc:  # noqa: BLE001 - rethrow after native callback
                # Never unwind through ctypes or let it return an undefined pointer.
                error = exc
                return None

        handle = launch(cfg, (Tensor * len(ts))(*ts), len(ts), read)
    if error is not None:
        raise error
    if handle:
        print(
            f"SHNF: {hits} reused, {cfg.layers - hits} built; "
            f"{2 * SIZE * cfg.layers} paired bytes replace split weights",
            file=sys.stderr,
        )
    return handle
