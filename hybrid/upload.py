"""Bounded double-buffered staging for hybrid resident weights, opt-in."""

import ctypes as C
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from .inspect_model import require

P = C.c_void_p
SIZE = 16 << 20
WORKERS = 8


def upload(gpu, dst, data):
    src = C.addressof(C.c_char.from_buffer(data))
    if os.environ.get("SIN_STAGED_LOAD") != "1" or len(data) < SIZE:
        require(gpu.hipMemcpy(dst, src, len(data), 1) == 0, "upload failed")
        return
    gpu.hipHostMalloc.argtypes = [C.POINTER(P), C.c_size_t, C.c_uint]
    gpu.hipHostFree.argtypes = [P]
    gpu.hipStreamCreateWithFlags.argtypes = [C.POINTER(P), C.c_uint]
    gpu.hipStreamSynchronize.argtypes = [P]
    gpu.hipStreamDestroy.argtypes = [P]
    gpu.hipMemcpyAsync.argtypes = [P, P, C.c_size_t, C.c_int, P]
    with ExitStack() as cleanup:
        slots = []
        for _ in range(2):
            buf, stream = P(), P()
            require(
                gpu.hipHostMalloc(C.byref(buf), SIZE, 0) == 0,
                "pinned allocation failed",
            )
            cleanup.callback(gpu.hipHostFree, buf)
            require(
                gpu.hipStreamCreateWithFlags(C.byref(stream), 1) == 0,
                "upload stream creation failed",
            )
            cleanup.callback(gpu.hipStreamDestroy, stream)
            # On interruption drain the stream before freeing host memory.
            cleanup.callback(gpu.hipStreamSynchronize, stream)
            slots.append((buf.value, stream))
        with ThreadPoolExecutor(WORKERS) as pool:
            for i, offset in enumerate(range(0, len(data), SIZE)):
                buf, stream = slots[i % 2]
                require(gpu.hipStreamSynchronize(stream) == 0, "upload stream failed")
                count = min(SIZE, len(data) - offset)
                step = SIZE // WORKERS
                tasks = [
                    pool.submit(
                        C.memmove, buf + j, src + offset + j, min(step, count - j)
                    )
                    for j in range(0, count, step)
                ]
                for t in tasks:
                    t.result()
                require(
                    gpu.hipMemcpyAsync(dst + offset, buf, count, 1, stream) == 0,
                    "asynchronous upload failed",
                )
        for _, stream in slots:
            require(gpu.hipStreamSynchronize(stream) == 0, "upload failed")
