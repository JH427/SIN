"""Mixed host/device reference: resident matrix projections and delta states."""

import ctypes as C
import math
from array import array
from contextlib import ExitStack
from pathlib import Path

from .backbone import Backbone
from .delta import Device
from .inspect_model import require

GPU = str(Path(__file__).resolve().parents[1] / "build/hybrid/device.so")
P, I = C.c_void_p, C.c_int


class Resident(Backbone):
    def __enter__(self):
        self.stack = ExitStack()
        try:
            self.stack.callback(self.data.close)
            self.gpu = g = C.CDLL(GPU)
            require(g.hybrid_device() == 1, "requires gfx1151 wave32")
            g.hipMalloc.argtypes = [C.POINTER(P), C.c_size_t]
            g.hipFree.argtypes = [P]
            g.hipMemcpy.argtypes = [P, P, C.c_size_t, I]
            g.hybrid_project.argtypes = [P, I, I, I, I, P, P, P]
            self.work = self.alloc((8192 + 262144) * 4)
            self.weights = self.alloc(len(self.data))
            src = C.addressof(C.c_char.from_buffer(self.data))
            require(
                g.hipMemcpy(self.weights, src, len(self.data), 1) == 0, "upload failed"
            )
            self.deltas = []
            return self
        except BaseException:
            self.stack.close()
            raise

    def alloc(self, n):
        ptr = P()
        require(self.gpu.hipMalloc(C.byref(ptr), n) == 0, "HIP allocation failed")
        self.stack.callback(self.gpu.hipFree, ptr)
        return ptr.value

    def new_delta(self):
        d = Device(GPU)
        self.deltas.append(d)
        return d

    def reset(self):
        for d in self.deltas:
            d.close()
        self.deltas.clear()

    def __exit__(self, *exc):
        try:
            self.reset()
        finally:
            self.stack.close()

    def read(self, name, x=None, index=0):
        t = self.tensors[name]
        if x is None or len(t.shape) < 2 or t.shape[1] % 4:
            return super().read(name, x, index)
        cols, rows, count = (t.shape + (1,))[:3]
        require(
            isinstance(x, array) and x.typecode == "f" and len(x) == cols,
            "invalid activation",
        )
        require(type(index) is int and 0 <= index < count, "invalid expert")
        result = array("f", [0]) * rows
        rc = self.gpu.hybrid_project(
            self.weights + t.offset + index * rows * t.stride,
            t.kind,
            t.stride,
            cols,
            rows,
            x.buffer_info()[0],
            result.buffer_info()[0],
            self.work,
        )
        require(
            rc == 0 and all(map(math.isfinite, result)),
            f"HIP projection: {name} ({rc})",
        )
        return result
