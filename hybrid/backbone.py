"""CPU reference for one recurrent Qwen3.6-35B block, not a decoder."""

import argparse
import ctypes as C
import json
import math
from array import array
from dataclasses import dataclass

from forge.io import mapping, model_open

from .delta import Reference
from .inspect_model import TYPES, directory, plan, require

LIBRARY = "build/v6hybrid/backbone.so"
SUPPORTED = {0, 8, 12, 13, 14, 30}


def native(path=LIBRARY):
    proj = C.CDLL(str(path)).sin_project
    proj.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
    proj.restype = C.c_int
    return proj


@dataclass(frozen=True)
class Binding:
    shape: tuple
    kind: int
    offset: int

    @property
    def stride(self):
        _, block, size = TYPES[self.kind]
        return self.shape[0] // block * size


class Backbone:
    """Single-owner private mapping. Use only trusted immutable local files."""

    def __init__(self, path, library=LIBRARY):
        raw = {}
        with model_open(path) as f:
            self.wave32 = getattr(f, "wave32", None)
            require(
                not self.wave32 or hasattr(self, "binary"),
                "native layout requires a GPU pipeline",
            )
            meta, shapes, types = directory(f, raw)
            self.info = p = plan(meta, shapes, types)
            a = meta.get("general.alignment", 32)
            start = (f.tell() + a - 1) // a * a
            require(
                p["architecture"] == "qwen35moe"
                and p["embedding"] == 2048
                and p["experts"] == 256
                and p["experts_used"] == 8
                and p["interval_matches"]
                and p["attention"] == list(range(3, 40, 4))
                and len(p["recurrent"]) == 30
                and p["mtp"] in ([], [40]),
                "expected Qwen3.6 35B MoE schedule",
            )
            for key, value in {
                "rope.dimension_count": 64,
                "rope.freq_base": 10000000,
                "ssm.state_size": 128,
                "ssm.conv_kernel": 4,
                "ssm.group_count": 16,
                "ssm.time_step_rank": 32,
                "expert_feed_forward_length": 512,
                "expert_shared_feed_forward_length": 512,
                "attention.head_count": 16,
                "attention.head_count_kv": 2,
                "attention.key_length": 256,
            }.items():
                require(meta.get("qwen35moe." + key) == value, "unsupported " + key)
            self.eps = meta.get("qwen35moe.attention.layer_norm_rms_epsilon")
            require(
                isinstance(self.eps, float)
                and math.isclose(self.eps, 1e-6, rel_tol=1e-6),
                "RMS epsilon",
            )
            self.tensors = {}
            for name, (kind, offset) in raw.items():
                require(kind in SUPPORTED, f"unsupported {TYPES[kind][0]}: {name}")
                self.tensors[name] = Binding(shapes[name], kind, start + offset)
            require(len(raw) == 733 + 20 * len(p["mtp"]), "unexpected tensor set")
            self.project = native(library)
            self.data = mapping(f)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.data.close()

    def read(self, name, x=None, index=0):
        """Decode one row, or multiply by one matrix (index selects expert)."""
        t = self.tensors[name]
        cols, rows, count = (t.shape + (1, 1))[:3]
        if x is None:
            count, rows = rows * count, 1
        else:
            require(
                isinstance(x, array) and x.typecode == "f" and len(x) == cols,
                "projection input",
            )
        require(type(index) is int and 0 <= index < count, "row/expert index")
        out = array("f", [0]) * (rows if x is not None else cols)
        ptr = C.c_char.from_buffer(self.data, t.offset + index * rows * t.stride)
        status = self.project(
            C.byref(ptr),
            t.kind,
            cols,
            rows,
            None if x is None else x.buffer_info()[0],
            out.buffer_info()[0],
        )
        require(
            status == 0 and all(map(math.isfinite, out)), f"projection failed: {name}"
        )
        return out


def rms(x, w, eps):
    scale = 1 / math.sqrt(math.fsum(t * t for t in x) / len(x) + eps)
    return array("f", (a * b * scale for a, b in zip(x, w, strict=True)))


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def silu(x):
    return x * sigmoid(x)


def convolve(columns, taps):
    require(len(columns) == 4 and len(taps) == 4 * len(columns[0]), "convolution shape")
    return array(
        "f",
        (
            silu(sum(a * taps[4 * i + j] for j, a in enumerate(values)))
            for i, values in enumerate(zip(*columns, strict=True))
        ),
    )


# GGUF uses key h%16. delta.Reference uses h//2. This transposition
# converts GGUF value-head order to contiguous pairs, and back at output.
ORDER = tuple(h for g in range(16) for h in (g, g + 16))


def grouped(x):
    n = len(x) // 32
    return array("f", (a for h in ORDER for a in x[h * n : (h + 1) * n]))


class Block:
    def __init__(self, model, layer):
        self.model = model
        self.prefix = f"blk.{layer}."

    def weight(self, name, x=None, index=0):
        return self.model.read(self.prefix + name + ".weight", x, index)

    def moe(self, residual):
        x = rms(residual, self.weight("post_attention_norm"), self.model.eps)
        logits = self.weight("ffn_gate_inp", x)
        ids = sorted(range(256), key=logits.__getitem__, reverse=True)[:8]
        weights = [math.exp(logits[i] - logits[ids[0]]) for i in ids]
        total = sum(weights)

        def expert(suffix, i):
            gate = self.weight("ffn_gate_" + suffix, x, i)
            up = self.weight("ffn_up_" + suffix, x, i)
            hidden = array("f", (silu(g) * u for g, u in zip(gate, up)))
            return self.weight("ffn_down_" + suffix, hidden, i)

        shared = expert("shexp", 0)
        sg = sigmoid(self.weight("ffn_gate_inp_shexp", x)[0])
        y = [r + sg * s for r, s in zip(residual, shared)]
        for i, w in zip(ids, weights):
            for j, a in enumerate(expert("exps", i)):
                y[j] += w / total * a
        output = array("f", y)
        require(all(map(math.isfinite, output)), "nonfinite block output")
        return output, ids


class Mixer(Block):
    def __init__(self, model, layer=0):
        require(layer in model.info["recurrent"], "not recurrent")
        super().__init__(model, layer)
        self.history = [array("f", [0]) * 8192 for _ in range(3)]
        self.delta = Reference()
        self.capture = False
        self.pending = None
        t = model.tensors[self.prefix + "ssm_conv1d.weight"]
        require(t.kind == 0, "expected F32 convolution")
        self.taps = array("f", model.data[t.offset : t.offset + 8192 * 4 * 4])
        self.dt = model.read(self.prefix + "ssm_dt.bias")
        self.a = model.read(self.prefix + "ssm_a")

    def inputs(self, x):
        norm = rms(x, self.weight("attn_norm"), self.model.eps)
        column = self.weight("attn_qkv", norm)
        qkv = convolve(self.history + [column], self.taps)
        alpha = self.weight("ssm_alpha", norm)
        beta = array("f", map(sigmoid, self.weight("ssm_beta", norm)))
        bias = (a + b for a, b in zip(alpha, self.dt))
        g = array(
            "f",
            (
                a * (max(z, 0) + math.log1p(math.exp(-abs(z))))
                for a, z in zip(self.a, bias)
            ),
        )
        args = (
            qkv[:2048],
            qkv[2048:4096],
            grouped(qkv[4096:]),
            grouped(g),
            grouped(beta),
        )
        return column, args, self.weight("attn_gate", norm)

    def step(self, x):
        column, args, z = self.inputs(x)
        if self.capture:
            self.pending = (column, *args[1:])
            self.capture = False
        out = self.delta.step(*args)
        self.history = self.history[1:] + [column]
        w = self.weight("ssm_norm")
        gated = array("f", [0]) * 4096
        for i, h in enumerate(ORDER):
            y = rms(out[i * 128 : (i + 1) * 128], w, self.model.eps)
            for j, a in enumerate(y):
                gated[h * 128 + j] = a * silu(z[h * 128 + j])
        residual = array("f", map(float.__add__, x, self.weight("ssm_out", gated)))
        return self.moe(residual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("tokens", nargs="*", type=int, default=[1, 2, 3, 4])
    args = parser.parse_args()
    with Backbone(args.model) as model:
        print(
            json.dumps(
                {
                    "types": model.info["tensors_by_type"],
                    "mtp": model.info["mtp"],
                    "layer": 0,
                }
            )
        )
        layer = Mixer(model)
        for t in args.tokens:
            y, ids = layer.step(model.read("token_embd.weight", index=t))
            print(
                json.dumps(
                    {
                        "position": layer.delta.position,
                        "experts": ids,
                        "block_l2": math.hypot(*y),
                    }
                )
            )
