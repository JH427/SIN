"""Experimental text-only Qwen3.6 35B-A3B serial decoder; no chat template."""

import argparse
import ctypes as C
import json
import math
from array import array
from pathlib import Path

from qwen.gguf import BPE

from .backbone import Backbone, Block, Mixer, rms, sigmoid
from .delta import Reference
from .inspect_model import directory, require
from .resident import Resident

LIB = str(Path(__file__).resolve().parents[1] / "build/hybrid/decoder.so")


class Native(Reference):
    def __init__(self):
        super().__init__()
        self.transition = C.CDLL(LIB).transition
        self.transition.argtypes = [C.c_void_p] * 7
        self.transition.restype = None

    def _step(self, q, k, v, g, beta):
        y = array("f", [0]) * 4096
        self.transition(
            *(a.buffer_info()[0] for a in (self._matrix, q, k, v, g, beta, y))
        )
        return y


def rotate(x, weight, pos, eps):
    # Text-only positions: all multimodal axes have the same position.
    y = rms(x, weight, eps)
    for i in range(32):
        theta = pos * 1e7 ** (-i / 32)
        c, s = math.cos(theta), math.sin(theta)
        a, b = y[i], y[32 + i]
        y[i], y[32 + i] = a * c - b * s, a * s + b * c
    return y


class Attention(Block):
    def __init__(self, model, i):
        super().__init__(model, i)
        self.cache = []

    def step(self, x):
        eps = self.model.eps
        a = rms(x, self.weight("attn_norm"), eps)
        q = self.weight("attn_q", a)
        k = self.weight("attn_k", a)
        v = self.weight("attn_v", a)
        qw = self.weight("attn_q_norm")
        kw = self.weight("attn_k_norm")
        pos = len(self.cache)
        self.cache.append(([rotate(k[j : j + 256], kw, pos, eps) for j in (0, 256)], v))
        out = array("f")
        for h in range(16):
            j = h * 512
            group = h // 8
            query = rotate(q[j : j + 256], qw, pos, eps)
            scores = [
                sum(map(float.__mul__, query, key[group])) / 16 for key, _ in self.cache
            ]
            mx = max(scores)
            weights = [math.exp(s - mx) for s in scores]
            total = sum(weights)
            for t in range(256):
                z = sum(
                    w * val[256 * group + t] for w, (_, val) in zip(weights, self.cache)
                )
                out.append(z / total * sigmoid(q[j + 256 + t]))
        y = self.weight("attn_output", out)
        return self.moe(array("f", map(float.__add__, x, y)))


class Decoder:
    def __init__(self, model, mtp=False):
        self.model = model
        if isinstance(model, Resident):
            model.reset()
        self.layers = []
        for layer in range(40):
            if layer % 4 == 3:
                self.layers.append(Attention(model, layer))
            else:
                m = Mixer(model, layer)
                m.delta = model.new_delta() if isinstance(model, Resident) else Native()
                self.layers.append(m)
        self.position = 0
        require(not mtp or model.info["mtp"] == [40], "no embedded NextN")
        self.predictor = Attention(model, 40) if mtp else None

    def step(self, token):
        require(self.position < 256, "serial reference limit")
        x = self.model.read("token_embd.weight", index=token)
        for layer in self.layers:
            x, _ = layer.step(x)
        self.position += 1
        self.hidden = x
        return self.head(x, self.model.read("output_norm.weight"))

    def head(self, x, norm):
        logits = self.model.read("output.weight", rms(x, norm, self.model.eps))
        return max(range(len(logits)), key=logits.__getitem__)

    def predict(self, successor):
        block = self.predictor
        require(
            block and len(block.cache) + 1 == self.position, "predictor out of sync"
        )
        emb = self.model.read("token_embd.weight", index=successor)
        a = rms(emb, block.weight("nextn.enorm"), self.model.eps)
        b = rms(self.hidden, block.weight("nextn.hnorm"), self.model.eps)
        x, _ = block.step(block.weight("nextn.eh_proj", a + b))
        return self.head(x, block.weight("nextn.shared_head_norm"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt")
    p.add_argument("-n", type=int, default=4)
    p.add_argument(
        "--mtp", action="store_true", help="score NextN proposals in shadow mode only"
    )
    p.add_argument(
        "--hip",
        action="store_true",
        help="resident HIP projections and delta matrices; mixed CPU/GPU",
    )
    args = p.parse_args()
    with open(args.model, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
    require(
        meta.get("qwen35moe.rope.dimension_count") == 64
        and meta.get("qwen35moe.rope.freq_base") == 1e7,
        "unexpected RoPE",
    )
    bpe = BPE(meta)
    ids = bpe.encode(args.prompt)
    require(ids and 1 <= args.n <= 256 - len(ids) + 1, "need 1..256 total input steps")
    with (Resident if args.hip else Backbone)(args.model, LIB) as model:
        d = Decoder(model, args.mtp)
        out = []
        guess = None
        for i in range(len(ids) + args.n - 1):
            token = ids[i] if i < len(ids) else out[-1]
            best = d.step(token)
            successor = ids[i + 1] if i + 1 < len(ids) else best
            record = {"position": i, "input": token, "best": best}
            if guess is not None:
                record["draft_match"] = guess == best
            if i >= len(ids) - 1:
                out.append(best)
            done = out and (best in bpe.end or len(out) == args.n)
            if args.mtp and not done:
                guess = d.predict(successor)
                record["draft"] = guess
            print(json.dumps(record), flush=True)
            if done:
                break
        print(
            json.dumps(
                {
                    "ids": out,
                    "text": b"".join(
                        bpe.decode(t) for t in out if t not in bpe.end
                    ).decode(errors="replace"),
                }
            )
        )


if __name__ == "__main__":
    main()
