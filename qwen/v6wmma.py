"""Phase VI: real layer-zero Q/K/V inputs and packed vs fused Q4_1 timings."""

import argparse
import ctypes
import json
import math
import random
import struct
import subprocess

from .gguf import BPE, GGUF, require

PROMPT = (
    "Explain how a compiler can optimize a loop that multiplies two matrices. "
    "Consider memory access patterns, register pressure, and the effect of "
    "different tile sizes on cache reuse. Give a short example in C."
)
FIELDS = {
    "attn_q": 4,
    "attn_k": 5,
    "attn_v": 6,
    "attn_output": 9,
    "ffn_gate": 11,
    "ffn_up": 12,
    "ffn_down": 13,
}


def normalized(model, ids):
    """CPU reconstruction of block 0 input, not a bitwise HIP RMSNorm trace."""
    emb, norm = model.tensors[0], model.tensors[3]
    require(emb.key() == f"3:{model.cfg.vocab}x4096x1", "expected Q4_1 embeddings")
    require(norm.key() == "0:1x4096x1", "invalid block 0 norm")
    scales = struct.unpack("<4096f", ctypes.string_at(norm.p, 4096 * 4))
    out = bytearray()
    for token in ids:
        require(0 <= token < emb.rows, "invalid token")
        raw = ctypes.string_at(emb.p + token * 2560, 2560)
        x = []
        for d, bias, q in struct.iter_unpack("<ee16s", raw):
            x.extend(d * (b & 15) + bias for b in q)
            x.extend(d * (b >> 4) + bias for b in q)
        inv = 1 / math.sqrt(sum(a * a for a in x) / len(x) + model.cfg.eps)
        out.extend(struct.pack("<4096f", *(a * inv * s for a, s in zip(x, scales))))
    return out


def best(result, prefix):
    options = (v for v in result["variants"] if v["name"].startswith(prefix))
    return min(options, key=lambda v: v["inclusive_us"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--rows", nargs="+", type=int, choices=(16, 32), default=[32, 16])
    parser.add_argument("--fields", nargs="+", choices=FIELDS, default=list(FIELDS)[:3])
    args = parser.parse_args()
    with open(args.model, "rb") as f:
        model = GGUF(f, 4096)
    require(model.cfg.layers == 36 and not model.cfg.experts, "expected Qwen3-8B")
    ids = BPE(model.meta).encode(PROMPT)[:32]
    require(len(ids) == 32, "short prompt")
    x = normalized(model, ids)
    results = []
    for field in args.fields:
        t = model.tensors[FIELDS[field]]
        require(t.type == 3 and t.experts == 1, "requires dense Q4_1")
        raw = ctypes.string_at(t.p, t.rows * t.cols // 32 * 20)
        if field in ("attn_q", "attn_k", "attn_v"):
            require(t.cols == 4096, "wrong projection width")
            data, source = x, "CPU token embedding + blk.0.attn_norm"
        else:
            rng = random.Random(34)
            count = 32 * t.cols
            data = struct.pack(f"<{count}f", *(rng.uniform(-1, 1) for _ in range(count)))
            source = "synthetic uniform [-1,1], Python Random(34)"
        for m in args.rows:
            cmd = ["build/v6dense/v6wmma", str(m), str(t.rows), str(t.cols)]
            if args.cpu_only:
                cmd.append("--cpu-only")
            payload = raw + data[: 4 * m * t.cols]
            result = json.loads(subprocess.check_output(cmd, input=payload))
            result.update(tensor=f"blk.0.{field}.weight", inputs=source)
            if not args.cpu_only:
                base, candidate = best(result, "packed"), best(result, "fused")
                result.update(
                    control=base["name"],
                    candidate=candidate["name"],
                    inclusive_speedup=base["inclusive_us"] / candidate["inclusive_us"],
                )
            results.append(result)
    print(json.dumps({"prompt": PROMPT, "results": results}, indent=2))


if __name__ == "__main__":
    main()
