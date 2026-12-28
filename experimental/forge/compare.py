"""Byte-compare full target logits for 32 forced text positions on two model images."""

import argparse
import ctypes as C
import json
from pathlib import Path

from forge.bench import _open
from forge.format import inspect
from forge.io import check


def capture(path, second=None, sidecar=None):
    info = inspect(path, second, sidecar)
    text = Path("experimental/research/recurrent.md").read_text()
    with _open(path, info, second, sidecar) as (engine, bpe):
        tokens = bpe.encode(text)[:32]
        check(len(tokens) == 32, "short input")
        rows = []
        if info["decoder"] == "qwen":
            from qwen.engine import lib

            for pos, token in enumerate(tokens):
                check(
                    lib.wf_q_step(engine.handle, token, pos, engine.logits) == 0,
                    "step failed",
                )
                rows.append(bytes(engine.logits))
        else:
            engine.ops.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
            check(engine.ops.pipeline_reset(engine.mem) == 0, "reset failed")
            buffer = C.create_string_buffer(248320 * 4)
            for pos, token in enumerate(tokens):
                engine.forward(pos, [token], 0)
                check(
                    engine.ops.pipeline_logits(engine.mem, 1, buffer) == 0,
                    "read failed",
                )
                rows.append(buffer.raw)
    return info["architecture"], tokens, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf")
    p.add_argument("shnf")
    p.add_argument("--second")
    p.add_argument("--sidecar")
    args = p.parse_args()
    ref = capture(args.gguf, args.second, args.sidecar)
    out = capture(args.shnf)
    check(ref == out, "model, input tokens or logits differ")
    print(
        json.dumps(
            {
                "architecture": ref[0],
                "positions": len(ref[1]),
                "exact_logits": sum(map(len, ref[2])) // 4,
            }
        )
    )


if __name__ == "__main__":
    main()
