"""Compare WMMA precision modes to exact wide prefill at shared forced positions."""

import ctypes as C
import json
import sys
from pathlib import Path
from statistics import mean, median

from forge.format import inspect
from hybrid.pipeline import BANKS, require

from .bulk import configure, engine


def run(path):
    info = inspect(path)
    arch = info["architecture"]
    four = info["decoder"] == "four"
    name = {"qwen35moe": "pipeline", "qwen35": "pipeline27", "qwen4exp": "four"}[arch]
    compare = C.CDLL("build/format/distribution.so").compare_rows
    compare.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_void_p]
    with engine(path, info) as (e, bpe):
        variants = ["bulk", "matrix", "correct"]
        arms = [
            configure(e, "build/hybrid/" + name + "-" + v + ".so", four)[1]
            for v in variants
        ]
        source = "\n".join(
            json.loads(line)["prompt"]
            for label in ("multilingual", "code")
            for line in Path(f"experimental/heldout/{label}.jsonl")
            .read_text()
            .splitlines()
        )
        tokens = bpe.encode(source)
        require(len(tokens) >= 1024, "short history")
        # Cross multiple ring wraps; each build maintains its own state.
        buffers = [C.create_string_buffer(128 * 248320 * 4) for _ in arms]
        bank = 0
        e.prompt_rows = 128
        for pos in range(0, 1024, 128):
            for (g, mem), buf in zip(arms, buffers, strict=True):
                e.ops, e.mem = g, mem
                if not pos:
                    require(g.pipeline_reset(mem) == 0, "reset")
                e.forward(pos, tokens[pos : pos + 128], bank)
                require(g.pipeline_logits(mem, 128, buf) == 0, "logits")
            bank = (bank + 127) % BANKS
            for label, other in zip(variants[1:], buffers[1:], strict=True):
                stats = (C.c_double * (4 * 128))()
                require(
                    compare(buffers[0], other, 128, stats) == 0, "nonfinite or empty"
                )
                print(
                    json.dumps(
                        {
                            "arch": arch,
                            "first": pos,
                            "rows": 128,
                            "variant": label,
                            "matches": int(sum(stats[0::4])),
                            "median_relative_l2": median(stats[1::4]),
                            "peak_logit_error": max(stats[2::4]),
                            "mean_kl_nats": mean(stats[3::4]),
                            "max_kl_nats": max(stats[3::4]),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    run(sys.argv[1])
