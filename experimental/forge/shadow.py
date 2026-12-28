"""Head-only perturbations on real prompt activations, never used for generation."""

import ctypes as C
import json
import sys
from array import array
from pathlib import Path

from experimental.forge.quant import decode_q8, pack, unpack
from forge.bench import _open
from forge.format import inspect
from forge.io import check
from hybrid.pipeline import LAST_PROMPT_WINNER


def run(path):
    info = inspect(path)
    check(
        info["architecture"] == "qwen35moe" and info["layout"] == "execution-page-v1",
        "use original Qwen3.6 XL",
    )
    with _open(path, info) as (e, bpe):
        g = C.CDLL("build/hybrid/shadow.so")
        p = C.c_void_p
        i = C.c_int
        g.shadow_init.argtypes = [p, p, i]
        g.shadow_eval.argtypes = [p, p, i, p]
        e.ops.pipeline_logits.argtypes = [p, i, p]
        src = e.plan[2].ptr
        check(e.plan[2].kind == 8 and e.plan[2].stride == 2176, "expected Q8 head")

        def row(ptr, r):
            buf = C.create_string_buffer(2176)
            check(
                e.gpu.hipMemcpy(C.addressof(buf), ptr + 2176 * r, 2176, 2) == 0,
                "read row",
            )
            return decode_q8(buf.raw)

        heads = {8: src}
        for bits in (4, 6):
            dst = heads[bits] = e.alloc(248320 * 2176)
            check(g.shadow_init(src, dst, bits) == 0, "shadow init")
            for r in (0, 1, 128, 4096, 65535, 248319):
                x = row(src, r)
                expected = unpack(pack(x[:1024], bits), bits) + unpack(
                    pack(x[1024:], bits), bits
                )
                check(row(dst, r) == expected, "candidate differs from CPU codec")
        for cohort in ("code", "multilingual"):
            for line in (
                Path(f"experimental/heldout/{cohort}.jsonl").read_text().splitlines()
            ):
                case = json.loads(line)
                ids = bpe.encode(case["prompt"])
                bank = 0
                check(e.ops.pipeline_reset(e.mem) == 0, "reset")
                for pos in range(0, len(ids), 16):
                    block = ids[pos : pos + 16]
                    result = e.forward(
                        pos,
                        block,
                        bank,
                        score=LAST_PROMPT_WINNER if pos + 16 >= len(ids) else False,
                    )
                    bank = (bank + len(block) - 1) % 6
                buf = C.create_string_buffer(248320 * 4)
                check(e.ops.pipeline_logits(e.mem, 1, buf) == 0, "read")
                ref = buf.raw
                winners = {}
                for bits, ptr in heads.items():
                    check(g.shadow_eval(e.mem, ptr, 1, buf) == 0, "eval")
                    if bits == 8:
                        check(buf.raw == ref, "stock recomputation mismatch")
                    values = array("f", buf.raw)
                    winners[bits] = values.index(max(values))
                check(winners[8] == result[0], "wrong row")
                print(json.dumps({"id": case["id"], "winners": winners}), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
