"""Packed SH6 draft-only trial. All targets use the untouched Q8 plan."""

import ctypes as C
import json
import sys
from statistics import median
from time import perf_counter

from forge.bench import PROMPT
from forge.format import inspect
from forge.io import check, model_open
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import BPE, LIB, Pipeline, directory

from .quant import decode_q8, pack


class Draft:
    packed = False

    def forward(self, pos, tokens, bank, predict=False, score=True):
        if not (predict and score and self.packed):
            return super().forward(pos, tokens, bank, predict, score)
        check(self.draft_recall, "SH6 only supports draft recall")
        original = self.plan
        try:
            self.plan = self.proposals
            return super().forward(pos, tokens, bank, predict, score)
        finally:
            self.plan = original

    def encode(self, index):
        self.proposals = type(self.plan).from_buffer_copy(self.plan)
        head = self.proposals[index]
        check(
            (head.cols, head.rows, head.kind, head.stride) == (2048, 248320, 8, 2176),
            "Q8 required",
        )
        fn = self.ops.sh6_encode
        fn.argtypes = [C.c_void_p, C.c_void_p]
        start = perf_counter()
        ptr = self.alloc(248320 * 1664)
        check(
            fn(head.ptr, ptr) == 0 and self.gpu.hipDeviceSynchronize() == 0, "SH6 pack"
        )
        elapsed = perf_counter() - start

        def read(src, size):
            buf = C.create_string_buffer(size)
            check(self.gpu.hipMemcpy(C.addressof(buf), src, size, 2) == 0, "row read")
            return buf.raw

        for r in (0, 1, 128, 4096, 65535, 248319):
            x = decode_q8(read(head.ptr + r * 2176, 2176))
            check(
                pack(x[:1024], 6) + pack(x[1024:], 6) == read(ptr + r * 1664, 1664),
                "codec mismatch",
            )
        head.ptr = ptr
        head.stride = 1664
        head.kind = 106
        return elapsed


class Draft35(Draft, Pipeline):
    binary = "pipeline-6.so"


class Draft4(Draft, Four):
    def __init__(self, *args):
        super().__init__(*args)
        self.binary = "four-6.so"


def run(path):
    info = inspect(path)
    arch = info["architecture"]
    check(
        arch in ("qwen35moe", "qwen4exp") and info["layout"] == "execution-page-v1",
        "expected page image",
    )
    first, second, sidecar = paths(path)
    if second:
        engine = Draft4(first, second, sidecar)
        bpe = engine.bpe
    else:
        with model_open(first) as f:
            bpe = BPE(directory(f, tokenizer=True)[0])
        engine = Draft35(first, LIB)
    with engine as e:
        elapsed = e.encode(-1 if second else 2)
        e.draft_recall = True
        e.draft_vocab = 8192
        e.min_gap = 1
        e.early_text = True
        for case, text in [
            ("code", PROMPT),
            ("prose", "The first light of the morning entered the room through"),
            ("es", "La historia de la ciudad comenzó cuando los primeros"),
        ]:
            ids = bpe.encode(text)
            ref = e.generate(ids, 32, bpe.end, "serial", tile=16)["ids"]
            rows = []
            for turn in range(6):
                pair = {}
                for packed in [0, 1] if turn % 2 == 0 else [1, 0]:
                    e.packed = packed
                    r = e.generate(ids, 32, bpe.end, "mtp", tile=16, width=4)
                    check(r["ids"] == ref, "divergent generation")
                    pair[str(packed)] = [r["wall_ms"], r["hits"], r["trials"]]
                if turn:
                    rows.append(pair)
            print(
                json.dumps(
                    {
                        "architecture": arch,
                        "case": case,
                        "outputs": len(ref),
                        "pack_s": elapsed,
                        "samples": rows,
                        "saving_pct": median(
                            100 * (1 - r["1"][0] / r["0"][0]) for r in rows
                        ),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1])
