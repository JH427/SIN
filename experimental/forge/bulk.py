"""Paired exact prefill comparison. One set of weights, two independent workspaces."""

import argparse
import ctypes as C
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from forge.bench import _open
from forge.format import inspect
from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import BANKS, require


@contextmanager
def engine(path, info):
    if info["decoder"] == "four":
        with Four(*paths(path), context=16384) as e:
            yield e, e.bpe
    else:
        with _open(path, info, twin=info["architecture"] == "qwen35") as model:
            yield model


def configure(e, other, four):
    old = e.ops
    new = C.CDLL(str(other))
    fn = "four_step" if four else "pipeline_run_v2"
    prefix = "four" if four else "pipeline"
    getattr(new, fn).argtypes = getattr(old, fn).argtypes
    new.pipeline_reset.argtypes = old.pipeline_reset.argtypes
    for g in (old, new):
        g.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
        for key in ("_model_bytes", "_bytes"):
            getattr(g, prefix + key).restype = C.c_size_t
        require(
            getattr(g, prefix + "_model_bytes")() == C.sizeof(e.plan)
            and hasattr(g, "pipeline_tail_bit"),
            "ABI mismatch",
        )
        require(g.pipeline_context() == e.context, "context mismatch")
    require(
        old.pipeline_prompt_rows() == 16 and new.pipeline_prompt_rows() in (128,512),
        "expected reference and wide builds",
    )
    return [(old, e.mem), (new, e.alloc(getattr(new, prefix + "_bytes")()))]


def trace(e, ids, tile):
    require(e.ops.pipeline_reset(e.mem) == 0, "reset")
    bank = 0
    digest = hashlib.sha256()
    for pos in range(0, len(ids), tile):
        block = ids[pos : pos + tile]
        n = len(block)
        e.forward(pos, block, bank)
        buf = C.create_string_buffer(n * 248320 * 4)
        require(e.ops.pipeline_logits(e.mem, n, buf) == 0, "read")
        digest.update(buf)
        bank = (bank + n - 1) % BANKS
    return digest.hexdigest()


def run(path, other, rounds, ledger):
    info = inspect(path)
    arch = info["architecture"]
    four = info["decoder"] == "four"
    require(
        info["decoder"] != "qwen" and info["layout"] == "execution-page-v1",
        "use hybrid page image",
    )
    with engine(path, info) as (e, bpe):
        selected = configure(e, other, four)

        def switch(index):
            e.ops, e.mem = selected[index]
            e.prompt_rows = e.ops.pipeline_prompt_rows()

        seed = bpe.encode(Path("experimental/research/recurrent.md").read_text())
        ids = seed * 4
        e.early_text = True
        e.draft_tail = True
        e.draft_vocab = 8192
        e.min_gap = 1
        digests = []
        for i in (0, 1):
            switch(i)
            digests.append(trace(e, ids[:273], e.prompt_rows))
        require(digests[0] == digests[1], "target logit mismatch")
        print(
            json.dumps(
                {
                    "architecture": arch,
                    "positions": 273,
                    "logits": 273 * 248320,
                    "sha256": digests[0],
                }
            ),
            flush=True,
        )
        e.draft_recall = True
        cases = [("prose", ids[:273], rounds, 12)]
        if ledger:
            cases.append(
                (
                    "ledger",
                    bpe.encode(
                        "Ledger entry: the code for Alder is VIOLET.\n"
                        + "This ledger entry is unrelated to Alder.\n" * 400
                        + "The code for Alder is"
                    ),
                    1,
                    32,
                )
            )
        for label, tokens, pairs, count in cases:
            rows = []
            ref = None
            for turn in range(0 if label == "prose" else 1, pairs + 1):
                row = {}
                for i in [1, 0] if turn % 2 else [0, 1]:
                    switch(i)
                    r = e.generate(
                        tokens, count, bpe.end, "mtp", width=4, tile=e.prompt_rows
                    )
                    key = (r["ids"], r["hits"], r["trials"])
                    ref = ref or key
                    require(ref == key, "output or proposal mismatch")
                    row[str(e.prompt_rows)] = [
                        r["prefill_ms"],
                        r["wall_ms"],
                        r["decode_tps"],
                    ]
                if turn:
                    rows.append(row)
            print(
                json.dumps(
                    {
                        "case": label,
                        "inputs": len(tokens),
                        "outputs": ref[0],
                        "hits": ref[1],
                        "trials": ref[2],
                        "samples": rows,
                        "prefill_saving_pct": median(
                            100 * (1 - r["128"][0] / r["16"][0]) for r in rows
                        ),
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("library")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--ledger", action="store_true")
    a = p.parse_args()
    run(a.image, a.library, a.rounds, a.ledger)
