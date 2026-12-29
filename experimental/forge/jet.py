"""Small-batch Qwen4 verification: paired resident Quad and Jet calls."""

import ctypes as C
import hashlib
import json
import sys
from pathlib import Path

from forge.runtime import paths
from hybrid.four import Four
from hybrid.pipeline import require

from .bulk import trace
from .elastic import fixtures


def run(image):
    with Four(*paths(image), context=16384, quad=True) as e:
        old = e.ops
        new = C.CDLL(str(Path("build/hybrid/four-jet.so")))
        new.four_step.argtypes = old.four_step.argtypes
        new.pipeline_reset.argtypes = old.pipeline_reset.argtypes
        for g in (old, new):
            g.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
            g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
            require(
                g.four_bytes() == old.four_bytes()
                and g.four_model_bytes() == C.sizeof(e.plan)
                and g.pipeline_context() == e.context
                and g.pipeline_prompt_rows() == 128,
                "layout mismatch",
            )
        require(
            new.pipeline_jet() == 1 and not hasattr(old, "pipeline_jet"),
            "build mismatch",
        )
        e.early_text = e.draft_tail = True
        ids = e.bpe.encode(fixtures()["orders"])[:67]
        ref = None
        for e.ops in (old, new):
            for n in (1, 2, 3, 4, 5, 6, 7, 16, 64):
                digest = trace(e, ids, n)
                ref = ref or digest
                require(ref == digest, f"logit drift: {n}")
        print(json.dumps({"positions": len(ids), "sha256": ref}), flush=True)
        e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for label, prompt in fixtures().items():
            ids = e.bpe.encode(prompt)[:128]
            e.ops = old
            target = e.generate(ids, 192, set(), "serial", tile=128)["ids"]
            counts = None
            for turn in range(5):
                for jet in (turn % 2, 1 - turn % 2):
                    e.ops = (old, new)[jet]
                    r = e.generate(ids, 192, set(), "mtp", tile=128, width=4)
                    outputs = r.pop("ids")
                    key = r["hits"], r["trials"]
                    counts = counts or key
                    require(outputs == target and counts == key, "generation mismatch")
                    print(
                        json.dumps(
                            {
                                "fixture": label,
                                "input": len(ids),
                                "count": len(outputs),
                                "arm": "jet" if jet else "quad",
                                "turn": turn,
                                "sha256": hashlib.sha256(
                                    json.dumps(outputs).encode()
                                ).hexdigest(),
                                **r,
                            }
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    run(sys.argv[1])
