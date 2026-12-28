"""Large-tile and routed WMMA isolation, one resident weight set."""

import json
import sys
from pathlib import Path

from forge.format import inspect
from hybrid.pipeline import require

from .bulk import configure, engine, trace


def run(path, folder):
    info = inspect(path)
    four = info["decoder"] == "four"
    name = "four" if four else "pipeline"
    require(
        info["architecture"] in ("qwen35moe", "qwen4exp")
        and info["layout"] == "execution-page-v1",
        "expected MoE page image",
    )
    with engine(path, info) as (e, bpe):
        arms = {
            v: configure(e, str(Path(folder) / f"{name}-{v}.so"), four)[1]
            for v in ["bulk", "span", "expert"]
        }

        def use(v):
            e.ops, e.mem = arms[v]
            e.prompt_rows = e.ops.pipeline_prompt_rows()

        ids = bpe.encode(Path("experimental/research/recurrent.md").read_text())[:512]
        require(len(ids) == 512, "short fixture")
        e.early_text = e.draft_tail = True
        ref = None
        for tile in [128, 256, 512]:
            use("bulk" if tile == 128 else "span")
            digest = trace(e, ids, tile)
            ref = ref or digest
            print(json.dumps({"tile": tile, "digest": digest}), flush=True)
            require(digest == ref, "logit divergence")
        opts = [("bulk", 128), ("span", 256), ("span", 512), ("expert", 512)]
        reference = None
        for i in range(4):
            for v, tile in opts[i:] + opts[:i]:
                use(v)
                r = e.generate(ids, 8, bpe.end, "mtp", tile=tile, width=4)
                key = (r["ids"], r["hits"], r["trials"])
                reference = reference or key
                print(json.dumps(dict(turn=i, variant=v, **r)), flush=True)
                require(v == "expert" or key == reference, "exact mismatch")


if __name__ == "__main__":
    run(*sys.argv[1:])
