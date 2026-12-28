"""Exact projection grid comparison with one weight set and two workspaces."""

import argparse
import json

from forge.format import inspect
from hybrid.pipeline import require

from .bulk import configure, engine, trace
from .span_race import prompts


def run(path, rounds, long):
    info = inspect(path)
    four = info["decoder"] == "four"
    arch = info["architecture"]
    require(
        info["decoder"] != "qwen" and info["layout"] == "execution-page-v1",
        "expected hybrid page image",
    )
    name = {"qwen35moe": "pipeline", "qwen35": "pipeline27", "qwen4exp": "four"}[arch]
    with engine(path, info) as (e, bpe):
        arms = {
            v: configure(e, f"build/hybrid/{name}-{v}.so", four)[1]
            for v in ("bulk", "quad")
        }
        require(arms["quad"][0].pipeline_quad() == 1, "quad build required")
        e.early_text = e.draft_tail = True
        e.prompt_rows = 128
        seed = bpe.encode(prompts()["orders"])
        digest = None
        for ops, mem in arms.values():
            e.ops, e.mem = ops, mem
            current = trace(e, seed[:223], 128)
            digest = digest or current
            require(current == digest, "forced logit mismatch")
        print(
            json.dumps({"arch": arch, "positions": 223, "sha256": digest}), flush=True
        )
        e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for count in [4096] if long else [223]:
            require(count + 16 <= e.context, "use Qwen4 for long screen")
            for turn in range(rounds + 1):
                pair = {}
                for v in arms if turn % 2 == 0 else reversed(arms):
                    e.ops, e.mem = arms[v]
                    r = e.generate(seed[:count], 16, bpe.end, "mtp", tile=128, width=4)
                    pair[v] = {
                        k: r[k]
                        for k in (
                            "prefill_ms",
                            "decode_tps",
                            "wall_ms",
                            "ids",
                            "hits",
                            "trials",
                        )
                    }
                require(
                    all(
                        pair["bulk"][k] == pair["quad"][k]
                        for k in ("ids", "hits", "trials")
                    ),
                    "generation mismatch",
                )
                print(json.dumps({"turn": turn, "input": count, **pair}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--long", action="store_true")
    a = p.parse_args()
    run(a.image, a.rounds, a.long)
