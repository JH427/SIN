"""Compare ordinary and early hybrid first-ID and completion times in process.

No model loading, tokenization, HTTP, external prompts or prefix hits in the
measured interval. Both modes use width-three NextN. The final draft moves
across the first-ID boundary, so do not compare decode-only rates here.
"""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median

from hybrid.pipeline import BPE, LIB, Twin27, directory, pipeline_type, require


def measure(e, tokens, stop, count, early):
    e.early_text = early
    r = e.generate(tokens, count, stop, "mtp", width=3, tile=16)
    require(not r["reused"], "unexpected prefix reuse")
    return {"first_ms": r["prefill_ms"], "wall_ms": r["wall_ms"], "ids": r["ids"]}


def candidate(e):
    # Two binaries, one copy of the weights and one resettable workspace.
    # Both must be built from the same checkout. Do not use for prefix hits.
    other = C.CDLL(str(Path(LIB).with_name(Twin27.binary)))
    for name in ("pipeline_model_bytes", "pipeline_bytes", "pipeline_snapshot_bytes"):
        f = getattr(other, name)
        f.restype = C.c_size_t
        require(f() == getattr(e.ops, name)(), "incompatible pipeline layout")
    require(
        other.pipeline_context() == e.context and other.pipeline_prompt_rows() == 16,
        "incompatible pipeline build",
    )
    for name in ("pipeline_reset", "pipeline_run_v2"):
        getattr(other, name).argtypes = getattr(e.ops, name).argtypes
    return other


def run(args):
    with open(args.model, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
    b = BPE(meta)
    dataset = Path(__file__).with_name("heldout") / "code.jsonl"
    cases = [json.loads(line) for line in dataset.read_text().splitlines()]
    require(len(cases) == 30, "expected thirty code prompts")
    if args.smoke:
        cases = cases[:3]
    if args.fixture:
        cases = [
            {
                "id": "recurrent-125",
                "prompt": Path(__file__)
                .with_name("research")
                .joinpath("recurrent.md")
                .read_text(),
            }
        ]
    if args.compare_twin:
        pipeline_type(meta, twin=True)
    gains = {"first_ms": [], "wall_ms": []}
    with pipeline_type(meta, twin=args.twin)(args.model, LIB) as engine:
        require(engine.prompt_rows == 16, "rebuild pipeline with prompt tiles")
        engine.draft_vocab = 65536
        original = engine.ops
        alternate = candidate(engine) if args.compare_twin else original
        for idx, case in enumerate(cases):
            tokens = b.encode(case["prompt"])
            if args.fixture:
                tokens = tokens[:125]
            oracle = None
            pairs = {key: [] for key in gains}
            for turn in range(args.rounds + 1):
                arms = {}
                order = (
                    ("ordinary", "early")
                    if (idx + turn) % 2 == 0
                    else ("early", "ordinary")
                )
                for mode in order:
                    engine.ops = alternate if mode == "early" else original
                    r = measure(engine, tokens, b.end, args.tokens, mode == "early")
                    if oracle is None:
                        oracle = r["ids"]
                    require(r["ids"] == oracle, f"{case['id']} greedy mismatch")
                    arms[mode] = r
                if turn:
                    for metric in gains:
                        pairs[metric].append(
                            100 * (1 - arms["early"][metric] / arms["ordinary"][metric])
                        )
                print(
                    json.dumps(
                        {
                            "case": case["id"],
                            "prompt_tokens": len(tokens),
                            "turn": turn,
                            "order": order,
                            "arms": arms,
                        }
                    ),
                    flush=True,
                )
            for key, values in gains.items():
                values.append(median(pairs[key]))
    print(
        json.dumps(
            {
                "smoke": args.smoke,
                "fixture": args.fixture,
                "compare_twin": args.compare_twin,
                "twin": args.twin,
                "prompts": len(cases),
                "rounds": args.rounds,
                "max_outputs": args.tokens,
                "median_paired_saving_pct": {k: median(v) for k, v in gains.items()},
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    kernels = p.add_mutually_exclusive_group()
    kernels.add_argument(
        "--compare-twin",
        action="store_true",
        help="regular baseline vs twin + early emission; build both 27B libraries from the same checkout",
    )
    kernels.add_argument(
        "--twin", action="store_true", help="use the twin kernels for BOTH arms"
    )
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--rounds", type=int, default=5)
    cohort = p.add_mutually_exclusive_group()
    cohort.add_argument(
        "--fixture", action="store_true", help="single 125-token development case"
    )
    cohort.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.tokens < 2 or args.rounds < 1:
        p.error("need at least two tokens and one timed pair")
    run(args)
