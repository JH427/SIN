"""Emit one Pipeline call per JSONL line. Run as python -m experimental.heldout.run MODEL."""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOCAB = 248320
CAPS = {"code": 65536, "multilingual": VOCAB}
ARMS = ("serial", "mtp")


def protocol_args(parser):
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=5, help="timed pairs per prompt")
    parser.add_argument("--cohort", choices=CAPS, help="default: both")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="first prompt per cohort only; not evidence",
    )


def cases(args):
    for cohort in CAPS:
        if args.cohort and cohort != args.cohort:
            continue
        lines = (HERE / f"{cohort}.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines) != 30:
            raise ValueError(f"incomplete fixture: {cohort}")
        for index, line in enumerate(lines):
            case = json.loads(line)
            if case["id"] != f"{cohort}-{index + 1:02d}":
                raise ValueError(f"unexpected fixture order: {cohort}")
            yield cohort, index, case
            if args.smoke:
                break


def schedule(cohort, index, case, smoke, tokens, rounds):
    for turn in range(rounds + 1):
        order = ARMS[::-1] if (index + turn) % 2 else ARMS
        for position, mode in enumerate(order):
            yield {
                "cohort": cohort,
                "id": case["id"],
                "smoke": smoke,
                "tokens": tokens,
                "rounds": rounds,
                "stop": [],
                "turn": turn,
                "warmup": turn == 0,
                "position": position,
                "mode": mode,
                "tile": 16,
                "min_gap": 0.0,
                "width": 3 if mode == "mtp" else 0,
                "reused": 0,
                "draft_vocab": CAPS[cohort] if mode == "mtp" else None,
            }


def run(args, engine, bpe):
    engine.min_gap = 0.0
    for cohort, index, case in cases(args):
        ids = bpe.encode(case["prompt"])
        engine.draft_vocab = CAPS[cohort]
        reference = None
        for spec in schedule(cohort, index, case, args.smoke, args.tokens, args.rounds):
            result = engine.generate(
                ids,
                args.tokens,
                set(),
                spec["mode"],
                width=spec["width"] or 1,
                tile=spec["tile"],
            )
            # The first warmup may be MTP. Require equality across *all* calls.
            if reference is None:
                reference = result["ids"][:]
            match = result["ids"] == reference and len(reference) == args.tokens
            row = dict(
                spec, **result, model=Path(args.model).name, input_ids=ids, match=match
            )
            print(json.dumps(row, allow_nan=False), flush=True)
            if not match or any(row[k] != v for k, v in spec.items()):
                raise ValueError(
                    f"output or settings diverged: {case['id']} turn {spec['turn']}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    protocol_args(parser)
    args = parser.parse_args()
    if args.tokens < 2 or args.rounds < 1:
        parser.error("need at least two tokens and one timed pair")

    from hybrid.pipeline import BPE, LIB, directory, pipeline_type

    with open(args.model, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
    if meta.get("general.architecture") != "qwen35moe":
        parser.error("expected the 35B MoE model")
    bpe = BPE(meta)
    with pipeline_type(meta)(args.model, LIB) as engine:
        run(args, engine, bpe)


if __name__ == "__main__":
    main()
