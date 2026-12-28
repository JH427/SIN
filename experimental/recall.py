"""Check proposal recall against full logits, or time A/B calls on local fixtures."""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median

from experimental.heldout.report import interval
from hybrid.four import Four
from hybrid.pipeline import BPE, LIB, directory, pipeline_type, require

VOCAB = 248320


def check(e, bpe):
    tokens = bpe.encode(
        "The capital of France is Paris. The capital of Germany is Berlin. The capital of Germany is Berlin."
    )
    require(len(tokens) >= 18, "short input")
    e.ops.pipeline_logits.argtypes = [C.c_void_p, C.c_int, C.c_void_p]

    def logits(n=1):
        data = (C.c_float * (VOCAB * n))()
        require(e.ops.pipeline_logits(e.mem, n, data) == 0, "read failed")
        return data

    def run(use, prefix):
        e.draft_recall = use
        e.draft_vocab = prefix if use else VOCAB
        e.min_gap = 1
        require(e.ops.pipeline_reset(e.mem) == 0, "reset failed")
        bank = 0
        for pos, n in ((0, 1), (1, 16), (17, 1)):
            answers = e.forward(pos, tokens[pos : pos + n], bank)
            target = logits(n)
            bank = (bank + n - 1) % 6
            successors = tokens[pos + 1 : pos + n] + [answers[-1]]
            pred = e.forward(pos, successors, bank, True)[0]
            yield pos, n, target, logits(), pred, e.gap

    full = list(run(False, 0))
    outside = 0
    for prefix in (257, 8192):
        ring = [0] * 4096
        for ref, sparse in zip(full, run(True, prefix), strict=True):
            pos, n, t, proposal, pred, gap = sparse
            require(bytes(t) == bytes(ref[2]), "target changed")
            for b in range(n):
                # select_best uses 256 groups of 256 lanes, with stride
                # 65536. Reconstruct independently, including the last tail.
                values = t[b * VOCAB : (b + 1) * VOCAB]
                for g in range(256):
                    start = g * 256
                    choices = (
                        i
                        for j in range(start, VOCAB, 65536)
                        for i in range(j, min(j + 256, VOCAB))
                    )
                    ring[((pos + b) % 16) * 256 + g] = max(
                        choices, key=values.__getitem__
                    )
            ids = list(range(prefix)) + ring
            require(
                all(proposal[i] == ref[3][v] for i, v in enumerate(ids)),
                "recalled logits differ",
            )
            best = max(range(len(ids)), key=proposal.__getitem__)
            require(pred == ids[best], "incorrect remap")
            other = max(proposal[i] for i, v in enumerate(ids) if v != pred)
            require(
                gap == C.c_float(proposal[best] - other).value, "duplicate id in margin"
            )
            outside += pred >= prefix
    e.draft_recall = False
    e.min_gap = 0
    e.draft_vocab = 65536
    oracle = e.generate(tokens[:9], 16, set(), "serial", tile=1)["ids"]
    e.draft_recall = True
    e.draft_vocab = 8192
    e.early_text = True
    for mode, margin in [("mtp", 0), ("mtp", 1), ("perturb", 0)]:
        e.min_gap = margin
        result = e.generate(tokens[:9], 16, set(), mode, width=4, tile=16)
        require(result["ids"] == oracle, "generation mismatch")
    print(
        json.dumps(
            {
                "exact_target_rows": 36,
                "proposal_checks": 6,
                "outside_prefix": outside,
                "exact_generations": 3,
            }
        )
    )


def race(e, bpe, args):
    cases = (
        Path(__file__)
        .with_name("heldout")
        .joinpath(args.cohort + ".jsonl")
        .read_text()
        .splitlines()
    )
    require(len(cases) == 30, "incomplete cohort")
    e.early_text = True
    gains = []
    for i, line in enumerate(cases):
        case = json.loads(line)
        tokens = bpe.encode(case["prompt"])
        oracle = None
        deltas = []
        for turn in range(args.rounds + 1):
            arms = {}
            for recall in [False, True] if (turn + i) % 2 == 0 else [True, False]:
                e.draft_recall = recall
                e.draft_vocab = args.prefix if recall else 65536
                result = e.generate(
                    tokens, args.tokens, set(), "mtp", width=args.width, tile=16
                )
                if oracle is None:
                    oracle = result["ids"]
                require(
                    result["ids"] == oracle and not result["reused"],
                    "output divergence or reuse",
                )
                arms["recall" if recall else "base"] = result
            print(
                json.dumps(
                    {"case": case["id"], "turn": turn, "input_ids": tokens, **arms}
                ),
                flush=True,
            )
            if turn:
                deltas.append(
                    100 * (1 - arms["recall"]["wall_ms"] / arms["base"]["wall_ms"])
                )
        gains.append(median(deltas))
    print(
        json.dumps(
            {
                "prompts": len(gains),
                "rounds": args.rounds,
                "median_saving_pct": median(gains),
                "bootstrap_95_ci_pct": interval(gains),
            }
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--second")
    p.add_argument("--sidecar")
    p.add_argument("--twin", action="store_true")
    p.add_argument("--cohort", choices=("code", "multilingual"))
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--width", type=int, choices=range(1, 6), default=3)
    p.add_argument("--prefix", type=int, default=8192)
    args = p.parse_args()
    if (
        args.rounds < 1
        or not 2 <= args.tokens <= 1024
        or not 256 <= args.prefix <= 65536
    ):
        p.error("invalid benchmark settings")
    if args.second:
        if args.twin:
            p.error("not a dense model")
        engine = Four(args.model, args.second, args.sidecar)
        bpe = engine.bpe
    else:
        if args.sidecar:
            p.error("sidecar needs --second")
        with open(args.model, "rb") as src:
            meta = directory(src, tokenizer=True)[0]
        bpe = BPE(meta)
        engine = pipeline_type(meta, twin=args.twin)(args.model, LIB)
    with engine as e:
        if args.cohort:
            race(e, bpe, args)
        else:
            check(e, bpe)


if __name__ == "__main__":
    main()
