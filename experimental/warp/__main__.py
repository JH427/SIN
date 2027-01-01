"""Run an experimental raw Qwen4 completion. Not a chat template or server."""

import argparse
import json

from forge.chat import chat_engine
from forge.format import inspect
from hybrid.pipeline import require

from .ignition import ARMS, activate, add_wide, bind


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("prompt")
    p.add_argument(
        "--arm",
        choices=(*ARMS, "wide", "ruler", "structure", "mutation"),
        default="ignition",
    )
    p.add_argument("-n", type=int, default=128)
    p.add_argument(
        "--check",
        action="store_true",
        help="compare to serial greedy before returning output",
    )
    a = p.parse_args()
    info = inspect(a.image)
    require(
        info["architecture"] == "qwen4exp" and info["layout"] == "execution-page-v1",
        "expected standard Qwen4 image",
    )
    require(a.prompt and 1 <= a.n <= 16384, "expected prompt and 1..16384 output IDs")
    with chat_engine(a.image, info, [], 16384, 128, True) as (e, bpe):
        ids = bpe.encode(a.prompt)
        require(
            ids and len(ids) + a.n <= e.context + 1,
            "prompt plus output exceeds context",
        )
        arms = bind(e)
        if a.arm in ("wide", "ruler", "structure", "mutation"):
            add_wide(e, arms)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        if a.check:
            expected = e.generate(ids, a.n, bpe.end, "serial", tile=128)["ids"]
        if a.arm == "mutation":
            from .mutation.__main__ import measure

            activate(e, arms["wide"])
            r, r_used = measure(e, bpe, ids, a.arm, a.n, bpe.end)
            r["mutation_blocks"] = r_used
        elif a.arm in ("ruler", "structure"):
            from .ruler.engine import generate
            from .ruler.pattern import Ruler
            from .structure.policy import Structure

            activate(e, arms["wide"])
            policy = Ruler if a.arm == "ruler" else Structure
            r = generate(e, bpe, ids, a.n, bpe.end, policy=policy)
        else:
            activate(e, arms[a.arm])
            r = e.generate(ids, a.n, bpe.end, "mtp", width=4, tile=128)
        if a.check:
            require(r["ids"] == expected, "serial greedy mismatch")
        text = b"".join(bpe.decode(i) for i in r["ids"] if i not in bpe.end).decode(
            errors="replace"
        )
        print(json.dumps({"arm": a.arm, "checked": a.check, "text": text, **r}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"warp: {error}") from None
