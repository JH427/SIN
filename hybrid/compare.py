"""Compare serial SIN with pinned llama-server prompts. Report all divergences."""

import argparse
import json
from pathlib import Path

from qwen.gguf import BPE

from .backbone import Backbone
from .decode import LIB, Decoder
from .inspect_model import directory, require
from .resident import Resident


def compare(path, mtp, hip):
    with open(path, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    matches = hits = attempts = 0
    fixtures = Path(__file__).with_name("greedy.jsonl").read_text().splitlines()
    with (Resident if hip else Backbone)(path, LIB) as model:
        for line in fixtures:
            text, ids, expected, _ = json.loads(line)
            require(bpe.encode(text) == ids, "tokenizer mismatch")
            decoder = Decoder(model, mtp)
            actual = []
            draft = None
            for i in range(len(ids) + len(expected) - 1):
                token = ids[i] if i < len(ids) else actual[-1]
                best = decoder.step(token)
                if i >= len(ids) - 1:
                    actual.append(best)
                    if draft is not None:
                        hits += draft == best
                        attempts += 1
                    if best in bpe.end:
                        break
                if mtp and len(actual) < len(expected):
                    guess = decoder.predict(ids[i + 1] if i + 1 < len(ids) else best)
                    if actual:
                        draft = guess
            matches += expected == actual
            print(
                json.dumps(
                    {"prompt": text, "same": expected == actual, "actual": actual}
                ),
                flush=True,
            )
    print(
        json.dumps(
            {
                "same": matches,
                "cases": len(fixtures),
                "shadow_hits": hits,
                "shadow_attempts": attempts,
            }
        )
    )
    return matches == len(fixtures)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--mtp", action="store_true")
    p.add_argument(
        "--hip",
        action="store_true",
        help="resident HIP projections and delta matrices; mixed CPU/GPU",
    )
    args = p.parse_args()
    if not compare(args.model, args.mtp, args.hip):
        raise SystemExit(1)
