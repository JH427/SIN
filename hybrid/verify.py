"""One real NextN proposal, two serial target rows. Correctness experiment only."""

import argparse
import json
from array import array
from pathlib import Path

from qwen.gguf import BPE

from .backbone import Backbone, Mixer
from .decode import LIB, Decoder
from .inspect_model import directory, require
from .resident import Resident


class Window:
    """Roll two scored inputs back to one via replay; never invert a recurrence."""

    def __init__(self, d):
        self.d = d
        self.pos = d.position
        self.hidden = d.hidden
        require(len(d.predictor.cache) == self.pos, "predictor is behind target")
        self.state = []
        for layer in d.layers:
            if isinstance(layer, Mixer):
                self.state.append((layer, layer.delta.checkpoint(), layer.history))
                layer.capture = True

    def restore(self, keep):
        d = self.d
        require(
            keep in (0, 1) and self.pos + keep <= d.position, "invalid commit depth"
        )
        for layer, snap, history in self.state:
            layer.capture = False
            layer.delta.restore(snap)
            layer.history = history
            if keep:
                column, k, v, g, beta = layer.pending
                # Q affects only the discarded readout, not the state update.
                layer.delta.step(array("f", [0]) * 2048, k, v, g, beta)
                layer.history = history[1:] + [column]
        for layer in [*d.layers, d.predictor]:
            if hasattr(layer, "cache"):
                del layer.cache[self.pos + keep :]
        d.position = self.pos + keep
        d.hidden = self.first if keep else self.hidden

    def score(self, last, draft, stop):
        d = self.d
        try:
            correct = d.step(last)
            self.first = d.hidden
            # The predictor consumes the actual successor, never the rejected guess.
            next_guess = d.predict(correct)
            bonus = d.step(draft)
            if draft != correct or correct in stop:
                self.restore(1)
                return [correct], next_guess
            return [draft, bonus], d.predict(bonus)
        except BaseException:
            self.restore(0)
            raise
        finally:
            for layer, _, _ in self.state:
                layer.capture = False
                layer.pending = None


def generate(d, ids, count, stop, force=False):
    require(ids and count >= 1 and len(ids) + count <= 257, "context limit")
    for i, t in enumerate(ids):
        best = d.step(t)
        draft = d.predict(ids[i + 1] if i + 1 < len(ids) else best)
    out = [best]
    hits = trials = 0
    while out[-1] not in stop and len(out) < count:
        if count - len(out) == 1:
            out.append(d.step(out[-1]))
            break
        if force:
            draft = (draft + 1) % 2048
        block, draft = Window(d).score(out[-1], draft, stop)
        out.extend(block)
        hits += len(block) - 1
        trials += 1
    require(d.position == len(ids) + len(out) - 1, "input cursor mismatch")
    return out, hits, trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt", nargs="?")
    p.add_argument("-n", type=int, default=7)
    p.add_argument("--hip", action="store_true")
    p.add_argument(
        "--perturb", action="store_true", help="replace drafts to exercise rejection"
    )
    args = p.parse_args()
    with open(args.model, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    cases = (
        [(args.prompt, bpe.encode(args.prompt), None, None)]
        if args.prompt
        else [
            json.loads(line)
            for line in Path(__file__)
            .with_name("greedy.jsonl")
            .read_text()
            .splitlines()
        ]
    )
    failed = False
    with (Resident if args.hip else Backbone)(args.model, LIB) as model:
        for prompt, ids, expected, _ in cases:
            require(ids == bpe.encode(prompt), "input mismatch")
            out, hits, trials = generate(
                Decoder(model, True),
                ids,
                len(expected) if expected else args.n,
                bpe.end,
                args.perturb,
            )
            failed |= expected is not None and expected != out
            print(
                json.dumps(
                    {
                        "ids": out,
                        "text": b"".join(
                            bpe.decode(t) for t in out if t not in bpe.end
                        ).decode(errors="replace"),
                        "hits": hits,
                        "trials": trials,
                        "match": expected == out if expected else None,
                    }
                ),
                flush=True,
            )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
