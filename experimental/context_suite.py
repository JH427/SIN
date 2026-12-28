"""Synthetic long-context greedy comparisons for hybrid.pipeline; JSONL on stdout."""

import argparse
import json

CASES = {
    257: (
        "inventory",
        "Shelf {i}: {n} blue cups and two red bowls.\n",
        "Shelf 0: nine green plates.\nWhat is on shelf 0?\nAnswer:",
    ),
    512: (
        "python",
        "def scale_{i}(x):\n    return x * {n}\n\n",
        "def square(x):\n    # Return x multiplied by itself.\n    return",
    ),
    1024: (
        "table",
        "{i},west,{n},open\n",
        (
            "0,east,42,closed\nConvert the final CSV row to JSON using keys "
            'id, zone, load, status.\n{"id":'
        ),
    ),
    2048: (
        "story",
        "On day {i} the lighthouse flashed {n} times over the calm sea.\n",
        "At dawn the lamp went dark. The keeper climbed the stairs and found",
    ),
}


def decode(bpe, ids):
    return b"".join(bpe.decode(t) for t in ids).decode(errors="replace")


def prompt(bpe, depth):
    name, row, tail = CASES[depth]
    body = "".join(row.format(i=i, n=1 + i * 17 % 97) for i in range(1, 401))
    ids = bpe.encode(body + tail)[-depth:]
    text = decode(bpe, ids)
    if len(ids) != depth or not text.endswith(tail):
        raise ValueError("short prompt or truncated task")
    return {
        "case": name,
        "depth": depth,
        "prompt": text,
        "tail": tail,
        "prompt_ids": ids,
    }


def emit(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def check(engine, bpe, case, count, tile, boundaries, repeat, report=emit):
    ids = case["prompt_ids"]
    depth = len(ids)
    context = getattr(engine, "context", 256)
    if depth + count - 1 > context:
        raise ValueError(f"need {depth + count - 1} positions, pipeline has {context}")
    report(dict(kind="input", context=context, **case))
    errors = 0
    oracle = None

    def run(serial, stop, iteration, expected):
        nonlocal errors
        result = engine.generate(
            ids.copy(),
            count,
            stop,
            "serial" if serial else "mtp",
            paired_prompt=not serial,
            width=1 if serial else 5,
            tile=1 if serial else tile,
        )
        out = result["ids"]
        if expected is None:
            if len(out) != count:
                raise ValueError("serial reference did not return requested count")
            expected = out
        mismatch = next(
            (i for i, (a, b) in enumerate(zip(out, expected)) if a != b),
            None if len(out) == len(expected) else min(len(out), len(expected)),
        )
        errors += mismatch is not None
        report(
            dict(
                kind="stop" if stop else "fixed",
                depth=depth,
                iteration=iteration,
                reference=serial and not stop and iteration == 0,
                count=count,
                stop=sorted(stop),
                expected_length=len(expected),
                match=mismatch is None,
                first_difference=mismatch,
                text=decode(bpe, out),
                **result,
            )
        )
        return out

    for i in range(repeat):
        for serial in (True, False) if i % 2 == 0 else (False, True):
            out = run(serial, set(), i, oracle)
            if oracle is None:
                oracle = out

    if boundaries:
        # First token, first draft, last possible draft, bonus, next block.
        # A stop ID is inclusive and may occur earlier than the selected slot.
        stops = dict.fromkeys(oracle[k - 1] for k in (1, 2, 6, 7, 8) if k <= count)
        for token in stops:
            expected = oracle[: oracle.index(token) + 1]
            for serial in (True, False):
                run(serial, {token}, 0, expected)
    return errors


def self_test():
    class Bytes:
        @staticmethod
        def encode(text):
            return list(text.encode())

        @staticmethod
        def decode(token):
            return bytes([token])

    class Fake:
        context = 4096
        corrupt = False

        def generate(self, ids, count, stop, mode, paired_prompt, width, tile):
            serial = mode == "serial"
            config = (paired_prompt, width, tile)
            if config != ((False, 1, 1) if serial else (True, 5, 16)):
                raise AssertionError(config)
            out = list(b"abcdefaghi"[:count])
            if stop and not (self.corrupt and not serial):
                out = out[: out.index(next(iter(stop))) + 1]
            return {"mode": mode, "ids": out}

    engine = Fake()
    for depth in CASES:
        case = prompt(Bytes, depth)
        records = []
        errors = check(engine, Bytes, case, 10, 16, True, 2, records.append)
        lengths = [len(r["ids"]) for r in records if r["kind"] == "stop"]
        if errors or lengths != [1, 1, 2, 2, 6, 6, 8, 8]:
            raise AssertionError(lengths)
    engine.corrupt = True
    if check(engine, Bytes, case, 10, 16, True, 1, records.append) != 4:
        raise AssertionError("missed stop overshoot")
    emit({"kind": "cpu_self_test", "depths": list(CASES), "passed": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="257 tokens, 9 outputs")
    parser.add_argument("--depth", type=int, choices=CASES, action="append")
    parser.add_argument("--tile", type=int, choices=(2, 3, 4, 8, 16), default=16)
    parser.add_argument("-n", type=int, default=16)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--no-stops", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.model or args.n < 1 or args.repeat < 1:
        parser.error("supply a model and positive counts")
    if args.smoke and args.depth:
        parser.error("--smoke fixes depth at 257")
    depths = [257] if args.smoke else args.depth or CASES
    count = 9 if args.smoke else args.n

    from hybrid.pipeline import BPE, LIB, directory, pipeline_type

    with open(args.model, "rb") as f:
        meta = directory(f, tokenizer=True)[0]
        bpe = BPE(meta)
    cases = [prompt(bpe, depth) for depth in depths]
    errors = 0
    with pipeline_type(meta)(args.model, LIB) as engine:
        for case in cases:
            errors += check(
                engine, bpe, case, count, args.tile, not args.no_stops, args.repeat
            )
    emit({"kind": "summary", "mismatches": errors})
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
