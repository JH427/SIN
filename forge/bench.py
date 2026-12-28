"""Sequential, single-resident GGUF/SHNF benchmarks and in-memory tuning."""

import argparse
import json
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter

PROMPT = "def merge_sorted(left, right):\n    result = []\n    while"


@contextmanager
def _open(path, info, second=None, sidecar=None, *, twin=False):
    from forge.runtime import paths

    first, part, draft = paths(path, second, sidecar)
    decoder = info["decoder"]
    if decoder == "four":
        from hybrid.four import Four

        if not part:
            raise ValueError("Four requires a second part (--second for GGUF)")
        with Four(first, part, draft) as engine:
            yield engine, engine.bpe
    elif decoder == "qwen":
        from qwen.engine import Engine

        with closing(Engine(first)) as engine:
            yield engine, engine.bpe
    elif decoder == "pipeline":
        from forge.io import model_open
        from hybrid.pipeline import BPE, LIB, directory, pipeline_type

        with model_open(first) as f:
            meta = directory(f, tokenizer=True)[0]
        bpe = BPE(meta)
        with pipeline_type(meta, twin=twin)(first, LIB) as engine:
            yield engine, bpe
    else:
        raise ValueError(f"unsupported decoder: {decoder}")


def _measure(
    engine,
    bpe,
    decoder,
    prompt,
    tokens,
    rounds,
    *,
    width=0,
    gap=0,
    early=False,
    recall=False,
):
    ids = bpe.encode(prompt)
    if not ids:
        raise ValueError("empty prompt")
    if decoder != "qwen":
        engine.early_text = early
        engine.draft_recall = recall
        engine.draft_vocab = 8192 if recall else (65536 if width else 248320)
        engine.min_gap = gap

    samples = []
    reference = None
    for _ in range(rounds + 1):  # one unreported warm-up per configuration
        start = perf_counter()
        if decoder == "qwen":
            stream = engine.generate(ids, tokens)
        else:
            stream = engine.stream(
                ids,
                tokens,
                bpe.end,
                "mtp" if width else "serial",
                width=width or 1,
                tile=16,
            )
        first = next(stream, None)
        ready = perf_counter()
        output = [first, *stream]
        finish = perf_counter()
        if first is None or len(output) > tokens:
            raise ValueError("invalid generation length")
        if reference is None:
            reference = output
            continue
        if output != reference:
            raise ValueError("greedy output IDs changed between rounds")
        samples.append((ready - start, finish - start, finish - ready))

    ttft, full, decode = map(median, zip(*samples))
    n = len(reference)
    return {
        "prompt_tokens": len(ids),
        "tokens": n,
        "ids": reference,
        "ttft_ms": 1000 * ttft,
        "full_ms": 1000 * full,
        "decode_ms": 1000 * decode,
        "full_tps": n / full,
        "decode_tps": (n - 1) / decode if n > 1 and decode else 0,
    }


def _variants(info):
    yield False
    if info["decoder"] == "pipeline" and info["architecture"] == "qwen35":
        from hybrid.pipeline import LIB, Twin27

        if Path(LIB).with_name(Twin27.binary).is_file():
            yield True


def tune(path):
    """Rank reproducible CLI configurations by warmed whole-request latency."""
    from forge.format import inspect

    info = inspect(path)
    if info["format"] != "SHNF v2":
        raise ValueError("maximum tuning requires SHNF v2")
    decoder = info["decoder"]
    rounds = 3
    trials = []
    reference = None
    for twin in _variants(info):
        with _open(path, info, twin=twin) as (engine, bpe):
            settings = [(0, 0)]
            base = []
            if decoder != "qwen":
                base = (["--twin"] if twin else []) + ["--tile", "16"]
                settings.extend([(1, 0), (3, 0), (5, 3), (4, 1)])
            for width, gap in settings:
                args = base.copy()
                if width == 4:
                    args.extend(["--mtp", "--width", "4", "--draft-recall"])
                elif width:
                    args.extend(
                        ["--mtp", "--width", str(width), "--draft-vocab", "65536"]
                    )
                if gap:
                    args.extend(["--min-gap", str(gap)])
                # Early emission is server-only. Report it separately so that
                # every eligible winner can be replayed by the one-shot CLI.
                early_supported = twin and getattr(engine, "prompt_rows", 0) == 16
                for early in [False, True] if early_supported else [False]:
                    result = _measure(
                        engine,
                        bpe,
                        decoder,
                        PROMPT,
                        32,
                        rounds,
                        width=width,
                        gap=gap,
                        early=early,
                        recall=width == 4,
                    )
                    ids = result.pop("ids")
                    if reference is None:
                        reference = ids
                    trials.append(
                        {
                            "args": args,
                            "early_text": early,
                            "ids_match": ids == reference,
                            **result,
                        }
                    )
    eligible = [t for t in trials if t["ids_match"] and not t["early_text"]]
    winner = min(eligible, key=lambda t: t["full_ms"])
    return {"args": winner["args"], "rounds": rounds, "trials": trials}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="benchmark", description=__doc__)
    parser.add_argument("original", metavar="ORIGINAL.gguf")
    parser.add_argument("compiled", metavar="COMPILED.shnf")
    parser.add_argument(
        "--compare", action="store_true", help="include compiled/original rate ratios"
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--second")
    parser.add_argument("--sidecar")
    opts = parser.parse_args(argv)
    if min(opts.rounds, opts.tokens) < 1 or not opts.prompt:
        parser.error("positive rounds and tokens and a nonempty prompt are required")

    from forge.format import inspect

    original = inspect(opts.original, second=opts.second, sidecar=opts.sidecar)
    compiled = inspect(opts.compiled)
    if original["format"] != "GGUF" or compiled["format"] != "SHNF v2":
        parser.error("expected GGUF followed by SHNF v2")
    if any(original[k] != compiled[k] for k in ("architecture", "decoder")):
        parser.error("model architecture or decoder mismatch")
    decoder = original["decoder"]
    if decoder != "four" and (opts.second or opts.sidecar):
        parser.error("--second and --sidecar require Four")

    def run(path, info, second=None, sidecar=None):
        start = perf_counter()
        with _open(path, info, second, sidecar) as (engine, bpe):
            startup = perf_counter() - start
            result = _measure(
                engine,
                bpe,
                decoder,
                opts.prompt,
                opts.tokens,
                opts.rounds,
                width=3 if opts.sidecar else 0,
            )
        return {"startup_ms": startup * 1000, **result}

    a = run(opts.original, original, opts.second, opts.sidecar)
    b = run(opts.compiled, compiled)
    match = a["ids"] == b["ids"]
    report = {
        "rounds": opts.rounds,
        "statistic": "median",
        "ids_match": match,
        "original": a,
        "compiled": b,
    }
    if opts.compare and match:
        report["speedup"] = {
            key: b[key] / a[key] if a[key] else None
            for key in ("full_tps", "decode_tps")
        }
    print(json.dumps(report, indent=2))
    if not match:
        raise SystemExit("benchmark: output IDs differ")


if __name__ == "__main__":
    main()
