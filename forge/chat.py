"""An in-process greedy chat session. No port, tools or persistent transcript."""

import codecs
import sys
from contextlib import contextmanager

from .bench import _open
from .format import inspect
from .io import check
from .runtime import paths, preset, staged_load


def clean(s):
    # A model response must not write terminal escape sequences.
    return "".join(c for c in s if c in "\n\t" or c.isprintable())


def session(engine, bpe, budget, initial=None):
    from qwen.api import chat_ids

    history = []
    if initial is None:
        print("SIN · /reset clears the conversation · /quit exits", file=sys.stderr)
    while True:
        try:
            text = (
                initial
                if initial is not None
                else input("you › " if sys.stdin.isatty() else "")
            )
        except EOFError:
            return
        if initial is None:
            if text.strip() in ("/quit", "/exit"):
                return
            if text.strip() == "/reset":
                history.clear()
                if (
                    getattr(getattr(engine, "engine", None), "snapshot", None)
                    is not None
                ):
                    engine.engine.cached = None
                continue
            if not text.strip():
                continue
        turn = [*history, {"role": "user", "content": text}]
        try:
            ids, _ = getattr(engine, "chat_ids", chat_ids)(engine, turn, [])
            count = min(budget, engine.cfg.ctx - len(ids))
            check(count > 0, "context exhausted")
        except ValueError as e:
            if initial is not None:
                raise
            print(f"{e}; try /reset", file=sys.stderr)
            continue
        decoder = codecs.getincrementaldecoder("utf8")("replace")
        chunks = []
        if initial is None and sys.stdin.isatty():
            print("sin › ", end="", flush=True)
        for token in engine.generate(ids, count):
            if token not in bpe.end:
                part = decoder.decode(bpe.decode(token))
                chunks.append(part)
                print(clean(part), end="", flush=True)
        chunks.append(decoder.decode(b"", final=True))
        print(clean(chunks[-1]), flush=True)
        if initial is not None:
            return
        answer = "".join(chunks)
        if answer.strip():
            history = turn + [{"role": "assistant", "content": answer}]


def chat(
    path,
    prompt=None,
    n=256,
    tuned=False,
    *,
    staged=False,
    ctx=None,
    cache=False,
    tile=16,
    quad=False,
):
    from hybrid.serve import Adapter

    check(1 <= n <= 4096, "choose 1..4096 output tokens")
    check(not quad or tile in (32, 64, 128), "--quad requires --tile 32, 64 or 128")
    info = inspect(path)
    opts = (
        preset(path)
        if tuned
        else ["--mtp", "--tile", "16", "--width", "3", "--draft-vocab", "65536"]
    )

    check(
        tile in (16, 32, 64, 128, 256, 512)
        and (tile == 16 or info["decoder"] != "qwen"),
        "wide prefill requires a hybrid model",
    )
    check(
        tile <= 128 or info["architecture"] in ("qwen35moe", "qwen4exp"),
        "tiles above 128 require Qwen3.6 or Qwen4",
    )
    if cache:
        check(
            info["decoder"] != "qwen" and "--draft-recall" not in opts,
            "prefix caching needs a hybrid without draft recall; omit --tuned",
        )

    def value(k, default):
        return int(opts[opts.index(k) + 1]) if k in opts else default

    with (
        staged_load(staged, info["decoder"]),
        chat_engine(path, info, opts, ctx, tile, quad) as (engine, bpe),
    ):
        if info["decoder"] != "qwen":
            engine.early_text = True
            engine.draft_recall = "--draft-recall" in opts
            engine.draft_vocab = value(
                "--draft-vocab", 8192 if engine.draft_recall else 248320
            )
            engine.min_gap = value("--min-gap", 0)
            if cache:
                engine.enable_prefix_cache()
            engine = Adapter(
                engine,
                bpe,
                path,
                engine.context,
                value("--width", 0),
                tile,
            )
        session(engine, bpe, n, prompt)


@contextmanager
def chat_engine(path, info, opts, ctx, tile, quad):
    wide = tile > 16
    if ctx is not None or (wide and info["decoder"] == "four"):
        from hybrid.four import Four

        check(info["decoder"] == "four", "chat --ctx is currently for Qwen4 only")
        with Four(
            *paths(path),
            context=2048 if ctx is None else ctx,
            wide=wide,
            span=tile > 128,
            quad=quad,
        ) as engine:
            yield engine, engine.bpe
    elif wide:
        from hybrid.pipeline import BPE, LIB, directory, pipeline_type

        from .io import model_open

        first, _, _ = paths(path)
        with model_open(first) as f:
            meta = directory(f, tokenizer=True)[0]
        model = pipeline_type(meta, twin="--twin" in opts)(first, LIB)
        model.wide = True
        model.span = tile > 128
        model.quad = quad
        with model as engine:
            yield engine, BPE(meta)
    else:
        with _open(path, info, twin="--twin" in opts) as model:
            yield model
