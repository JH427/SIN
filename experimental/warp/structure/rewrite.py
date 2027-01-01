"""Pinned text-only rewrite after a partial rename. No generated code runs."""

import ast
import re
import subprocess

REV = "0b41cb2c631381d674578a10a6ca006a5a0df1f6"
FILES = (
    "forge/runtime.py",
    "forge/io.py",
    "forge/chat.py",
    "forge/format.py",
    "hybrid/pipeline.py",
    "hybrid/four.py",
    "hybrid/tool_chat.py",
    "hybrid/serve.py",
    "qwen/gguf.py",
    "qwen/api.py",
    "qwen/engine.py",
    "qwen/ascend.py",
)
COUNT = 64


def source(path):
    return subprocess.check_output(
        ["git", "--no-replace-objects", "cat-file", "blob", REV + ":" + path], text=True
    )


def select(text):
    lines = text.splitlines(keepends=True)
    for function in ast.walk(ast.parse(text)):
        if not isinstance(function, ast.FunctionDef):
            continue
        block = "".join(lines[function.lineno - 1 : function.end_lineno])[:800]
        if len(block) < 420 or "revised_input" in block:
            continue
        for arg in function.args.args:
            if arg.arg == "self":
                continue
            regex = re.compile(r"\b" + re.escape(arg.arg) + r"\b")
            matches = list(regex.finditer(block))
            if len(matches) < 2 or matches[1].start() > 210:
                continue
            revised = regex.sub("revised_input", block)
            intro = f"Rewrite the excerpt exactly, changing every whole word {arg.arg} to revised_input. Do not explain.\nOriginal:\n{block}\nRewritten:\n"
            cut = matches[0].start() + len("revised_input")
            return intro, revised, cut
    raise ValueError("no eligible function")


def run(image):
    from forge.chat import chat_engine
    from forge.format import inspect
    from hybrid.inspect_model import require

    from ..ignition import activate
    from ..qualify.__main__ import setup
    from ..qualify.edge import emit
    from ..ruler.engine import generate
    from ..ruler.pattern import Ruler
    from .policy import Structure

    with chat_engine(image, inspect(image), [], 16384, 128, True) as (e, bpe):
        libs = setup(e)
        for i, path in enumerate(FILES):
            intro, revised, cut = select(source(path))
            ids = bpe.encode(intro + revised[:cut])
            want = bpe.encode(revised[cut:])[:COUNT]
            require(
                len(want) == COUNT
                and bpe.encode(intro + revised)[: len(ids) + COUNT] == ids + want,
                "token boundary",
            )
            activate(e, libs["quad"])
            ref = e.generate(ids, COUNT, set(), "serial", tile=128)["ids"]
            require(len(ref) == COUNT, "serial")
            prefix = next(
                (k for k, (x, y) in enumerate(zip(want, ref, strict=True)) if x != y),
                COUNT,
            )
            activate(e, libs["wide"])
            keys = {}
            for t in range(6):
                for arm in ("ruler", "structure")[:: 1 - 2 * ((t + i) % 2)]:
                    r = generate(
                        e,
                        bpe,
                        ids,
                        COUNT,
                        set(),
                        policy=Ruler if arm == "ruler" else Structure,
                    )
                    counts = [r["hits"], r["checks"], r["trials"], *r["pattern"]]
                    require(
                        r["ids"] == ref and keys.setdefault(arm, counts) == counts,
                        "drift",
                    )
                    emit(
                        case=i,
                        arm=arm,
                        turn=t,
                        n=len(ids),
                        correct_prefix=prefix,
                        first=r["prefill_ms"],
                        wall=r["wall_ms"],
                        counters=counts,
                    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
