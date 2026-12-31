"""Frozen source continuation cohort; a local full-history SIN clone is required."""

import subprocess

from .wide import run

REVISION = "45bf84a784f38ba281dc77424af795cc25ee569e"
FILES = [
    "hybrid/pipeline.py",
    "qwen/api.py",
    "hybrid/four.py",
    "forge/__main__.py",
    "qwen/engine.py",
    "hybrid/tool_chat.py",
    "hybrid/inspect_model.py",
    "qwen/ascend.py",
    "hybrid/backbone.py",
    "forge/format.py",
    "qwen/policy.py",
    "qwen/gguf.py",
    "forge/bench.py",
    "hybrid/serve.py",
    "forge/plan.py",
    "hybrid/qwen4.py",
    "qwen/shnf.py",
    "forge/io.py",
    "hybrid/decode.py",
    "qwen/roofline.py",
    "hybrid/dense27.py",
    "hybrid/delta.py",
    "forge/chat.py",
    "forge/runtime.py",
    "hybrid/verify.py",
    "qwen/bench.py",
    "qwen/shnf_cache.py",
    "qwen/__main__.py",
    "forge/wave.py",
    "qwen/v6wmma.py",
]


def sources():
    for path in FILES:
        text = subprocess.check_output(
            ["git", "--no-replace-objects", "cat-file", "blob", REVISION + ":" + path],
            text=True,
        )
        yield path, text


if __name__ == "__main__":
    import sys

    run(sys.argv[1], sources, 256, 8, 6)
