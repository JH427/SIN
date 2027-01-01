"""WARP / IGNITION: balanced Qwen4 kernel × draft-policy experiment."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path

from hybrid.inspect_model import require

ARMS = ("quad", "jet", "elastic", "ignition")


def order(turn):
    # Williams design: every pair of distinct arms occurs in each direction
    # exactly once per four timed rounds. Turn zero is an untimed warmup.
    if not turn:
        return ARMS
    return tuple(ARMS[(turn - 1 + i) % 4] for i in (0, 1, 3, 2))


def bind(e):
    stock = e.ops
    buffers = {6: e.mem}
    sizes = {6: stock.four_bytes()}
    arms = {}
    for name in ARMS:
        jet = name in ("jet", "ignition")
        wide = name in ("elastic", "ignition")
        banks = 16 if wide else 6
        g = (
            stock
            if name == "quad"
            else C.CDLL(str(Path("build/hybrid") / f"four-{name}.so"))
        )
        g.four_step.argtypes = stock.four_step.argtypes
        g.pipeline_reset.argtypes = stock.pipeline_reset.argtypes
        g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
        size = g.four_bytes()
        require(
            g.four_model_bytes() == C.sizeof(e.plan)
            and g.pipeline_context() == e.context
            and g.pipeline_prompt_rows() == 128
            and g.pipeline_quad() == 1
            and g.pipeline_fan_heads() == 4
            and (g.pipeline_banks() if hasattr(g, "pipeline_banks") else 6) == banks
            and (g.pipeline_jet() if hasattr(g, "pipeline_jet") else 0) == int(jet),
            "incompatible " + name,
        )
        if banks not in buffers:
            require(size == sizes[6] + 600 * 1024**2, "unexpected state size")
            buffers[banks] = e.alloc(size)
            sizes[banks] = size
        require(size == sizes[banks], "workspace mismatch")
        arms[name] = (g, buffers[banks], banks, 4 if wide else 0)
    return arms


def add_wide(e, libs):
    """Opt-in Q8 prefill arm. Reuse the IGNITION workspace, not its state."""
    stock, mem, _, _ = libs["ignition"]
    g = C.CDLL("build/hybrid/four-cs-wide.so")
    g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
    require(
        g.four_bytes() == stock.four_bytes()
        and g.four_model_bytes() == C.sizeof(e.plan)
        and g.pipeline_banks() == 16
        and g.pipeline_jet() == 1
        and g.pipeline_context() == 16384
        and g.pipeline_prompt_rows() == 128
        and g.pipeline_quad() == 1
        and g.pipeline_fan_heads() == 4,
        "ABI",
    )
    g.four_step.argtypes = stock.four_step.argtypes
    g.pipeline_reset.argtypes = stock.pipeline_reset.argtypes
    libs["wide"] = (g, mem, 16, 4)


def activate(e, arm):
    require(e.snapshot is None and e.cached is None, "disable prefix reuse")
    e.ops, e.mem, e.verification_banks, e.draft_ramp = arm


def run(image, count, only):
    from experimental.forge.elastic import fixtures
    from forge.chat import chat_engine
    from forge.format import inspect

    info = inspect(image)
    require(
        info["architecture"] == "qwen4exp" and info["layout"] == "execution-page-v1",
        "expected standard Qwen4 image",
    )
    with chat_engine(image, info, [], 16384, 128, True) as (e, bpe):
        arms = bind(e)
        e.early_text = e.draft_tail = e.draft_recall = True
        e.min_gap = 1
        e.draft_vocab = 8192
        for label, text in fixtures().items():
            if only and label != only:
                continue
            ids = bpe.encode(text)[:128]
            activate(e, arms["quad"])
            target = e.generate(ids, count, set(), "serial", tile=128)["ids"]
            require(len(target) == count, "short reference")
            digest = hashlib.sha256(json.dumps(target).encode()).hexdigest()
            counters = {}
            for turn in range(5):
                for name in order(turn):
                    activate(e, arms[name])
                    r = e.generate(ids, count, set(), "mtp", width=4, tile=128)
                    output = r.pop("ids")
                    require(
                        output == target and not r["reused"],
                        f"{label}/{name}: greedy drift or cache hit",
                    )
                    checks = count - 1 - r["hits"]
                    require(checks == r.get("checks", checks), "check count drift")
                    key = r["trials"], r["hits"], r.get("extended", 0)
                    require(
                        counters.setdefault(e.verification_banks, key) == key,
                        "kernel changed speculation",
                    )
                    print(
                        json.dumps(
                            dict(
                                fixture=label,
                                input=len(ids),
                                count=count,
                                arm=name,
                                turn=turn,
                                sha256=digest,
                                workspace=e.ops.four_bytes(),
                                **{**r, "checks": checks},
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    from experimental.forge.elastic import fixtures

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image")
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--only", choices=tuple(fixtures()))
    a = p.parse_args()
    require(2 <= a.count <= 16256, "expected 2..16256 output IDs")
    run(a.image, a.count, a.only)
