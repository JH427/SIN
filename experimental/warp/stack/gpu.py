"""Standalone gfx1151 proof; run as python -B -m experimental.warp.stack.gpu."""

import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from . import __main__ as stack

HERE = Path(__file__).resolve().parent
FIELDS = ("full_ms", "stack_deep_ms", "score_tape_ms", "deep_replay_ms")


def reference():
    # Use the real HIP recurrence, not a second invocation of the new kernel.
    s = (HERE.parents[2] / "hybrid/pipeline.hip").read_text()
    sig = s[s.index("__device__ float sig(") : s.index("__device__ float sum32(")]
    start = s.index("template <int N, bool SigmoidGate = false")
    delta = s[start : s.index("#ifdef SIN_CARRY", start)]
    if delta.count("__global__ void delta(") != 1 or "layout.source(b)" not in delta:
        raise ValueError("unexpected reference kernel")
    return sig + delta


def encode(parent):
    slots, steps = stack.schedule(parent)
    return f"{len(parent)} {slots}\n" + "".join(
        f"{p} {row} {src} {dst}\n"
        for p, (row, src, dst) in zip(parent, steps, strict=True)
    )


def receipt(name, parent, lines):
    times = []
    for _ in range(6):
        tag, *values = next(lines).split()
        values = list(map(float, values))
        if tag != "time" or len(values) != 4 or not all(0 < v < 1e5 for v in values):
            raise ValueError("invalid timing")
        times.append(values)
    depths = [len(stack.path(parent, b)) for b in range(len(parent))]
    for b, d in enumerate(depths):
        if next(lines) != f"commit {b} {d}":
            raise ValueError("missing or incorrect commit")
    n = len(parent)
    slots = stack.schedule(parent)[0]
    return dict(
        shape=name,
        rows=n,
        slots=slots,
        commits=n,
        successors=n,
        score_updates=n * stack.LAYERS,
        deep_updates=max(depths) * stack.LAYERS,
        all_replay_updates=sum(depths) * stack.LAYERS,
        full_bytes=16 * stack.BANK,
        tape_bytes=n * stack.TAPE,
        stack_bytes=2 * stack.BANK + slots * stack.MATRIX + n * stack.TAPE,
        state_bytes_per_phase=n * stack.BANK,
        readout_bytes_per_phase=n * stack.LAYERS * 4096 * 4,
        **dict(zip(FIELDS, [round(median(x), 4) for x in zip(*times)], strict=True)),
        paired_deep_overhead_pct=round(
            median(100 * (b / a - 1) for a, b, _, _ in times), 3
        ),
        trials=times,
    )


def run():
    src = reference()
    fixtures = stack.examples()
    with TemporaryDirectory(dir=HERE) as temp:
        root = Path(temp)
        (root / "reference.inc").write_text(src)
        subprocess.run(
            [
                "hipcc",
                "-std=c++20",
                "-O3",
                "--offload-arch=gfx1151",
                "-I",
                temp,
                str(HERE / "proof.hip"),
                "-o",
                str(root / "check"),
            ],
            cwd=root,
            check=True,
        )
        result = subprocess.run(
            [str(root / "check")],
            input="".join(map(encode, fixtures.values())),
            text=True,
            stdout=subprocess.PIPE,
            cwd=root,
            check=True,
            timeout=60,
        )
    lines = iter(result.stdout.splitlines())
    rows = [receipt(name, p, lines) for name, p in fixtures.items()]
    if next(lines, None) is not None:
        raise ValueError("extra output")
    print(
        json.dumps(
            {
                "target": "gfx1151",
                "seed": 427,
                "layers": stack.LAYERS,
                "fields": FIELDS,
                "reference_sha256": hashlib.sha256(src.encode()).hexdigest(),
                "proof_sha256": hashlib.sha256(
                    (HERE / "proof.hip").read_bytes()
                ).hexdigest(),
                "all_exact": True,
                "fault_detected": True,
            }
        )
    )
    for row in rows:
        print(json.dumps(row))


if __name__ == "__main__":
    run()
