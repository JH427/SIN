"""Run from project root: .venv/bin/python -m qwen.wmma Qwen3-8B-Q4_1.gguf"""

import ctypes
import json
import subprocess
import sys
from pathlib import Path

from .gguf import GGUF

with open(sys.argv[1], "rb") as f:
    model = GGUF(f, 4096)
    t = model.tensors[4]
    if t.key() != "3:4096x4096x1":
        raise ValueError(t.key())
    data = ctypes.string_at(t.p, t.rows * t.cols // 32 * 20)
result = json.loads(subprocess.check_output(["build/compiler/wmma"], input=data))
result.update(
    model=Path(sys.argv[1]).name,
    tensor="blk.0.attn_q.weight Q4_1",
    inputs="synthetic FP32 uniform unit variance mt19937 seed 34",
    reference="CPU FP32 unpack, double reduction, FP32 output; all elements",
    timing="HIP event median of 9 after warmup, device resident Q4_1 and FP32, FP32 output",
)
print(json.dumps(result, indent=2))
