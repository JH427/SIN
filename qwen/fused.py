"""Run the standalone fused projection and optionally compare the WMMA control."""

import argparse
import ctypes
import json
import subprocess

from .gguf import GGUF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Qwen3-8B Q4_1 GGUF")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-only", action="store_true")
    mode.add_argument(
        "--compare", action="store_true", help="also run build/wmmaphase/wmma"
    )
    args = parser.parse_args()
    with open(args.model, "rb") as f:
        model = GGUF(f, 4096)
        tensor = model.tensors[4]  # blk.0.attn_q.weight, per GGUF reader order
        if model.cfg.layers != 36 or tensor.key() != "3:4096x4096x1":
            parser.error("expected 36 layers and a 4096 x 4096 Q4_1 projection")
        data = ctypes.string_at(tensor.p, tensor.rows * tensor.cols // 32 * 20)

    def run(name, *flags):
        cmd = [f"build/wmmaphase/{name}", *flags]
        return json.loads(subprocess.check_output(cmd, input=data))

    result = run("fused", "--cpu-only") if args.cpu_only else run("fused")
    result.update(
        tensor="blk.0.attn_q.weight Q4_1",
        inputs="synthetic FP32 uniform unit variance mt19937 seed 34",
        reference="CPU FP32 unpack, double reduction, FP32 output; all elements",
    )
    if not args.cpu_only:
        result["timing"] = "HIP event median of 9 after warmup, resident Q4_1 and FP32"
    if args.compare:
        control = run("wmma")
        result["expanded_control"] = control

        def best_us(report):
            return min(v["including_conversions_us"] for v in report["variants"])

        result["inclusive_speedup"] = best_us(control) / best_us(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
