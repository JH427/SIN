"""Static code object inventory; not dynamic instructions or occupancy."""

import argparse
import ctypes as C
import json
import re
import subprocess
import tempfile
from pathlib import Path


def tool(name, *args, cwd):
    return subprocess.check_output(
        [str(Path("/opt/rocm/llvm/bin") / name), *args], cwd=cwd, text=True
    )


def blocks(obj, sym):
    # Runtime resource ceiling for the compiled function, not measured residency.
    hip = C.CDLL("libamdhip64.so")
    module = C.c_void_p()
    fn = C.c_void_p()
    count = C.c_int()
    if (
        hip.hipInit(0)
        or hip.hipSetDevice(0)
        or hip.hipModuleLoad(C.byref(module), bytes(obj))
    ):
        raise RuntimeError("load code object")
    try:
        if hip.hipModuleGetFunction(
            C.byref(fn), module, sym.encode()
        ) or hip.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
            C.byref(count), fn, 128, C.c_size_t(0)
        ):
            raise RuntimeError("occupancy")
        return count.value
    finally:
        hip.hipModuleUnload(module)


def collect(arm, occupancy):
    with tempfile.TemporaryDirectory() as d:
        lib = Path("build/hybrid/four-cs-" + arm + ".so").resolve(strict=True)
        (Path(d) / "lab.so").symlink_to(lib)
        tool("llvm-objdump", "--offloading", "lab.so", cwd=d)
        (obj,) = Path(d).glob("*gfx1151")
        symbols = tool("llvm-readelf", "-sW", obj, cwd=d).splitlines()
        attrs = {
            x.split()[-1]: int(x.split()[1], 16)
            for x in symbols
            if ".num_vgpr" in x or ".private_seg_size" in x
        }
        for width in (6, 9, 13, 16, 32):
            if width == 32:
                prefix = "14shared_outputsILi8ELi8ELb0ELi4E"
            elif arm in ("jet2", "pairscatter"):
                prefix = f"14shared_outputsILi8ELi{width}ELb0ELi2E"
            else:
                prefix = f"4gemvILi8ELi{width}ELb0ELb0ELb0E"
            (sym,) = {x.split()[-1] for x in symbols if "FUNC" in x and prefix in x}
            asm = tool("llvm-objdump", "-d", "--disassemble-symbols=" + sym, obj, cwd=d)
            ops = re.findall(
                r"^\s+([a-z]\w*)\s+.*// [0-9A-Fa-f]+:", asm, flags=re.MULTILINE
            )
            if not ops:
                raise ValueError("no disassembly")
            print(
                json.dumps(
                    {
                        "arm": arm,
                        **({"max_blocks": blocks(obj, sym)} if occupancy else {}),
                        "n": width,
                        "vgpr": attrs[sym + ".num_vgpr"],
                        "private": attrs[sym + ".private_seg_size"],
                        "bpermute": ops.count("ds_bpermute_b32"),
                        "static_ops": len(ops),
                    }
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--occupancy", action="store_true", help="query HIP on the local GPU"
    )
    args = parser.parse_args()
    for arm in ("ignition", "jet2", "scatter", "pairscatter", "wide"):
        collect(arm, args.occupancy)
