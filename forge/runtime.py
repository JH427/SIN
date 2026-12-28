"""Explicit dispatch and opt-in, content-bound local FORGE presets."""

import argparse
import hashlib
import json
import os
import runpy
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .io import Part, check, manifest

ROOT = Path(__file__).resolve().parents[1]


def paths(path, second=None, sidecar=None):
    with open(path, "rb") as f:
        m = manifest(f)
    if not m:
        from .plan import sources

        files = sources(path, second, sidecar)
        return tuple(map(str, files)) + (None,) * (3 - len(files))
    check(not second and not sidecar, "use the bundled sections of SHNF")
    n = len(m["parts"])
    return tuple(Part(path, i) for i in range(n)) + (None,) * (3 - n)


def profile(path):
    with open(path, "rb") as f:
        m = manifest(f)
    check(m is not None, "tuning requires SHNF v2")
    key = hashlib.sha256(json.dumps(m, sort_keys=True).encode())
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "SIN_Q_MODE"):
        key.update(repr(os.environ.get(name)).encode())
    key.update(os.uname().release.encode())
    for file in [
        ROOT / "forge/bench.py",
        ROOT / "runtime/lib/libsin.so",
        *sorted((ROOT / "build/hybrid").glob("*.so")),
    ]:
        if file.is_file() and file.name in {
            "bench.py",
            "libsin.so",
            "device.so",
            "decoder.so",
            "pipeline.so",
            "pipeline27.so",
            "pipeline27-twin.so",
            "four.so",
        }:
            key.update(file.name.encode())
            key.update(hashlib.sha256(file.read_bytes()).digest())
    if m["layout"] == "wave32-v1":
        for filename in ("pipeline-wave.so", "four-wave.so"):
            so = ROOT / "build/hybrid" / filename
            if so.is_file():
                key.update(hashlib.sha256(so.read_bytes()).digest())
    return Path.home() / ".local/share/sin/tuning" / (key.hexdigest() + ".json")


def tune(path):
    from .bench import tune as measure

    dest = profile(path)
    result = measure(path)
    dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as f:
        json.dump(result, f, allow_nan=False, indent=2)
    os.replace(f.name, dest)
    return {**result, "profile": str(dest)}


def preset(path):
    dest = profile(path)
    check(dest.is_file(), "no matching profile; run sin tune MODEL first")
    info = json.loads(dest.read_text())
    args = info.get("args") if isinstance(info, dict) else None
    # Never let a profile supply paths, serving flags, tools or arbitrary arguments.
    allowed = [[]]
    for twin in ([], ["--twin"]):
        base = twin + ["--tile", "16"]
        allowed.append(base)
        for width in (1, 3, 5):
            allowed.append(
                base
                + ["--mtp", "--width", str(width), "--draft-vocab", "65536"]
                + (["--min-gap", "3"] if width == 5 else [])
            )
        allowed.append(
            base + ["--mtp", "--width", "4", "--draft-recall", "--min-gap", "1"]
        )
    check(args in allowed, "invalid tuning preset")
    return args


@contextmanager
def staged_load(enable, decoder):
    if not enable:
        yield
        return
    check(decoder != "qwen", "staged loading requires a hybrid decoder")
    previous = os.environ.get("SIN_STAGED_LOAD")
    os.environ["SIN_STAGED_LOAD"] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("SIN_STAGED_LOAD", None)
        else:
            os.environ["SIN_STAGED_LOAD"] = previous


def run(path, options):
    from .format import inspect

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--second")
    parser.add_argument("--sidecar")
    parser.add_argument("--tuned", action="store_true")
    parser.add_argument("--staged-load", action="store_true")
    args, opts = parser.parse_known_args(options)
    info = inspect(path, args.second, args.sidecar)
    kind = info["decoder"]
    first, second, sidecar = paths(path, args.second, args.sidecar)
    if args.tuned:
        switches = {
            "--width",
            "--draft-vocab",
            "--min-gap",
            "--tile",
            "--mtp",
            "--twin",
            "--draft-recall",
        }
        check(
            not any(x.partition("=")[0] in switches for x in opts),
            "choose --tuned or explicit scheduling options",
        )
        opts += preset(path)
    if not opts:
        opts = ["--help"]
    models = [first]
    if kind == "four":
        models.append(second)
        if args.sidecar or (sidecar and "--mtp" in opts):
            opts += ["--sidecar", sidecar]
    module = {
        "four": "hybrid.four",
        "pipeline": "hybrid.pipeline",
        "qwen": "qwen.__main__",
    }[kind]
    with staged_load(args.staged_load, kind):
        return launch(kind, module, models, opts)


def launch(kind, module, models, opts):
    old = sys.argv
    try:
        sys.argv = ["sin " + kind, *models, *opts]
        if kind == "qwen":
            runpy.run_module(module, run_name="__main__")
        else:
            from importlib import import_module

            import_module(module).main()
    finally:
        sys.argv = old
