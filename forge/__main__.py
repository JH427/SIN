"""Local model management for SIN. Decoder and benchmark imports stay lazy."""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from .format import compile_model, inspect, restore, verify

LIBRARY = Path.home() / ".local/share/sin/models"
SHARD = re.compile(r"-(\d{5})-of-\d{5}$")


def resolve(value):
    path = Path(value).expanduser()
    if path.exists() or path.name != str(value):
        return path
    matches = [
        p
        for p in LIBRARY.glob("*.shnf")
        if p.stem.casefold().startswith(path.name.casefold())
    ]
    if len(matches) > 1:
        raise ValueError(
            "ambiguous model name: " + ", ".join(sorted(p.stem for p in matches))
        )
    if not matches:
        raise ValueError("model not found; use sin models list")
    return matches[0]


def emit(data):
    print(json.dumps(data, indent=2, default=str, allow_nan=False))


def source_options(parser):
    parser.add_argument(
        "--second", type=Path, help="second GGUF shard (normally inferred)"
    )
    parser.add_argument("--sidecar", type=Path, help="separate Qwen4 predictor GGUF")


def compile_options(parser):
    parser.add_argument("--target", choices=["gfx1151"], default="gfx1151")
    parser.add_argument(
        "--verify", action="store_true", help="verify after writing (always enabled)"
    )
    parser.add_argument(
        "--optimize", choices=["maximum"], help="run GPU tuning after verification"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="preview sizes and paths without writing or tuning",
    )


def parser():
    cli = argparse.ArgumentParser(
        prog="sin", description="Compile and run trusted local models on Strix Halo."
    )
    commands = cli.add_subparsers(dest="command", required=True)
    info = commands.add_parser("inspect", help="inspect GGUF or SHNF metadata")
    info.add_argument("model", type=Path)
    source_options(info)
    build = commands.add_parser("compile", help="compile GGUF to verified SHNF v2")
    build.add_argument("model", type=Path, help="GGUF file or first shard")
    build.add_argument(
        "-o",
        "--output",
        type=Path,
        help="new file (default: ~/.local/share/sin/models/NAME.shnf)",
    )
    build.add_argument(
        "--wave32",
        action="store_true",
        help="experimental interleaved hybrid image; needs -o and make wave32",
    )
    source_options(build)
    compile_options(build)
    check = commands.add_parser(
        "verify", help="check SHNF integrity, optionally against GGUF"
    )
    check.add_argument("model", type=Path)
    check.add_argument("--against", type=Path, help="source GGUF or first shard")
    source_options(check)
    unpack = commands.add_parser(
        "restore", help="recover original GGUF file(s) from SHNF"
    )
    unpack.add_argument("model", type=Path, metavar="SHNF")
    unpack.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        metavar="ORIGINAL.gguf",
        help="first file; additional parts use .ple.gguf and .mtp.gguf siblings",
    )
    tune = commands.add_parser(
        "tune", help="measure and cache GPU settings for run --tuned"
    )
    tune.add_argument("model", type=Path, metavar="SHNF")
    chat = commands.add_parser("chat", help="interactive or one-shot chat, no server")
    chat.add_argument("model")
    chat.add_argument("prompt", nargs="?")
    chat.add_argument("-n", type=int, default=256)
    chat.add_argument("--tuned", action="store_true")
    chat.add_argument(
        "--quad",
        action="store_true",
        help="exact shared-output prefill; make quad and --tile 32, 64 or 128",
    )
    chat.add_argument(
        "--tile",
        type=int,
        default=16,
        choices=(16, 32, 64, 128, 256, 512),
        help="32-128: make bulk; 256/512 MoE: make span",
    )
    chat.add_argument(
        "--prefix-cache",
        action="store_true",
        help="reuse an exact hybrid conversation prefix (no draft recall)",
    )
    chat.add_argument(
        "--staged-load",
        action="store_true",
        help="overlap mapped reads and hybrid GPU upload",
    )
    chat.add_argument(
        "--ctx", type=int, help="Qwen4 only: beyond 2048 requires make four-long"
    )
    run = commands.add_parser(
        "run",
        help="run GGUF or SHNF",
        usage="sin run MODEL [PROMPT] [DECODER OPTIONS]",
        description="Use --tuned for cached settings; --staged-load for hybrid GPU uploads.",
    )
    run.add_argument("model")
    run.add_argument(
        "options", nargs=argparse.REMAINDER, help="use MODEL --help for decoder options"
    )
    commands.add_parser("benchmark", help="compare GGUF and SHNF performance")
    models = commands.add_parser("models", help="discover and compile local models")
    actions = models.add_subparsers(dest="action", required=True)
    scan = actions.add_parser("scan", help="inspect local model files")
    listing = actions.add_parser("list", help="list the SIN library")
    sub = actions.add_parser(
        "compile", help="batch compile supported GGUF files", allow_abbrev=False
    )
    for action in (scan, listing, sub):
        action.add_argument(
            "--root",
            action="append",
            type=Path,
            help="search directory (repeatable; replaces HF snapshots and SIN library)",
        )
    sub.add_argument(
        "--all",
        action="store_true",
        required=True,
        help="select all matching GGUF sources",
    )
    selection = sub.add_mutually_exclusive_group()
    selection.add_argument("--architecture", help="only this GGUF architecture")
    selection.add_argument(
        "--compatible",
        action="store_true",
        help="allow multiple supported architectures in one batch",
    )
    sub.add_argument(
        "--output-dir",
        type=Path,
        default=LIBRARY,
        help="destination (default: ~/.local/share/sin/models)",
    )
    compile_options(sub)
    return cli


def default_roots():
    cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    home = Path(os.getenv("HF_HOME") or cache / "huggingface")
    hub = Path(
        os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or home / "hub"
    )
    yield from sorted(hub.expanduser().glob("models--*/snapshots"))
    if LIBRARY.is_dir():
        yield LIBRARY


def discover(roots):
    seen = set()
    for root in roots or default_roots():
        root = root.expanduser().absolute()
        if not root.is_dir():
            raise ValueError(f"not a directory: {root}")
        for path in sorted(root.rglob("*")):
            kind = path.suffix.lower()
            if kind not in (".gguf", ".shnf") or not path.is_file():
                continue
            shard = SHARD.search(path.stem)
            if kind == ".gguf" and shard and shard[1] != "00001":
                continue
            # HF snapshot symlinks can share a blob. Keep the snapshot path
            # for sibling shard inference, not the extensionless blob name.
            identity = path.resolve()
            if identity not in seen:
                seen.add(identity)
                yield path


def destination(source, directory):
    return directory / (SHARD.sub("", source.stem) + ".shnf")


def check_output(path):
    if os.path.lexists(path):
        raise FileExistsError(f"refusing to overwrite {path}")


def build(source, output, optimize, second=None, sidecar=None, *, wave32=False):
    check_output(output)
    # format.staging creates the private directory and publishes without replacement.
    result = compile_model(
        source, output, second=second, sidecar=sidecar, wave32=wave32
    )
    if optimize == "maximum":
        from .runtime import tune

        result["tuning"] = tune(output)
    return result


def models(args):
    batch = args.action == "compile"
    rows = []
    roots = args.root
    if args.action == "list" and not roots:
        if not LIBRARY.is_dir():
            return emit([])
        roots = [LIBRARY]
    for path in discover(roots):
        if batch and path.suffix.lower() != ".gguf":
            continue
        try:
            info = inspect(path)
        except (OSError, ValueError, RuntimeError) as exc:
            rows.append({"path": path, "skipped": str(exc)})
            continue
        row = {k: info[k] for k in ("architecture", "decoder", "format", "bytes")}
        row["path"] = path
        if batch:
            if info["format"] != "GGUF" or not info["decoder"]:
                row["skipped"] = "not a supported GGUF source"
            elif args.architecture and info["architecture"] != args.architecture:
                row["skipped"] = "architecture filter"
            else:
                row["output"] = destination(path, args.output_dir.expanduser())
        rows.append(row)
    if not batch:
        emit(rows)
        return

    selected = [row for row in rows if "output" in row]
    outputs = set()
    for row in selected:
        output = row["output"]
        if not args.dry_run:
            check_output(output)
        elif os.path.lexists(output):
            row["conflict"] = "output exists"
        if output in outputs:
            raise ValueError(
                f"multiple sources map to {output}; narrow --root or compile individually"
            )
        outputs.add(output)
    architectures = {row["architecture"] for row in selected}
    if len(architectures) > 1 and not (args.compatible or args.dry_run):
        raise ValueError(
            "multiple architectures: select --architecture ARCH or explicitly allow --compatible"
        )
    report = {
        "models": rows,
        "selected": len(selected),
        "bytes": sum(row["bytes"] for row in selected),
    }
    if args.dry_run:
        emit(dict(report, dry_run=True))
        return
    if not selected:
        raise ValueError(
            "no matching GGUF sources; use models scan to check compatibility"
        )
    for row in selected:
        row["result"] = build(row["path"], row["output"], args.optimize)
    emit(report)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cli = parser()
    try:
        if argv and argv[0] == "benchmark":
            from .bench import main as benchmark

            return benchmark(argv[1:])
        args = cli.parse_args(argv)
        if args.command in ("run", "chat", "inspect", "verify", "restore", "tune"):
            args.model = resolve(args.model)
        if args.command == "chat" or (
            args.command == "run" and set(args.options) <= {"--tuned", "--staged-load"}
        ):
            from .chat import chat

            if args.command == "run":
                return chat(
                    args.model,
                    tuned="--tuned" in args.options,
                    **({"staged": True} if "--staged-load" in args.options else {}),
                )
            return chat(
                args.model,
                args.prompt,
                args.n,
                args.tuned,
                staged=args.staged_load,
                ctx=args.ctx,
                cache=args.prefix_cache,
                tile=args.tile,
                quad=args.quad,
            )
        if args.command == "run":
            from .runtime import run

            return run(args.model, args.options)
        if args.command == "models":
            return models(args)
        if args.command == "inspect":
            emit(inspect(args.model, second=args.second, sidecar=args.sidecar))
        elif args.command == "restore":
            check_output(args.output)
            emit(restore(args.model, args.output))
        elif args.command == "tune":
            from .runtime import tune

            emit(tune(args.model))
        elif args.command == "verify":
            if (args.second or args.sidecar) and not args.against:
                cli.error("--second and --sidecar require --against for verification")
            emit(
                verify(
                    args.model,
                    against=args.against,
                    second=args.second,
                    sidecar=args.sidecar,
                )
            )
        else:
            if args.wave32 and not args.output:
                cli.error("--wave32 requires a separate --output path")
            output = (
                args.output.expanduser()
                if args.output
                else destination(args.model, LIBRARY)
            )
            if args.dry_run:
                check_output(output)
                info = inspect(
                    args.model,
                    second=args.second,
                    sidecar=args.sidecar,
                    wave32=args.wave32,
                )
                if info["format"] != "GGUF" or not info["decoder"]:
                    raise ValueError("expected a supported GGUF source")
                emit(dict(info, dry_run=True, output=str(output)))
            else:
                emit(
                    build(
                        args.model,
                        output,
                        args.optimize,
                        args.second,
                        args.sidecar,
                        wave32=args.wave32,
                    )
                )
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        cli.exit(1, f"sin: {exc}\n")
    except KeyboardInterrupt:
        cli.exit(130, "sin: interrupted\n")


if __name__ == "__main__":
    sys.exit(main())
