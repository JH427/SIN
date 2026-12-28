import argparse
import json
import sys
from pathlib import Path

parser = argparse.ArgumentParser(prog="sin qwen")
parser.add_argument("model")
parser.add_argument("prompt", nargs="?")
parser.add_argument("-n", type=int, default=32)
parser.add_argument("--ctx", type=int, default=2048)
parser.add_argument("--retune", action="store_true")
parser.add_argument("--serve", type=int, metavar="PORT")
parser.add_argument(
    "--prefix-cache",
    action="store_true",
    help="reuse one resident KV prefix across requests (trusted single user only)",
)
parser.add_argument("--draft", help="lookup or path to tokenizer-compatible Qwen3 GGUF")
parser.add_argument("--draft-width", type=int, default=3, choices=range(1, 8))
parser.add_argument(
    "--shnf-pairs",
    action="store_true",
    help="experimental Coder paired layout; adds 10.125 GiB",
)
parser.add_argument(
    "--wfn-pairs", action="store_true", dest="shnf_pairs", help=argparse.SUPPRESS
)
parser.add_argument(
    "--adaptive",
    action="store_true",
    help="measure target cost and switch drafting strategies within a request",
)
parser.add_argument(
    "--predictive",
    action="store_true",
    help="experimental adaptive prefix survival and draft catch-up cost gate",
)
parser.add_argument(
    "--source",
    action="append",
    default=[],
    metavar="FILE",
    help="index explicit local code for exact verified lookup; implies --adaptive",
)
parser.add_argument(
    "--shnf-cache",
    metavar="DIR",
    help="persistent Coder paired weights, without duplicate resident storage",
)
parser.add_argument(
    "--grouped",
    action="store_true",
    help="experimental Coder expert reuse on split tiles of four or more positions",
)
parser.add_argument(
    "--wmma-fp16",
    action="store_true",
    help="approximate Qwen3-8B Q4_1 prefill; may change tokens",
)
parser.add_argument(
    "--branch-mib",
    type=int,
    default=0,
    help="extra alternate-prefix KV budget, trusted single session only; implies prefix caching",
)
parser.add_argument(
    "--online",
    action="store_true",
    help="experimental tiled FP32 attention (different reduction order)",
)
args = parser.parse_args()
if args.branch_mib and args.wmma_fp16:
    parser.error("branch cache requires full precision activations")
if args.grouped and (args.shnf_pairs or args.shnf_cache):
    parser.error("grouping requires split weights")
if args.shnf_pairs and args.shnf_cache:
    parser.error("choose one SHNF mode")
if not args.serve and not args.prompt:
    parser.error("provide a prompt or --serve PORT")
if args.serve is not None and not 1 <= args.serve <= 65535:
    parser.error("port must be 1..65535")
if not 1 <= args.ctx <= 16384:
    parser.error("context must be 1..16384")
if not 0 <= args.branch_mib <= 4096:
    parser.error("alternate cache must be 0..4096 MiB")
if not Path(args.model).is_file():
    parser.error("model must be a local GGUF file")
if not (Path(__file__).resolve().parents[1] / "runtime/lib/libsin.so").is_file():
    parser.error("run ./scripts/setup.sh gpu first")
from .engine import Engine

try:
    e = Engine(args.model, args.ctx, args.retune, shnf_cache=args.shnf_cache)
except (ValueError, OSError) as err:
    parser.error(str(err))
try:
    if args.online:
        e.online()
    if args.wmma_fp16:
        e.wmma()
        print("WMMA: approximate FP16 prefill; greedy IDs may differ", file=sys.stderr)
    if args.grouped:
        print(f"grouped: {e.grouped()} eligible layers", file=sys.stderr)
    if args.shnf_pairs:
        e.native_pairs()
    e.accelerate(
        args.prefix_cache,
        args.draft,
        args.draft_width,
        adaptive=args.adaptive,
        predictive=args.predictive,
        branch_mib=args.branch_mib,
        sources=args.source,
    )
    if args.serve:
        from .api import serve

        serve(e, args.serve)
    else:
        ids = e.bpe.encode(args.prompt)
        tokens = list(e.generate(ids, args.n))
        data = b"".join(e.bpe.decode(t) for t in tokens if t not in e.bpe.end)
        print(data.decode("utf8", "replace"))
        print(json.dumps(dict(e.metrics, ids=tokens)), file=sys.stderr)
except (ValueError, OSError) as err:
    parser.error(str(err))
finally:
    e.close()
