"""Resident gfx1151 Qwen3.6-35B-A3B XL and Qwen3.8-27B engine. Single sequence, greedy only."""

import argparse
import ctypes as C
import json
import time
from pathlib import Path

from forge.io import model_open
from forge.wave import bind_weight
from qwen.gguf import BPE

from .decode import LIB
from .inspect_model import directory, require
from .resident import I, P, Resident

BANKS = 6
LAST_PROMPT_WINNER = 3  # score mode for early emission


def validate_recall(parser, args):
    if args.draft_vocab is None:
        args.draft_vocab = 8192 if args.draft_recall else 248320
    if args.draft_recall and (
        not args.mtp
        or not 256 <= args.draft_vocab <= 65536
        or getattr(args, "prefix_cache", False)
    ):
        parser.error(
            "--draft-recall requires --mtp, a draft prefix of 256..65536 and no prefix cache"
        )


def check_recall_library(engine):
    require(
        hasattr(engine.ops, "pipeline_recall_slots")
        and engine.ops.pipeline_recall_slots() == 4096,
        "rebuild the hybrid library for --draft-recall",
    )


def score_flags(engine, predict, score):
    tail = 8 if predict and getattr(engine, "draft_tail", False) else 0
    if not score:
        return tail
    value = 2 if predict and engine.min_gap > 0 else int(score)
    return tail | value | (4 if engine.draft_recall else 0)


class Weight(C.Structure):
    _fields_ = [("ptr", P), ("kind", I), ("cols", I), ("rows", I), ("stride", I)]


COMMON = [
    "attn_norm",
    "post_attention_norm",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
]
ATTN = ["attn_q", "attn_k", "attn_v", "attn_q_norm", "attn_k_norm", "attn_output"]
REC = [
    "attn_qkv",
    "attn_gate",
    "ssm_alpha",
    "ssm_beta",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_conv1d",
    "ssm_norm",
    "ssm_out",
]
NEXT = ["nextn.enorm", "nextn.hnorm", "nextn.eh_proj", "nextn.shared_head_norm"]


def bulk_library(binary, wide, wave, span=False, quad=False):
    require(not quad or (wide and not span), "quad requires a 32-128 row tile")
    require(not span or wide, "span requires wide prefill")
    if not wide:
        return binary
    require(not wave, "wide prefill requires GGUF or execution-page-v1")
    if binary in ("pipeline-long.so", "pipeline27-long.so") and quad:
        name = binary.replace(".so", "-quad.so")
        require(Path(LIB).with_name(name).is_file(), "run make quad-long")
        return name
    names = {
        "pipeline.so": "pipeline-bulk.so",
        "pipeline27.so": "pipeline27-bulk.so",
        "pipeline27-twin.so": "pipeline27-bulk.so",
        "four.so": "four-bulk.so",
        "four-long.so": "four-bulk.so",
    }
    require(
        binary in names, "wide prefill supports Qwen3.6/3.8 to 4096 or Qwen4 to 16384"
    )
    if span:
        require(
            binary in ("pipeline.so", "four-long.so"),
            "tiles above 128 require Qwen3.6 or Qwen4",
        )
        name = names[binary].replace("-bulk.so", "-span.so")
        require(Path(LIB).with_name(name).is_file(), "run make span")
        return name
    name = names[binary]
    if quad:
        name = name.replace("-bulk.so", "-quad.so")
    require(
        Path(LIB).with_name(name).is_file(),
        "run make quad" if quad else "run make bulk",
    )
    return name


class Pipeline(Resident):
    wide = False
    span = False
    quad = False
    draft_recall = False
    context = 4096
    binary = "pipeline.so"
    fixtures = "greedy.jsonl"

    def __enter__(self):
        super().__enter__()
        try:
            binary = bulk_library(
                self.binary, self.wide, self.wave32, self.span, self.quad
            )
            if self.wave32 and self.info["architecture"] == "qwen35moe":
                require(binary == "pipeline.so", "Wave32 MoE needs short context")
                binary = "pipeline-wave.so"
                require(Path(LIB).with_name(binary).exists(), "run make wave32")
            g = self.ops = C.CDLL(str(Path(LIB).with_name(binary)))
            if binary == "pipeline-wave.so":
                require(hasattr(g, "pipeline_wave32"), "rebuild with make wave32")
            for name in ("pipeline_bytes", "pipeline_model_bytes"):
                getattr(g, name).restype = C.c_size_t
            require(g.pipeline_context() == self.context, "rebuild with make pipeline")
            if self.quad:
                require(
                    hasattr(g, "pipeline_quad") and g.pipeline_quad() == 1,
                    "rebuild make quad",
                )
            self.prompt_rows = (
                g.pipeline_prompt_rows() if hasattr(g, "pipeline_prompt_rows") else 0
            )
            require(
                not self.wide or self.prompt_rows == (512 if self.span else 128),
                "rebuild wide prefill library",
            )
            g.pipeline_reset.argtypes = [P]
            g.pipeline_run_v2.argtypes = [
                P,
                P,
                I,
                I,
                C.POINTER(I),
                I,
                I,
                I,
                I,
                C.POINTER(I),
            ]
            g.pipeline_snapshot_bytes.restype = C.c_size_t
            g.pipeline_checkpoint.argtypes = [P, P, I, I, I]
            self.snapshot = None
            self.cached = None
            self.draft_vocab = 248320
            self.min_gap = 0.0
            self.mem = self.alloc(g.pipeline_bytes())

            def weight(name, kinds):
                t = self.tensors[name]
                require(t.kind in kinds, f"unsupported pipeline encoding: {name}")
                kind, offset, stride = bind_weight(
                    name, t.kind, t.offset, t.shape, t.stride, self.wave32
                )
                return Weight(
                    self.weights + offset,
                    kind,
                    t.shape[0],
                    t.shape[1] if len(t.shape) > 1 else 1,
                    stride,
                )

            fields = self.bind(weight)
            self.plan = (Weight * len(fields))(*fields)
            require(C.sizeof(self.plan) == g.pipeline_model_bytes(), "ABI mismatch")
            return self
        except BaseException:
            self.stack.close()
            raise

    def bind(self, weight):
        require(
            self.info["mtp"] == [40]
            and self.tensors["output.weight"].shape == (2048, 248320)
            and self.tensors["token_embd.weight"].shape == (2048, 248320),
            "requires XL with NextN",
        )
        fields = [
            weight("token_embd.weight", [8]),
            weight("output_norm.weight", [0]),
            weight("output.weight", [8]),
        ]
        for i in range(41):
            base = len(fields)
            attn = i % 4 == 3 or i == 40
            for names, active, kinds in [
                (
                    COMMON,
                    True,
                    [
                        (0,),
                        (0,),
                        (12, 13),
                        (12, 13),
                        (13, 14),
                        (8,),
                        (8,),
                        (8,),
                        (0, 30),
                        (0, 30),
                    ],
                ),
                (ATTN, attn, [(8,), (8,), (8,), (0,), (0,), (8,)]),
                (REC, not attn, [(8,), (8,)] + [(0,)] * 6 + [(8,)]),
                (NEXT, i == 40, [(0,), (0,), (8,), (0,)]),
            ]:
                for name, allowed in zip(names, kinds, strict=True):
                    suffix = "" if name in ("ssm_dt.bias", "ssm_a") else ".weight"
                    fields.append(
                        weight(f"blk.{i}.{name}{suffix}", allowed)
                        if active
                        else Weight()
                    )
            require(
                fields[base + 2].kind == fields[base + 3].kind,
                "gate/up types differ",
            )
        return fields

    def forward(self, pos, tokens, bank, predict=False, score=True):
        require(
            (
                len(tokens) in (1, 2, 3, 4, 5, 6, 8, 16)
                or 1 <= len(tokens) <= self.prompt_rows
            )
            and (score != LAST_PROMPT_WINNER or self.prompt_rows >= 16)
            and all(type(t) is int and 0 <= t < 248320 for t in tokens),
            "invalid token",
        )
        scores = (I * max(16, len(tokens)))()
        rc = self.ops.pipeline_run_v2(
            self.mem,
            self.plan,
            pos,
            len(tokens),
            (I * len(tokens))(*tokens),
            bank,
            predict,
            score_flags(self, predict, score),
            self.draft_vocab,
            scores,
        )
        require(rc == 0, f"pipeline failure {rc}")
        if predict and score:
            self.gap = C.c_float.from_buffer(scores, C.sizeof(I)).value
        if score:
            return list(
                scores[: 1 if predict or score == LAST_PROMPT_WINNER else len(tokens)]
            )
        return []

    def enable_prefix_cache(self):
        if self.snapshot is None:
            self.snapshot = self.alloc(self.ops.pipeline_snapshot_bytes())

    def enable_forgelink(self):
        require(self.snapshot, "FORGELINK requires prefix cache")
        if not getattr(self, "root_snapshot", None):
            self.root_snapshot = self.alloc(self.ops.pipeline_snapshot_bytes())

    def checkpoint(self, pos, bank, restore, *, root=False):
        require(
            self.ops.pipeline_checkpoint(
                self.mem,
                self.root_snapshot if root else self.snapshot,
                pos,
                bank,
                int(restore),
            )
            == 0,
            "prefix transfer failed",
        )

    def generate(self, *args, **kwargs):
        # Drain the same token stream used by HTTP, retaining the final metrics.
        stream = self.stream(*args, **kwargs)
        while True:
            try:
                next(stream)
            except StopIteration as done:
                return done.value

    def stream(
        self,
        ids,
        count,
        stop,
        mode="serial",
        paired_prompt=True,
        *,
        width=1,
        tile=2,
        prefix_boundary=None,
        layered=False,
    ):
        # Standard libraries use six banks. Never infer rollback capacity
        # from the prompt tile size: prompt rows can overwrite old states.
        banks = getattr(self, "verification_banks", BANKS)
        ramp = getattr(self, "draft_ramp", 0)
        if banks != BANKS or ramp:
            require(
                banks == 16
                and hasattr(self.ops, "pipeline_banks")
                and self.ops.pipeline_banks() == banks
                and type(ramp) is int
                and 0 <= ramp < banks,
                "elastic verification requires the 16-bank build",
            )
        require(
            ids
            and (
                tile in (1, 2, 3, 4, 8, 16)
                or (
                    tile in (32, 64, 128, 256, 512)
                    and tile <= getattr(self, "prompt_rows", 0)
                    and getattr(self, "early_text", False)
                )
            )
            and 1 <= width < banks
            and 1 <= count <= self.context + 1 - len(ids)
            and mode in ("serial", "mtp", "perturb"),
            "invalid sequence",
        )
        if mode != "serial" and getattr(self, "draft_tail", False):
            require(
                hasattr(self.ops, "pipeline_tail_bit")
                and self.ops.pipeline_tail_bit() == 8,
                "rebuild the hybrid library for --draft-tail",
            )
        if getattr(self, "draft_recall", False):
            require(
                self.snapshot is None and 256 <= self.draft_vocab <= 65536,
                "recall needs a bounded draft prefix and no prefix cache",
            )
            check_recall_library(self)
        start = time.perf_counter()
        ids = list(ids)
        pos = bank = hits = trials = 0
        # The predictor KV at t depends on the *successor* token t+1. Include
        # this boundary token in the key, but consume it again to get logits.
        predictor = mode != "serial" and count > 1
        early = getattr(self, "early_text", False)
        # FORGELINK: keep a stable repository prefix, rather than including
        # the mutable task in the last-tile snapshot. The successor token is
        # still part of both keys. The optional shallow checkpoint and the
        # latest tile must be ancestors on the SAME live KV branch.
        if layered:
            require(
                prefix_boundary is not None and getattr(self, "root_snapshot", None),
                "layered reuse requires FORGELINK and a boundary",
            )
        if prefix_boundary is not None:
            require(
                self.snapshot
                and early
                and paired_prompt
                and tile >= 16
                and type(prefix_boundary) is int
                and 16 <= prefix_boundary < len(ids)
                and prefix_boundary % 16 == 0,
                "invalid prefix boundary",
            )
        prior, self.cached = self.cached, None
        root, self.root_cached = getattr(self, "root_cached", None), None
        anchor = None

        def matches(key):
            return key and predictor == key[0] and ids[: len(key[1])] == key[1]

        if layered:
            if not matches(root) or len(root[1]) != prefix_boundary + 1:
                # Rebuild both levels. Never mix unrelated KV branches.
                root = prior = None
        else:
            root = None
            if (
                prior
                and prefix_boundary is not None
                and len(prior[1]) != prefix_boundary + 1
            ):
                prior = None
        if matches(prior):
            pos = len(prior[1]) - 1
            self.checkpoint(pos, 0, True)
            anchor = prior
        elif root:
            pos = prefix_boundary
            self.checkpoint(pos, 0, True, root=True)
        else:
            require(self.ops.pipeline_reset(self.mem) == 0, "reset failed")
        reused = pos
        while pos < len(ids):
            span = min(len(ids) - pos, tile if paired_prompt else 1)
            if span > 4 and not early:
                span = 16 if span == 16 else (8 if span >= 8 else 4)
            # Do not sacrifice the last reusable 16-row boundary for a
            # bigger prefix tile. No extra split without a snapshot.
            if prefix_boundary is not None and pos < prefix_boundary:
                span = min(span, prefix_boundary - pos)
            elif (
                (layered or prefix_boundary is None)
                and self.snapshot
                and tile > 16
                and span > 16
                and pos + span == len(ids)
            ):
                span = ((span - 1) // 16) * 16
            chunk = ids[pos : pos + span]
            end = pos + len(chunk)
            last = end == len(ids)
            if layered and pos == prefix_boundary and root is None:
                self.checkpoint(pos, bank, False, root=True)
                root = (predictor, ids[: pos + 1])
            save = (
                last if prefix_boundary is None or layered else pos == prefix_boundary
            )
            if save and self.snapshot and pos >= 3 and pos > reused:
                self.checkpoint(pos, bank, False)
                anchor = (predictor, ids[: pos + 1])
            # A text server needs only the last prompt winner. Preserve
            # every hidden row until the predictor consumes its successors.
            pred = self.forward(
                pos, chunk, bank, score=LAST_PROMPT_WINNER if last and early else last
            )
            if last:
                out = [pred[-1]]
                if early:
                    first = time.perf_counter()
                    yield out[0]
            if predictor:
                successors = ids[pos + 1 : end + 1] + (out if last else [])
                guess = self.forward(pos, successors, bank, True, last)
            bank = (bank + len(chunk) - 1) % banks
            pos = end
        if not early:
            first = time.perf_counter()
            yield out[0]
        cap = width
        checks = extended = streak = 0
        while len(out) < count and out[-1] not in stop:
            limit = min(cap, count - len(out) - 1) if mode != "serial" else 0
            chunk = [out[-1]]
            if limit:
                chunk.append(guess[0] if mode == "mtp" else (guess[0] + 1) % 2048)
                while (
                    len(chunk) <= limit
                    and chunk[-1] not in stop
                    and self.gap >= self.min_gap
                ):
                    chunk.extend(
                        self.forward(pos + len(chunk) - 2, [chunk[-1]], bank, 2)
                    )
            trials += len(chunk) - 1
            answer = self.forward(pos, chunk, bank)
            keep = 1
            for draft, actual in zip(chunk[1:], answer):
                if draft != actual or actual in stop:
                    break
                keep += 1
            if banks != BANKS:
                checks += 1
                extended += len(chunk) > width + 1
                # A gap stop, rejection, or short verification resets the
                # ceiling. Never skip a target check to grow the draft.
                if ramp and mode == "mtp" and keep == len(chunk) == cap + 1:
                    streak += 1
                    if streak >= 3:
                        cap = min(banks - 1, cap + ramp)
                else:
                    streak = 0
                    cap = width
            hits += keep - 1
            out.extend(answer[:keep])
            yield from answer[:keep]
            bank = (bank + keep - 1) % banks
            if limit and len(out) + 1 < count and out[-1] not in stop:
                guess = self.forward(pos, answer[:keep], bank, True)
            pos += keep
        now = time.perf_counter()
        require(pos == len(ids) + len(out) - 1, "cursor drift")
        # Publish only on generator exhaustion. A closed or failed stream
        # invalidates reuse even when its last yielded token was correct.
        self.cached = anchor
        self.root_cached = root
        return {
            "reused": reused,
            "ids": out,
            "mode": mode,
            "min_gap": self.min_gap,
            "draft_vocab": self.draft_vocab if mode != "serial" else None,
            "width": width if mode != "serial" else 0,
            "tile": tile if paired_prompt else 1,
            **(
                {"recall_slots": 4096}
                if predictor and getattr(self, "draft_recall", False)
                else {}
            ),
            **(
                {"checks": checks, "extended": extended, "ramp": ramp}
                if banks != BANKS
                else {}
            ),
            "hits": hits,
            "trials": trials,
            "prefill_ms": (first - start) * 1000,
            "wall_ms": (now - start) * 1000,
            "decode_tps": (len(out) - 1) / max(now - first, 1e-9),
        }


class Pipeline27(Pipeline):
    """Dense Qwen3.8 with independent weight validation, shared GPU controller."""

    binary = "pipeline27.so"
    fixtures = "greedy27.jsonl"

    def __init__(self, path, library=None):
        from .dense27 import Dense27

        model = Dense27(path)
        self.wave32 = model.wave32
        self.data = model.data
        self.info = model.info
        self.tensors = model.tensors
        self.eps = model.eps

    def bind(self, weight):
        # Dense27 validates all 866 names, dimensions and mixed-quant assignments.
        def get(name):
            return weight(name, (0, 8, 12, 13, 14))

        fields = [
            get(name + ".weight") for name in ("token_embd", "output_norm", "output")
        ]
        for i in range(65):
            attn = i % 4 == 3 or i == 64
            for names, active in (
                (
                    [
                        "attn_norm",
                        "post_attention_norm",
                        "ffn_gate",
                        "ffn_up",
                        "ffn_down",
                    ],
                    True,
                ),
                (ATTN, attn),
                (REC, not attn),
                (NEXT, i == 64),
            ):
                for name in names:
                    suffix = "" if name in ("ssm_dt.bias", "ssm_a") else ".weight"
                    fields.append(
                        get(f"blk.{i}.{name}{suffix}") if active else Weight()
                    )
        return fields


class Twin27(Pipeline27):
    binary = "pipeline27-twin.so"


class Long35(Pipeline):
    context = 16384
    binary = "pipeline-long.so"


class Long27(Pipeline27):
    context = 16384
    binary = "pipeline27-long.so"


def pipeline_type(meta, ctx=4096, *, twin=False):
    dense = meta.get("general.architecture") == "qwen35"
    if twin:
        require(
            dense and ctx <= 4096,
            "--twin requires the dense 27B model and at most 4096 positions",
        )
        return Twin27
    if ctx > 4096:
        return Long27 if dense else Long35
    return Pipeline27 if dense else Pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt", nargs="?")
    p.add_argument("-n", type=int, default=7)
    p.add_argument("--mtp", action="store_true")
    p.add_argument(
        "--draft-tail",
        action="store_true",
        help="experimental: only update K/V for discarded NextN rows",
    )
    p.add_argument(
        "--draft-recall",
        action="store_true",
        help="supplement a draft prefix (default 8192) with 4096 recent target candidates",
    )
    p.add_argument(
        "--twin",
        action="store_true",
        help="experimental paired-output K-quant kernels, dense 27B only",
    )
    p.add_argument(
        "--width",
        type=int,
        choices=range(1, BANKS),
        default=1,
        help="number of speculative tokens with --mtp",
    )
    p.add_argument(
        "--tile",
        type=int,
        choices=(1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512),
        default=2,
        help="prompt rows per target pass (32-128: make bulk; 256/512 MoE: make span)",
    )
    p.add_argument(
        "--draft-vocab",
        type=int,
        default=None,
        help="restrict proposal IDs only; full target always scores 248320",
    )
    p.add_argument(
        "--min-gap",
        type=float,
        default=0.0,
        help="stop extending a draft below this top-two logit gap",
    )
    p.add_argument(
        "--early-text",
        action="store_true",
        help="use all 1-16 row prompt tiles and yield the first verified token before draft preparation",
    )
    p.add_argument("--ctx", type=int, default=4096, help="server context limit")
    p.add_argument("--serve", type=int, metavar="PORT", help="loopback text/chat API")
    p.add_argument(
        "--tools",
        action="store_true",
        help="opt in to hybrid tool-call parsing for trusted local clients",
    )
    p.add_argument(
        "--prefix-cache",
        action="store_true",
        help="reuse one prompt checkpoint within a trusted local server",
    )
    p.add_argument(
        "--quad",
        action="store_true",
        help="exact shared-output prefill; make quad and --tile 32, 64 or 128",
    )
    p.add_argument(
        "--forgelink",
        action="store_true",
        help="allocate a second hybrid chat prefix checkpoint",
    )
    args = p.parse_args()
    if args.forgelink and (
        not args.prefix_cache
        or args.tile < 16
        or not (args.early_text or args.tile > 16)
    ):
        p.error("--forgelink requires --prefix-cache and early tiles >=16")
    if args.quad and args.tile not in (32, 64, 128):
        p.error("--quad requires --tile 32, 64 or 128")
    validate_recall(p, args)
    if args.draft_tail and not args.mtp:
        p.error("--draft-tail requires --mtp")
    if args.n <= 0:
        p.error("output count must be positive")
    if args.early_text and args.serve is None:
        p.error("--early-text requires --serve")
    if args.prefix_cache and args.serve is None:
        p.error("--prefix-cache requires --serve")
    if args.tools and args.serve is None:
        p.error("--tools requires --serve")
    if not 1 <= args.ctx <= 16384:
        p.error("context must be 1..16384")
    if args.serve is not None and (
        args.prompt is not None or not 1 <= args.serve <= 65535
    ):
        p.error("use --serve PORT without a prompt")
    if not 0 <= args.min_gap <= 100:
        p.error("--min-gap must be 0..100")
    if not 256 <= args.draft_vocab <= 248320:
        p.error("--draft-vocab must be 256..248320")
    with model_open(args.model) as f:
        metadata = directory(f, tokenizer=True)[0]
        bpe = BPE(metadata)
    if args.prompt is not None:
        ids = bpe.encode(args.prompt)
        if not ids or len(ids) + args.n > args.ctx + 1:
            p.error("empty prompt or context exceeded")
    kind = pipeline_type(metadata, args.ctx, twin=args.twin)
    if args.tile <= 16 and not Path(LIB).with_name(kind.binary).exists():
        p.error(f"run make {kind.binary[:-3]}")
    model = kind(args.model, LIB)
    model.wide = args.tile > 16
    model.span = args.tile > 128
    model.quad = args.quad
    with model as engine:
        engine.early_text = model.wide or args.early_text
        engine.draft_tail = args.draft_tail
        if args.draft_tail and not hasattr(engine.ops, "pipeline_tail_bit"):
            p.error("rebuild the hybrid library for --draft-tail")
        if args.draft_recall:
            check_recall_library(engine)
        engine.draft_recall = args.draft_recall
        engine.draft_vocab = args.draft_vocab
        engine.min_gap = args.min_gap
        if args.serve is not None:
            from .serve import serve

            if args.early_text and engine.prompt_rows < 16:
                p.error("rebuild the pipeline library for --early-text")
            if args.prefix_cache:
                engine.enable_prefix_cache()
                if args.forgelink:
                    engine.enable_forgelink()

            return serve(
                engine,
                bpe,
                args.model,
                args.ctx,
                args.serve,
                args.width if args.mtp else 0,
                args.tile,
                tools=args.tools,
            )
        if args.prompt is not None:
            result = engine.generate(
                ids,
                args.n,
                bpe.end,
                "mtp" if args.mtp else "serial",
                width=args.width,
                tile=args.tile,
            )
            result["text"] = b"".join(
                bpe.decode(t) for t in result["ids"] if t not in bpe.end
            ).decode(errors="replace")
            print(json.dumps(result))
            return
        errors = 0
        for line in Path(__file__).with_name(engine.fixtures).read_text().splitlines():
            text, ids, expected, _ = json.loads(line)
            require(ids == bpe.encode(text), "tokenizer drift")
            for mode, paired in [
                ("serial", False),
                ("serial", True),
                ("mtp", True),
                ("perturb", True),
            ]:
                result = engine.generate(
                    ids,
                    len(expected),
                    bpe.end,
                    mode,
                    paired,
                    width=args.width,
                    tile=args.tile,
                )
                result.update(paired=paired, match=result["ids"] == expected)
                print(json.dumps(result), flush=True)
                errors += not result["match"]
                if mode == "perturb":
                    require(result["hits"] == 0, "perturbation accidentally accepted")
        require(not errors, f"{errors} mismatches")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError) as error:
        raise SystemExit(f"sin pipeline: {error}") from None
