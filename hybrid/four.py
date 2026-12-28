"""Experimental native Qwen4-35B-A3B stock text inference; greedy with optional NextN."""

import argparse
import ctypes as C
import json
from pathlib import Path

from forge.io import mapping, model_open
from forge.wave import bind_weight

from .pipeline import (
    ATTN,
    BPE,
    COMMON,
    LAST_PROMPT_WINNER,
    LIB,
    NEXT,
    REC,
    Pipeline,
    Weight,
    bulk_library,
    check_recall_library,
    score_flags,
    validate_recall,
)
from .ple4 import PLE
from .qwen4 import FORMATS, directory, read_part, require
from .resident import I, P, Resident
from .upload import upload


class Four(Resident):
    generate = Pipeline.generate
    stream = Pipeline.stream
    binary = "four.so"
    context = 2048
    snapshot = None
    cached = None
    draft_vocab = 248320
    draft_recall = False
    min_gap = 0.0

    def __init__(
        self,
        first,
        second,
        sidecar=None,
        *,
        context=2048,
        wide=False,
        span=False,
        quad=False,
    ):
        require(1 <= context <= 16384, "context must be 1..16384")
        self.context = context
        self.quad = quad
        self.span = span
        self.wide = wide or span or quad
        self.sparse = context > 2048 or self.wide
        self.binary = "four-long.so" if self.sparse else "four.so"
        if self.sparse:
            for path in (first, sidecar):
                if path:
                    with model_open(path) as f:
                        meta = directory(
                            f, allow_split=True, types_by_id=FORMATS, qwen4_qsa=True
                        )[0]
                    require(
                        meta.get("qwen4exp.attention.compress_ratios")
                        == tuple(4 if i % 4 == 3 or i == 40 else 0 for i in range(41))
                        and meta.get("qwen4exp.rope.dimension_sections")
                        == (11, 11, 10, 0)
                        and meta.get("qwen4exp.rope.freq_base") == 1e7,
                        "unsupported QSA geometry",
                    )
        self.history = []
        self.sidecar = sidecar
        if sidecar:
            read_part(sidecar, 2)
        self.second = second
        read_part(first, 0)
        read_part(second, 1)
        self.raw = {}
        with model_open(first) as f:
            self.wave32 = getattr(f, "wave32", None)
            if self.wave32 and not self.sparse:
                self.binary = "four-wave.so"
            meta, self.shapes, _ = directory(
                f, self.raw, allow_split=True, types_by_id=FORMATS, tokenizer=True
            )
            self.bpe = BPE(meta)
            align = meta.get("general.alignment", 32)
            self.start = (f.tell() + align - 1) // align * align
            self.data = mapping(f)

    def bind(self):
        def weight(name, draft=False):
            if name is None:
                return Weight()
            key = name if name.endswith(("ssm_a", "ssm_dt.bias")) else name + ".weight"
            shape = self.shapes[key]
            separate = self.sidecar and (draft or key.startswith("blk.40."))
            kind, offset = (self.draft_raw if separate else self.raw)[key]
            base = self.draft_base if separate else self.weights + self.start
            _, block, size = FORMATS[kind]
            kind, physical, stride = bind_weight(
                key,
                kind,
                self.start + offset if not separate else self.draft_start + offset,
                shape,
                shape[0] // block * size,
                self.draft_wave if separate else self.wave32,
            )
            return Weight(
                base + physical - (self.draft_start if separate else self.start),
                kind,
                shape[0],
                shape[1] if len(shape) > 1 else 1,
                stride,
            )

        names = [
            "token_embd",
            "output",
            "output_hc_norm",
            "output_hc_down",
            "output_hc_up",
        ]
        names += [
            "blk.1.ple_" + x
            for x in ("key", "value", "norm_query", "norm_key", "norm_conv", "conv1d")
        ]
        for i in range(41):
            keys = [None, None] + COMMON[2:]
            if i % 4 == 3 or i == 40:
                keys += ATTN + [None] * len(REC)
            else:
                keys += (
                    [None] * len(ATTN)
                    + ["attn_qkv_gate", None, None, "ssm_beta_alpha"]
                    + REC[4:]
                )
            keys += [*NEXT[:3], None] if i == 40 else [None] * len(NEXT)
            for side in ("attn", "ffn"):
                keys += ["hc_" + side + "_" + x for x in ("norm", "down_inject", "up")]
            names.extend("blk." + str(i) + "." + x if x else None for x in keys)
        names += ["blk.40.nextn.hc_head_" + x for x in ("norm", "down", "up")]
        index = []
        if self.sparse:
            for i in (*range(3, 40, 4), 40):
                index.extend(
                    weight(f"blk.{i}.indexer.{k}")
                    for k in ("q_proj", "k_proj", "q_norm", "k_norm")
                )
        return (Weight * (len(names) + 2 + len(index)))(
            *(weight(n) for n in names),
            weight("token_embd", True),
            weight("output", True),
            *index,
        )

    def __enter__(self):
        super().__enter__()
        try:
            self.ple = PLE(self.second)
            self.stack.callback(self.ple.close)
            binary = bulk_library(
                self.binary, self.wide, self.wave32, self.span, self.quad
            )
            self.ops = g = C.CDLL(str(Path(LIB).with_name(binary)))
            if self.wave32:
                require(
                    hasattr(g, "pipeline_wave32"),
                    "rebuild with make wave32 or make four-long",
                )
            g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
            g.pipeline_reset.argtypes = [P]
            g.four_step.argtypes = [
                P,
                P,
                I,
                I,
                C.POINTER(I),
                C.c_char_p,
                I,
                I,
                I,
                I,
                C.POINTER(I),
            ]
            if self.sidecar:
                with model_open(self.sidecar) as src:
                    self.draft_raw = {}
                    meta, _, _ = directory(src, self.draft_raw)
                    align = meta.get("general.alignment", 32)
                    start = (src.tell() + align - 1) // align * align
                    self.draft_start = start
                    self.draft_wave = getattr(src, "wave32", None)
                    require(
                        bool(self.draft_wave) == bool(self.wave32),
                        "mismatched wave32 predictor",
                    )
                    with mapping(src) as data:
                        ptr = self.alloc(len(data))
                        self.draft_base = ptr + start
                        upload(self.gpu, ptr, data)
            self.plan = self.bind()
            require(C.sizeof(self.plan) == g.four_model_bytes(), "rebuild four")
            if self.quad:
                require(
                    hasattr(g, "pipeline_quad") and g.pipeline_quad() == 1,
                    "rebuild make quad",
                )
            self.prompt_rows = g.pipeline_prompt_rows()
            require(
                not self.wide or self.prompt_rows == (512 if self.span else 128),
                "rebuild wide prefill library",
            )
            self.mem = self.alloc(g.four_bytes())
            return self
        except BaseException:
            self.stack.close()
            raise

    def enable_prefix_cache(self):
        require(not self.draft_recall, "prefix caching conflicts with draft recall")
        if self.snapshot is None:
            require(
                hasattr(self.ops, "four_checkpoint"), "rebuild four for prefix caching"
            )
            self.ops.four_snapshot_bytes.restype = C.c_size_t
            self.ops.four_checkpoint.argtypes = [P, P, I, I, I]
            self.snapshot = self.alloc(self.ops.four_snapshot_bytes())

    def checkpoint(self, pos, bank, restore):
        require(
            self.ops.four_checkpoint(self.mem, self.snapshot, pos, bank, int(restore))
            == 0,
            "Qwen4 prefix transfer failed",
        )

    def forward(self, pos, tokens, bank, predict=False, score=True):
        n = len(tokens)
        raw = None
        require(
            1 <= n <= self.prompt_rows
            and 0 <= pos <= self.context - n
            and all(type(t) is int and 0 <= t < 248320 for t in tokens),
            "invalid tokens",
        )
        if not predict:
            require(0 <= pos <= len(self.history), "invalid history")
            self.history[pos:] = tokens
            raw = b"".join(
                self.ple.gather(self.history[max(0, i - 2) : i + 1])
                for i in range(pos, pos + n)
            )
            require(len(raw) == 1152 * n, "invalid PLE rows")
        scores = (I * max(16, n))()
        rc = self.ops.four_step(
            self.mem,
            self.plan,
            pos,
            n,
            (I * n)(*tokens),
            raw,
            bank,
            predict,
            score_flags(self, predict, score),
            self.draft_vocab,
            scores,
        )
        require(rc == 0, f"four_step failed {rc}")
        if predict and score:
            self.gap = C.c_float.from_buffer(scores, C.sizeof(I)).value
        if score == LAST_PROMPT_WINNER:
            return [scores[n - 1]]
        return list(scores[: 1 if predict else n]) if score else []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("prompt", nargs="?")
    p.add_argument(
        "--serve", type=int, metavar="PORT", help="loopback text/chat; tools disabled"
    )
    p.add_argument("-n", type=int, default=16)
    p.add_argument(
        "--ctx",
        type=int,
        default=2048,
        help="1..16384; above 2048 requires experimental make four-long",
    )
    p.add_argument(
        "--early-text",
        action="store_true",
        help="serve first verified ID before final draft preparation",
    )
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
        "--prefix-cache",
        action="store_true",
        help="serve one exact reusable Qwen4 prefix",
    )
    p.add_argument("--sidecar")
    p.add_argument(
        "--tile",
        type=int,
        default=16,
        choices=[1, 2, 3, 4, 8, 16, 32, 64, 128, 256, 512],
    )
    p.add_argument("--width", type=int, choices=range(1, 6), default=3)
    p.add_argument("--draft-vocab", type=int, default=None)
    p.add_argument("--min-gap", type=float, default=0.0)
    p.add_argument(
        "--quad",
        action="store_true",
        help="exact shared-output prefill; make quad and --tile 32, 64 or 128",
    )
    args = p.parse_args()
    if args.quad and args.tile not in (32, 64, 128):
        p.error("--quad requires --tile 32, 64 or 128")
    validate_recall(p, args)
    if args.draft_tail and not args.mtp:
        p.error("--draft-tail requires --mtp")
    if not 256 <= args.draft_vocab <= 248320 or not 0 <= args.min_gap <= 100:
        p.error("invalid draft settings")
    if (args.serve is None) == (args.prompt is None) or (
        args.serve is not None and not 1 <= args.serve <= 65535
    ):
        p.error("provide a prompt or --serve PORT")
    if not 1 <= args.ctx <= 16384 or not 1 <= args.n <= 16384:
        p.error("context and output count must be 1..16384")
    with model_open(args.first) as f:
        target = (
            "four-long"
            if args.ctx > 2048
            else "four-wave"
            if getattr(f, "wave32", None)
            else "four"
        )
    if args.tile <= 16 and not Path(LIB).with_name(target + ".so").is_file():
        p.error("run make " + ("wave32" if target == "four-wave" else target))
    if args.prefix_cache and args.serve is None:
        p.error("--prefix-cache requires --serve")
    if args.early_text and args.serve is None:
        p.error("--early-text requires --serve")
    if args.sidecar and not args.mtp:
        p.error("--sidecar requires --mtp")
    with Four(
        args.first,
        args.second,
        args.sidecar,
        context=args.ctx,
        wide=args.tile > 16,
        span=args.tile > 128,
        quad=args.quad,
    ) as e:
        e.early_text = args.tile > 16 or args.early_text
        e.draft_tail = args.draft_tail
        if args.draft_tail and not hasattr(e.ops, "pipeline_tail_bit"):
            p.error("rebuild the hybrid library for --draft-tail")
        if args.draft_recall:
            check_recall_library(e)
        e.draft_recall = args.draft_recall
        e.draft_vocab = args.draft_vocab
        e.min_gap = args.min_gap
        if args.serve is not None:
            from .serve import serve

            if args.prefix_cache:
                e.enable_prefix_cache()

            return serve(
                e,
                e.bpe,
                args.first,
                e.context,
                args.serve,
                args.width if args.mtp else 0,
                args.tile,
            )
        result = e.generate(
            e.bpe.encode(args.prompt),
            args.n,
            e.bpe.end,
            "mtp" if args.mtp else "serial",
            tile=args.tile,
            width=args.width,
        )
        result["text"] = b"".join(
            e.bpe.decode(t) for t in result["ids"] if t not in e.bpe.end
        ).decode(errors="replace")
        print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (OSError, ValueError) as error:
        raise SystemExit(f"sin four: {error}") from None
