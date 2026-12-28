"""Resident gfx1151 Qwen3.6-35B-A3B XL engine. Single sequence, greedy only."""

import argparse
import ctypes as C
import json
import time
from pathlib import Path

from qwen.gguf import BPE

from .decode import LIB
from .inspect_model import directory, require
from .resident import I, P, Resident

BANKS = 6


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


class Pipeline(Resident):
    def __enter__(self):
        super().__enter__()
        try:
            g = self.ops = C.CDLL(str(Path(LIB).with_name("pipeline.so")))
            for name in ("pipeline_bytes", "pipeline_model_bytes"):
                getattr(g, name).restype = C.c_size_t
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
            self.draft_vocab = 248320
            self.min_gap = 0.0
            self.mem = self.alloc(g.pipeline_bytes())

            def weight(name, kinds):
                t = self.tensors[name]
                require(t.kind in kinds, f"unsupported pipeline encoding: {name}")
                return Weight(
                    self.weights + t.offset,
                    t.kind,
                    t.shape[0],
                    t.shape[1] if len(t.shape) > 1 else 1,
                    t.stride,
                )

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
            self.plan = (Weight * len(fields))(*fields)
            require(C.sizeof(self.plan) == g.pipeline_model_bytes(), "ABI mismatch")
            return self
        except BaseException:
            self.stack.close()
            raise

    def forward(self, pos, tokens, bank, predict=False, score=True):
        require(
            len(tokens) in (1, 2, 3, 4, 5, 6, 8, 16)
            and all(type(t) is int and 0 <= t < 248320 for t in tokens),
            "invalid token",
        )
        scores = (I * 16)()
        rc = self.ops.pipeline_run_v2(
            self.mem,
            self.plan,
            pos,
            len(tokens),
            (I * len(tokens))(*tokens),
            bank,
            predict,
            2 if predict and score and self.min_gap > 0 else int(bool(score)),
            self.draft_vocab,
            scores,
        )
        require(rc == 0, f"pipeline failure {rc}")
        if predict and score:
            self.gap = C.c_float.from_buffer(scores, C.sizeof(I)).value
        if score:
            return list(scores[: 1 if predict else len(tokens)])
        return []

    def generate(
        self, ids, count, stop, mode="serial", paired_prompt=True, *, width=1, tile=2
    ):
        require(
            ids
            and tile in (1, 2, 3, 4, 8, 16)
            and 1 <= width < BANKS
            and 1 <= count <= 257 - len(ids)
            and mode in ("serial", "mtp", "perturb"),
            "invalid sequence",
        )
        start = time.perf_counter()
        require(self.ops.pipeline_reset(self.mem) == 0, "reset failed")
        ids = list(ids)
        pos = bank = hits = trials = 0
        while pos < len(ids):
            span = min(len(ids) - pos, tile if paired_prompt else 1)
            if span > 4:
                span = 16 if span == 16 else (8 if span >= 8 else 4)
            chunk = ids[pos : pos + span]
            end = pos + len(chunk)
            last = end == len(ids)
            pred = self.forward(pos, chunk, bank, score=last)
            if last:
                out = [pred[-1]]
            if mode != "serial" and count > 1:
                successors = ids[pos + 1 : end + 1] + (out if last else [])
                guess = self.forward(pos, successors, bank, True, last)
            bank = (bank + len(chunk) - 1) % BANKS
            pos = end
        first = time.perf_counter()
        while len(out) < count and out[-1] not in stop:
            limit = min(width, count - len(out) - 1) if mode != "serial" else 0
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
            hits += keep - 1
            out.extend(answer[:keep])
            bank = (bank + keep - 1) % BANKS
            if limit and len(out) + 1 < count and out[-1] not in stop:
                guess = self.forward(pos, answer[:keep], bank, True)
            pos += keep
        now = time.perf_counter()
        require(pos == len(ids) + len(out) - 1, "cursor drift")
        return {
            "ids": out,
            "mode": mode,
            "min_gap": self.min_gap,
            "draft_vocab": self.draft_vocab if mode != "serial" else None,
            "width": width if mode != "serial" else 0,
            "tile": tile if paired_prompt else 1,
            "hits": hits,
            "trials": trials,
            "prefill_ms": (first - start) * 1000,
            "wall_ms": (now - start) * 1000,
            "decode_tps": (len(out) - 1) / max(now - first, 1e-9),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("prompt", nargs="?")
    p.add_argument("-n", type=int, default=7)
    p.add_argument("--mtp", action="store_true")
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
        choices=(1, 2, 3, 4, 8, 16),
        default=2,
        help="prompt rows per target pass",
    )
    p.add_argument(
        "--draft-vocab",
        type=int,
        default=248320,
        help="restrict proposal IDs only; full target always scores 248320",
    )
    p.add_argument(
        "--min-gap",
        type=float,
        default=0.0,
        help="stop extending a draft below this top-two logit gap",
    )
    args = p.parse_args()
    if not 0 <= args.min_gap <= 100:
        p.error("--min-gap must be 0..100")
    if not 256 <= args.draft_vocab <= 248320:
        p.error("--draft-vocab must be 256..248320")
    with open(args.model, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    with Pipeline(args.model, LIB) as engine:
        engine.draft_vocab = args.draft_vocab
        engine.min_gap = args.min_gap
        if args.prompt is not None:
            result = engine.generate(
                bpe.encode(args.prompt),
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
        for line in Path(__file__).with_name("greedy.jsonl").read_text().splitlines():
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
    main()
