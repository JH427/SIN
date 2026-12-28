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
            g.pipeline_run.argtypes = [P, P] + [I] * 7 + [C.POINTER(I)]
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
            len(tokens) in (1, 2)
            and all(type(t) is int and 0 <= t < 248320 for t in tokens),
            "invalid token",
        )
        scores = (I * 2)()
        rc = self.ops.pipeline_run(
            self.mem,
            self.plan,
            pos,
            len(tokens),
            tokens[0],
            tokens[-1],
            bank,
            predict,
            score,
            scores,
        )
        require(rc == 0, f"pipeline failure {rc}")
        if score:
            return list(scores[: 1 if predict else len(tokens)])
        return []

    def generate(self, ids, count, stop, mode="serial", paired_prompt=True):
        require(
            ids
            and 1 <= count <= 257 - len(ids)
            and mode in ("serial", "mtp", "perturb"),
            "invalid sequence",
        )
        start = time.perf_counter()
        require(self.ops.pipeline_reset(self.mem) == 0, "reset failed")
        ids = list(ids)
        pos = bank = hits = trials = 0
        while pos < len(ids):
            chunk = ids[pos : pos + (2 if paired_prompt else 1)]
            end = pos + len(chunk)
            last = end == len(ids)
            pred = self.forward(pos, chunk, bank, score=last)
            if last:
                out = [pred[-1]]
            if mode != "serial" and count > 1:
                successors = ids[pos + 1 : end + 1] + (out if last else [])
                guess = self.forward(pos, successors, bank, True, last)
            bank ^= len(chunk) - 1
            pos = end
        first = time.perf_counter()
        while len(out) < count and out[-1] not in stop:
            trial = mode != "serial" and len(out) + 1 < count
            chunk = [out[-1]]
            if trial:
                draft = guess[0] if mode == "mtp" else (guess[0] + 1) % 2048
                chunk.append(draft)
                trials += 1
            answer = self.forward(pos, chunk, bank)
            keep = 1 + int(trial and answer[0] == draft and answer[0] not in stop)
            hits += keep - 1
            out.extend(answer[:keep])
            bank ^= keep - 1
            if trial and len(out) + 1 < count and out[-1] not in stop:
                guess = self.forward(pos, answer[:keep], bank, True)
            pos += keep
        now = time.perf_counter()
        require(pos == len(ids) + len(out) - 1, "cursor drift")
        return {
            "ids": out,
            "mode": mode,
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
    args = p.parse_args()
    with open(args.model, "rb") as f:
        bpe = BPE(directory(f, tokenizer=True)[0])
    with Pipeline(args.model, LIB) as engine:
        if args.prompt is not None:
            result = engine.generate(
                bpe.encode(args.prompt),
                args.n,
                bpe.end,
                "mtp" if args.mtp else "serial",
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
                result = engine.generate(ids, len(expected), bpe.end, mode, paired)
                result.update(paired=paired, match=result["ids"] == expected)
                print(json.dumps(result), flush=True)
                errors += not result["match"]
                if mode == "perturb":
                    require(result["hits"] == 0, "perturbation accidentally accepted")
        require(not errors, f"{errors} mismatches")


if __name__ == "__main__":
    main()
