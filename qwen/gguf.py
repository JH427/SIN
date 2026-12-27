"""Little endian GGUF v3 reader for supported dense and expert Qwen3 models."""

import ctypes as C
import functools
import itertools
import math
import mmap
import struct

import regex


class Config(C.Structure):
    _fields_ = [
        (k, C.c_int)
        for k in ["d", "h", "kv", "f", "layers", "vocab", "ctx", "experts", "used"]
    ] + [("eps", C.c_float), ("base", C.c_float)]


class Tensor(C.Structure):
    _fields_ = [("p", C.c_void_p)] + [
        (k, C.c_int) for k in ["type", "cols", "rows", "experts", "threads"]
    ]

    def key(self):
        return f"{self.type}:{self.rows}x{self.cols}x{self.experts}"


BLOCKS = {0: (1, 4), 2: (32, 18), 3: (32, 20), 12: (256, 144), 14: (256, 210)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class GGUF:
    def __init__(self, file, context):
        self.data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
        d = self.data
        require(d.read(8) == b"GGUF\x03\0\0\0", "expected GGUF v3")
        nt, nk = self.num("Q"), self.num("Q")
        require(1 <= nt <= 1200 and 1 <= nk <= 1024, "GGUF counts")
        self.meta = m = {}
        for _ in range(nk):
            k = self.string(512)
            require(k not in m, "duplicate metadata")
            m[k] = self.val(self.num("I"))
        arch = m["general.architecture"]
        require(
            arch in ("qwen3", "qwen3moe"),
            "requires qwen3 or qwen3moe, not a hybrid architecture",
        )
        require(
            m["tokenizer.ggml.pre"] == "qwen2"
            and not m.get("tokenizer.ggml.add_bos_token"),
            "tokenizer",
        )
        require(
            not any(k.startswith(arch + ".rope.scaling.") for k in m),
            "unsupported rope scaling",
        )
        a = {k[len(arch) + 1 :]: v for k, v in m.items() if k.startswith(arch + ".")}
        require(
            a["attention.key_length"] == a["attention.value_length"] == 128,
            "requires head size 128",
        )
        moe = arch == "qwen3moe"
        require(
            not a.get("expert_shared_feed_forward_length"), "shared experts unsupported"
        )
        self.cfg = c = Config(
            a["embedding_length"],
            a["attention.head_count"],
            a["attention.head_count_kv"],
            a["expert_feed_forward_length" if moe else "feed_forward_length"],
            a["block_count"],
            len(m["tokenizer.ggml.tokens"]),
            context,
            a["expert_count"] if moe else 0,
            a["expert_used_count"] if moe else 1,
            a["attention.layer_norm_rms_epsilon"],
            a["rope.freq_base"],
        )
        require(
            1 <= context <= min(16384, a["context_length"])
            and 1 <= c.layers <= 80
            and 0 < c.eps < 1
            and 1 < c.base < 1e10
            and (not moe or c.experts > 0),
            "invalid model dimensions",
        )
        align = m.get("general.alignment", 32)
        require(align in (32, 64, 128, 256), "alignment")
        raw, regions = {}, []
        for _ in range(nt):
            name, rank = self.string(256), self.num("I")
            require(1 <= rank <= 3 and name not in raw, "invalid tensor header")
            dims = [self.num("Q") for _ in range(rank)] + [1] * (3 - rank)
            t, off = self.num("I"), self.num("Q")
            require(t in BLOCKS, f"unsupported type {t} in {name}")
            block, size = BLOCKS[t]
            require(
                all(1 <= j <= 200000 for j in dims)
                and not dims[0] % block
                and not off % align,
                "invalid shape/alignment",
            )
            regions.append((off, off + math.prod(dims) // block * size))
            raw[name] = (off, t, dims)
        self.start = (d.tell() + align - 1) // align * align
        end = 0
        for off, limit in sorted(regions):
            require(
                end <= off and self.start + limit <= len(d),
                "truncated/overlapping tensors",
            )
            end = limit
        self.address = C.addressof(C.c_char.from_buffer(d))
        self.tensors = []

        def add(name):
            if name is None:
                self.tensors.append(Tensor())
                return
            off, t, dims = raw[name + ".weight"]
            self.tensors.append(Tensor(self.address + self.start + off, t, *dims, 32))

        add("token_embd")
        add("output_norm")
        add("output" if "output.weight" in raw else "token_embd")
        for i in range(c.layers):
            prefix = f"blk.{i}."
            for field in [
                "attn_norm",
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_q_norm",
                "attn_k_norm",
                "attn_output",
                "ffn_norm",
            ]:
                add(prefix + field)
            for field in ["ffn_gate", "ffn_up", "ffn_down"]:
                add(prefix + field + ("_exps" if moe else ""))
            add(prefix + "ffn_gate_inp" if moe else None)
        require(
            nt == 2 + ("output.weight" in raw) + c.layers * (11 + moe),
            "unexpected tensor set",
        )

    def num(self, fmt):
        n = struct.calcsize("<" + fmt)
        require(
            self.data.tell() + n <= min(len(self.data), 64 << 20),
            "truncated GGUF header",
        )
        return struct.unpack("<" + fmt, self.data.read(n))[0]

    def string(self, limit=1048576):
        n = self.num("Q")
        require(
            n <= limit and self.data.tell() + n <= min(len(self.data), 64 << 20),
            "metadata out of bounds",
        )
        return self.data.read(n).decode()

    def val(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            sub, n = self.num("I"), self.num("Q")
            require(
                n <= 300000 and sub != 9 and self.data.tell() < 64 << 20, "array size"
            )
            return [self.val(sub) for _ in range(n)]
        require(t < 13, "metadata type")
        return self.num("BbHhIif?xxQQd"[t] if t != 11 else "q")


# Qwen2/3 byte BPE. Do not evaluate chat templates or code from the file.
PAT = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class BPE:
    def __init__(self, meta):
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        other = [i for i in range(256) if i not in visible]
        self.ch = {i: chr(i) for i in visible} | {
            i: chr(256 + j) for j, i in enumerate(other)
        }
        self.byte = {v: k for k, v in self.ch.items()}
        self.tokens = meta["tokenizer.ggml.tokens"]
        self.ids = {s: i for i, s in reversed(list(enumerate(self.tokens)))}
        self.rank = {
            tuple(s.split(" ", 1)): i
            for i, s in enumerate(meta["tokenizer.ggml.merges"])
        }
        self.end = {
            meta["tokenizer.ggml.eos_token_id"],
            self.ids["<|endoftext|>"],
            self.ids["<|im_end|>"],
        }

        self.piece = functools.lru_cache(maxsize=8192)(self._piece)

    def _piece(self, text):
        parts = [self.ch[i] for i in text.encode()]
        while len(parts) > 1:
            pairs = itertools.pairwise(parts)
            best = min(pairs, key=lambda p: self.rank.get(p, 1 << 30))
            if best not in self.rank:
                break
            merged = []
            i = 0
            while i < len(parts):
                if i + 1 < len(parts) and (parts[i], parts[i + 1]) == best:
                    merged.append(parts[i] + parts[i + 1])
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
        return tuple(self.ids[a] for a in parts)

    def encode(self, text):
        require(
            isinstance(text, str) and len(text.encode()) <= 65536,
            "expected text up to 64 KiB",
        )
        out = []
        for match in PAT.finditer(text):
            require(len(match[0]) <= 4096, "oversized BPE piece")
            out.extend(self.piece(match[0]))
        return out

    def decode(self, token):
        return bytes(self.byte[c] for c in self.tokens[token])
