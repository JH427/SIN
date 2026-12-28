"""Read-only GGUF v3 structural planner for hybrid Qwen text checkpoints."""

import argparse
import json
import math
import os
import re
import stat
import struct
from collections import Counter

# GGML id -> label, elements per block, encoded bytes per block.
TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    30: ("BF16", 1, 2),
}
SCALARS = "BbHhIif?xxQqd"
# GGUF array element type and exact count for the stock first shard.
_QSA_ARRAYS = {
    "qwen4exp.rope.dimension_sections": (5, 4),
    "qwen4exp.attention.compress_ratios": (5, 41),
}
_PLE_ARRAYS = {
    "qwen4exp.ple.layers": (5, 1),
    "qwen4exp.ple.layer_multipliers": (10, 3),
    "qwen4exp.ple.head_offsets": (10, 16),
    "qwen4exp.ple.head_vocab_sizes": (10, 16),
}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def directory(
    f,
    bindings=None,
    *,
    tokenizer=False,
    allow_split=False,
    types_by_id=TYPES,
    max_extent=2**20,
    qwen4_ple=False,
    field_positions=None,
    qwen4_qsa=False,
):
    info = os.fstat(f.fileno())
    require(stat.S_ISREG(info.st_mode), "expected regular file")
    file_size = getattr(f, "size", info.st_size)
    limit = min(file_size, 64 << 20)

    def take(n):
        require(f.tell() + n <= limit, "truncated or oversized directory")
        data = f.read(n)
        require(len(data) == n, "short read")
        return data

    def number(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def string(maximum):
        n = number("Q")
        require(n <= maximum, "oversized string")
        return take(n)

    def scalar(t):
        require(t < len(SCALARS) and t not in (8, 9), "unknown or nested metadata")
        return SCALARS[t]

    require(take(8) == b"GGUF\x03\0\0\0", "expected GGUF v3")
    nt, nk = number("Q"), number("Q")
    require(1 <= nt <= 8192 and 1 <= nk <= 2048, "directory counts")
    meta = {}
    budget = 2_000_000
    for _ in range(nk):
        key = string(512).decode()
        require(key not in meta, "duplicate metadata key")
        t = number("I")
        ple_spec = _PLE_ARRAYS.get(key) if qwen4_ple else None
        if qwen4_qsa:
            ple_spec = _QSA_ARRAYS.get(key, ple_spec)
        require(not ple_spec or t == 9, "expected PLE array")
        if t == 9:
            subtype, count = number("I"), number("Q")
            budget -= count
            require(budget >= 0, "array element limit")
            if ple_spec:
                require((subtype, count) == ple_spec, "invalid PLE array")
                meta[key] = tuple(number(scalar(subtype)) for _ in range(count))
                continue
            if subtype == 8:
                if tokenizer and key in (
                    "tokenizer.ggml.tokens",
                    "tokenizer.ggml.merges",
                ):
                    require(count <= 600000, "tokenizer table limit")
                    meta[key] = [string(1 << 20).decode() for _ in range(count)]
                    continue
                for _ in range(count):
                    string(1 << 20)
            else:
                take(count * struct.calcsize("<" + scalar(subtype)))
            meta[key] = None
        elif t == 8:
            value = string(4 << 20)
            meta[key] = value.decode() if key == "general.architecture" else None
        else:
            meta[key] = number(scalar(t))

    align = meta.get("general.alignment", 32)
    require(type(align) is int and align in (32, 64, 128, 256), "alignment")
    require(allow_split or meta.get("split.count", 1) == 1, "sharded GGUF unsupported")
    tensors, regions, types = {}, [], Counter()
    for _ in range(nt):
        name, rank = string(256).decode(), number("I")
        require(name not in tensors and 1 <= rank <= 4, "duplicate tensor or rank")
        shape = tuple(number("Q") for _ in range(rank))
        kind, offset = number("I"), number("Q")
        if field_positions is not None:
            field_positions[name] = f.tell() - 8
        require(kind in types_by_id, "unsupported GGML type")
        label, block, size = types_by_id[kind]
        require(all(0 < n <= max_extent for n in shape), "invalid extent")
        require(not shape[0] % block and not offset % align, "unaligned tensor")
        length = math.prod(shape) // block * size
        regions.append((offset, offset + length))
        tensors[name] = shape
        if bindings is not None:
            bindings[name] = (kind, offset)
        types[label] += 1
    start = (f.tell() + align - 1) // align * align
    end = 0
    for offset, stop in sorted(regions):
        require(end <= offset and start + stop <= file_size, "overlap or truncation")
        end = stop
    return meta, tensors, types


def plan(meta, tensors, types):
    arch = meta.get("general.architecture")
    require(arch in ("qwen35", "qwen35moe"), "expected qwen35 or qwen35moe")
    moe = arch == "qwen35moe"

    def dim(key, default=None, maximum=2**20):
        n = meta.get(arch + "." + key, default)
        require(
            type(n) is int and (0 if default == 0 else 1) <= n <= maximum,
            "missing or invalid " + key,
        )
        return n

    count = dim("block_count", maximum=256)
    base = count - dim("nextn_predict_layers", 0, 16)
    require(base > 0, "no backbone")
    d = dim("embedding_length")
    h, kv = dim("attention.head_count"), dim("attention.head_count_kv")
    w = dim("attention.key_length")
    g, r = dim("ssm.group_count"), dim("ssm.time_step_rank")
    s, kernel = dim("ssm.state_size"), dim("ssm.conv_kernel")
    inner = dim("ssm.inner_size")
    channels = inner + 2 * g * s
    require(
        h % kv == r % g == 0 and w == dim("attention.value_length") and inner == r * s,
        "inconsistent heads",
    )
    ffn = dim("expert_feed_forward_length" if moe else "feed_forward_length")
    experts = used = 0
    if moe:
        experts, used = dim("expert_count"), dim("expert_used_count")
        require(used <= experts, "invalid expert selection")
        shared = dim("expert_shared_feed_forward_length")

    blocks = [{} for _ in range(count)]
    for name, shape in tensors.items():
        if name.startswith("blk."):
            match = re.fullmatch(r"blk\.(0|[1-9][0-9]{0,2})\.(.+)", name)
            require(match and int(match[1]) < count, "invalid block index")
            blocks[int(match[1])][match[2]] = shape
    embedding = tensors.get("token_embd.weight", ())
    require(
        len(embedding) == 2
        and embedding[0] == d
        and tensors.get("output.weight") == embedding
        and tensors.get("output_norm.weight") == (d,),
        "embedding or output shape",
    )
    recurrent, attention, mtp = [], [], []
    for i, block in enumerate(blocks):

        def check(name, *dims, block=block, i=i):
            require(block.get(name) == dims, f"block {i}: missing or malformed {name}")

        def weight(name, *dims):
            check(name + ".weight", *dims)

        weight("attn_norm", d)
        weight("post_attention_norm", d)
        is_ssm = any(k.startswith(("ssm_", "attn_qkv.", "attn_gate.")) for k in block)
        is_attn = any(
            k.startswith(("attn_q.", "attn_k.", "attn_v.", "attn_output."))
            for k in block
        )
        require(is_ssm != is_attn, f"block {i}: ambiguous mixer")
        sidecar = any(k.startswith("nextn.") for k in block)
        require(sidecar == (i >= base), f"block {i}: NextN metadata mismatch")
        if sidecar:
            require(is_attn, "expected attention in NextN")
            weight("nextn.eh_proj", 2 * d, d)
            for norm in ("enorm", "hnorm", "shared_head_norm"):
                weight("nextn." + norm, d)
            mtp.append(i)
        if is_ssm:
            weight("attn_qkv", d, channels)
            weight("attn_gate", d, inner)
            check("ssm_a", r)
            check("ssm_dt.bias", r)
            weight("ssm_alpha", d, r)
            weight("ssm_beta", d, r)
            weight("ssm_conv1d", kernel, channels)
            weight("ssm_norm", s)
            weight("ssm_out", inner, d)
            recurrent.append(i)
        else:
            weight("attn_q", d, 2 * h * w)
            weight("attn_k", d, kv * w)
            weight("attn_v", d, kv * w)
            weight("attn_q_norm", w)
            weight("attn_k_norm", w)
            weight("attn_output", h * w, d)
            if not sidecar:
                attention.append(i)
        if moe:
            weight("ffn_gate_inp", d, experts)
            weight("ffn_gate_inp_shexp", d)
        for op in ("gate", "up", "down"):
            pair = (ffn, d) if op == "down" else (d, ffn)
            if moe:
                weight("ffn_" + op + "_exps", *pair, experts)
                weight(
                    "ffn_" + op + "_shexp",
                    *((shared, d) if op == "down" else (d, shared)),
                )
            else:
                weight("ffn_" + op, *pair)

    interval = dim("full_attention_interval", 0)
    missing = [
        "hybrid loader",
        "gated attention and partial RoPE",
        "causal convolution and gated delta integration",
        "recurrent checkpoint rollback",
    ]
    if moe:
        missing.append("shared and routed expert integration")
    if mtp:
        missing.append("NextN proposal forward and target scoring integration")
    return {
        "architecture": arch,
        "embedding": d,
        "vocab": embedding[1],
        "experts": experts,
        "experts_used": used,
        "tensors_by_type": types,
        "recurrent": recurrent,
        "attention": attention,
        "mtp": mtp,
        "key_heads_ssm": g,
        "value_heads_ssm": r,
        "interval_matches": attention == list(range(interval - 1, base, interval))
        if interval
        else None,
        "backbone_state_f32_bytes": 4
        * len(recurrent)
        * (r * s * s + (kernel - 1) * channels),
        "backbone_kv_f16_bytes_per_token": 4 * len(attention) * kv * w,
        "outside_qwen_loader": sorted(
            set(types) - {"F32", "Q4_0", "Q4_1", "Q4_K", "Q6_K"}
        ),
        "executable": False,
        "missing": missing,
    }


def inspect_model(path):
    require(stat.S_ISREG(os.stat(path).st_mode), "expected regular file")
    with open(path, "rb") as f:
        return plan(*directory(f))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    try:
        print(json.dumps(inspect_model(parser.parse_args().model), indent=2))
    except OSError:
        parser.error("cannot read model")
    except UnicodeError:
        parser.error("invalid UTF-8")
    except ValueError as error:
        parser.error(str(error))
