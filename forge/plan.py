"""CPU-only validation and first-use ordering of original GGUF byte ranges."""

import math
import os
import stat
from pathlib import Path
from types import SimpleNamespace

from hybrid import dense27, inspect_model, qwen4
from hybrid.backbone import Binding
from hybrid.inspect_model import directory, require

from .io import DECODERS


def sources(path, second=None, sidecar=None):
    first = Path(path)
    suffix = "00001-of-00002.gguf"
    if second is None and first.name.endswith(suffix):
        second = first.with_name(
            first.name.removesuffix(suffix) + "00002-of-00002.gguf"
        )
    require(second is not None or sidecar is None, "MTP sidecar requires a shard pair")
    return [Path(p) for p in (first, second, sidecar) if p is not None]


def _xl(meta, shapes, counts, raw):
    # Backbone.__init__ also loads native code. Check its fixed dimensions here
    # and use only the pure binding method for Pipeline's mixed-quant contract.
    from hybrid.pipeline import Pipeline

    info = inspect_model.plan(meta, shapes, counts)
    require(
        info["interval_matches"] and info["mtp"] == [40] and len(raw) == 753,
        "expected Qwen3.6 XL with NextN",
    )
    for key, value in {
        "embedding_length": 2048,
        "attention.head_count": 16,
        "attention.head_count_kv": 2,
        "attention.key_length": 256,
        "expert_count": 256,
        "expert_used_count": 8,
        "expert_feed_forward_length": 512,
        "expert_shared_feed_forward_length": 512,
        "ssm.conv_kernel": 4,
        "ssm.group_count": 16,
        "ssm.time_step_rank": 32,
        "ssm.state_size": 128,
        "rope.dimension_count": 64,
        "rope.freq_base": 10000000,
        "full_attention_interval": 4,
    }.items():
        require(meta.get("qwen35moe." + key) == value, "unsupported " + key)
    eps = meta.get("qwen35moe.attention.layer_norm_rms_epsilon")
    require(
        isinstance(eps, float) and math.isclose(eps, 1e-6, rel_tol=1e-6), "RMS epsilon"
    )
    tensors = {k: Binding(shapes[k], *v) for k, v in raw.items()}

    def weight(name, allowed):
        t = tensors[name]
        require(t.kind in allowed, "unsupported pipeline encoding: " + name)
        return t

    Pipeline.bind(SimpleNamespace(info=info, tensors=tensors), weight)


def _qwen(f):
    from qwen.gguf import GGUF

    # GGUF checks metadata, names, types and storage. Mirror the native
    # open_model/matches dimension checks without ever opening the HIP library.
    try:
        model = GGUF(f, 1)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("invalid Qwen3 directory") from exc
    try:
        c = model.cfg
        require(
            1 <= c.d <= 8192
            and 1 <= c.kv <= c.h <= 64
            and not c.h % c.kv
            and 1 <= c.f <= 32768
            and 1 <= c.vocab <= 200000
            and 0 <= c.experts <= 256
            and 1 <= c.used <= min(16, max(1, c.experts)),
            "invalid Qwen3 dimensions",
        )
        d, h, k, e = c.d, c.h * 128, c.kv * 128, max(1, c.experts)
        norm = (d, 1, 1)
        embedding = (d, c.vocab, 1)
        layer = [
            norm,
            (d, h, 1),
            (d, k, 1),
            (d, k, 1),
            (128, 1, 1),
            (128, 1, 1),
            (h, d, 1),
            norm,
            (d, c.f, e),
            (d, c.f, e),
            (c.f, d, e),
            (d, e, 1) if c.experts else (0, 0, 0),
        ]
        expected = [embedding, norm, embedding] + layer * c.layers
        for i, (t, shape) in enumerate(zip(model.tensors, expected, strict=True)):
            require((t.cols, t.rows, t.experts) == shape, "Qwen3 tensor shape")
            if i == 1 or (i >= 3 and (i - 3) % 12 in (0, 4, 5, 7, 11)):
                require(t.type == 0, "Qwen3 norm/router requires F32")
    finally:
        model.data.close()


# Kernel traversal, not the order of fields in the native descriptor arrays.
# Shared FFN runs before routed experts. Unused sparse indexers go last.
_ROLES = [
    "nextn.enorm",
    "nextn.hnorm",
    "nextn.eh_proj",
    "ple_key",
    "ple_value",
    "ple_norm_query",
    "ple_norm_key",
    "ple_norm_conv",
    "ple_conv1d",
    "hc_attn_norm",
    "hc_attn_down_inject",
    "hc_attn_up",
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_q_norm",
    "attn_k_norm",
    "attn_output",
    "attn_qkv_gate",
    "attn_qkv",
    "attn_gate",
    "ssm_alpha",
    "ssm_beta",
    "ssm_beta_alpha",
    "ssm_conv1d",
    "ssm_dt.bias",
    "ssm_a",
    "ssm_norm",
    "ssm_out",
    "hc_ffn_norm",
    "hc_ffn_down_inject",
    "hc_ffn_up",
    "post_attention_norm",
    "ffn_norm",
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
    "ffn_gate_shexp",
    "ffn_up_shexp",
    "ffn_down_shexp",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "nextn.shared_head_norm",
    "nextn.hc_head_norm",
    "nextn.hc_head_down",
    "nextn.hc_head_up",
]
_HEAD = ["output_norm", "output_hc_norm", "output_hc_down", "output_hc_up", "output"]


def _order(name, draft):
    role = name.removesuffix(".weight")
    if role in ("token_embd", "per_layer_token_embd"):
        return (0,)
    if role in _HEAD:
        return (2, _HEAD.index(role))
    _, index, role = role.split(".", 2)
    i = int(index)
    if role.startswith("indexer."):
        return (4, i, role)
    return (3 if i == draft else 1, i, _ROLES.index(role))


def plan(path, part=0):
    """Describe one file; part 1 is the PLE shard and 2 the optional MTP."""
    require(type(part) is int and 0 <= part <= 2, "invalid part")
    require(stat.S_ISREG(os.stat(path).st_mode), "expected regular file")
    raw, fields = {}, {}
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        meta, shapes, counts = directory(
            f,
            raw,
            field_positions=fields,
            allow_split=part != 2,
            types_by_id=qwen4.FORMATS,
            max_extent=qwen4.ROWS if part == 1 else 2**20,
        )
        align = meta.get("general.alignment", 32)
        start = (f.tell() + align - 1) // align * align
        f.seek(0)
        arch = meta.get("general.architecture")
        draft = None
        if part or arch == "qwen4exp":
            qwen4.read_part(path, part)
            # The table shard carries only split metadata. A separate MTP
            # executes its block before its own output, unlike embedded MTP.
            arch = "qwen4exp"
            if part == 0:
                draft = 40
        else:
            require(meta.get("split.count", 1) == 1, "unexpected split")
            if arch == "qwen35":
                dense27.layout(f)
                draft = 64
            elif arch == "qwen35moe":
                _xl(meta, shapes, counts, raw)
                draft = 40
            else:
                require(arch in ("qwen3", "qwen3moe"), "unsupported architecture")
                _qwen(f)

    tensors = []
    for name in sorted(raw, key=lambda name: _order(name, draft)):
        kind, offset = raw[name]
        _, block, width = qwen4.FORMATS[kind]
        length = math.prod(shapes[name]) // block * width
        tensors.append([name, fields[name], start + offset, length, kind])
    return {
        "architecture": arch,
        "decoder": DECODERS[arch],
        "start": start,
        "size": size,
        "tensors": tensors,
    }
