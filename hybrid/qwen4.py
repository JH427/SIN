"""CPU directory check for the stock Qwen4 35B-A3B UD-Q4_K_M pair and MTP."""

import json
import os
import stat
import sys

from forge.io import model_open

from .inspect_model import TYPES, directory, require

FORMATS = TYPES | {20: ("IQ4_NL", 32, 18), 23: ("IQ4_XS", 256, 136)}
TABLE = "per_layer_token_embd.weight"
ROWS = 160_003_584
ATTENTION = range(3, 40, 4)
DIMS = {
    "block_count": 41,
    "nextn_predict_layers": 1,
    "context_length": 1048576,
    "embedding_length": 2048,
    "attention.head_count": 16,
    "attention.head_count_kv": 2,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "rope.dimension_count": 64,
    "full_attention_interval": 4,
    "expert_count": 256,
    "expert_used_count": 8,
    "expert_feed_forward_length": 512,
    "expert_shared_feed_forward_length": 512,
    "ssm.conv_kernel": 4,
    "ssm.group_count": 16,
    "ssm.time_step_rank": 32,
    "ssm.state_size": 128,
    "ssm.inner_size": 4096,
    "hyper_connection.count": 4,
    "hyper_connection.low_rank": 256,
    "attention.indexer.head_count": 4,
    "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048,
}
PLE = {
    "ple.ngram_size": 3,
    "ple.heads_per_ngram": 8,
    "ple.conv_kernel": 4,
    "embedding_length_per_layer_input": 128,
}


def manifest(sidecar=False):
    """Expected (GGML shape, encoding) pairs, not a general architecture spec."""
    result = {}

    def add(name, fmt, *shape):
        suffix = "" if name in ("ssm_a", "ssm_dt.bias") else ".weight"
        result[prefix + name + suffix] = (shape, fmt)

    prefix = ""
    add("token_embd", "Q8_0" if sidecar else "Q5_K", 2048, 248320)
    add("output", "Q8_0", 2048, 248320)
    if not sidecar:
        add("output_hc_norm", "F32", 8192)
        add("output_hc_down", "Q8_0", 8192, 256)
        add("output_hc_up", "Q8_0", 256, 8192)
        add("blk.1.ple_conv1d", "F16", 4, 8192)
        add("blk.1.ple_key", "BF16", 2048, 8192)
        add("blk.1.ple_value", "BF16", 2048, 2048)
        for op in ("conv", "key", "query"):
            add("blk.1.ple_norm_" + op, "F32", 8192)

    for i in range(40 if sidecar else 0, 41):
        prefix = f"blk.{i}."
        fmt = "Q8_0"
        gate = "IQ4_XS" if i < 8 else "Q4_K" if i < 32 else "Q5_K"
        down = "Q5_K" if i < 32 else "Q6_K"
        if i == 40:
            fmt = gate = down = "Q4_K" if sidecar else "Q5_K"
            add("nextn.eh_proj", fmt, 4096, 2048)
            add("nextn.enorm", "F32", 2048)
            add("nextn.hnorm", "F32", 8192)
            add("nextn.hc_head_norm", "F32", 8192)
            add("nextn.hc_head_down", fmt, 8192, 256)
            add("nextn.hc_head_up", fmt, 256, 8192)
        for op in ("hc_attn", "hc_ffn"):
            add(op + "_norm", "F32", 8192)
            add(op + "_down_inject", fmt, 8192, 260)
            add(op + "_up", fmt, 256, 8192)
        add("ffn_gate_inp", "F32", 2048, 256)
        add("ffn_gate_inp_shexp", "F32", 2048)
        for op in ("gate", "up"):
            add("ffn_" + op + "_exps", gate, 2048, 512, 256)
            add("ffn_" + op + "_shexp", fmt, 2048, 512)
        add("ffn_down_exps", down, 512, 2048, 256)
        add("ffn_down_shexp", fmt, 512, 2048)
        if i in ATTENTION or i == 40:
            add("attn_q", fmt, 2048, 8192)
            add("attn_k", fmt, 2048, 512)
            add("attn_v", fmt, 2048, 512)
            add("attn_output", fmt, 4096, 2048)
            for op, width in (("q", 512), ("k", 128)):
                add("attn_" + op + "_norm", "F32", 256)
                add("indexer." + op + "_norm", "F32", 128)
                add("indexer." + op + "_proj", "BF16", 2048, width)
        else:
            add("attn_qkv_gate", fmt, 2048, 12288)
            add("ssm_beta_alpha", fmt, 2048, 64)
            add("ssm_a", "F32", 32)
            add("ssm_dt.bias", "F32", 32)
            add("ssm_conv1d", "F32", 4, 8192)
            add("ssm_norm", "F32", 128)
            add("ssm_out", fmt, 4096, 2048)
    return result


def read_part(path, part):
    require(stat.S_ISREG(os.stat(path).st_mode), "expected regular file")
    raw = {}
    with model_open(path) as f:
        meta, shapes, counts = directory(
            f,
            raw,
            allow_split=part != 2,
            types_by_id=FORMATS,
            max_extent=ROWS if part == 1 else 2**20,
            qwen4_ple=part == 0,
        )
    split = (
        {}
        if part == 2
        else {
            "split.no": part,
            "split.count": 2,
            "split.tensors.count": 912,
        }
    )
    require({k for k in meta if k.startswith("split.")} == split.keys(), "split keys")
    expected = split.copy()
    if part == 1:
        require(meta.keys() == split.keys(), "unexpected shard metadata")
    else:
        require(meta.get("general.architecture") == "qwen4exp", "architecture")
        dims = DIMS if part == 2 else DIMS | PLE
        expected.update({"qwen4exp." + k: v for k, v in dims.items()})
    if part == 0:
        from .ple4 import EOS, MULT, OFFSETS, SIZES

        expected["qwen4exp.ple.eos_token_id"] = EOS
        arrays = {
            "layers": (1,),
            "layer_multipliers": MULT,
            "head_offsets": OFFSETS,
            "head_vocab_sizes": SIZES,
        }
        for name, values in arrays.items():
            require(meta.get("qwen4exp.ple." + name) == values, "PLE mismatch")
    for key, value in expected.items():
        require(type(meta.get(key)) is int and meta[key] == value, "metadata mismatch")
    actual = {k: (shape, FORMATS[raw[k][0]][0]) for k, shape in shapes.items()}
    layout = {TABLE: ((128, ROWS), "IQ4_NL")} if part == 1 else manifest(part == 2)
    require(actual == layout, "layout mismatch")
    return counts


def inspect_model(first, second, mtp):
    a, b, c = (read_part(path, i) for i, path in enumerate((first, second, mtp)))
    return {
        "executable": False,
        "shard_tensors": [sum(a.values()), sum(b.values())],
        "tensors_by_type": a + b,
        "sidecar_by_type": c,
        "embedding": 2048,
        "vocab": 248320,
        "experts": 256,
        "experts_used": 8,
        "recurrent": [i for i in range(40) if i not in ATTENTION],
        "attention": list(ATTENTION),
        "mtp": [40],
        "sidecar_matching_shapes": sum(c.values()),
        "ple_block": 1,
        "ple_table_shape": [128, ROWS],
        "ple_table_bytes": ROWS * 4 * 18,
        "hyper_streams": 4,
        "indexer_top_k": 2048,
        "scope": "directory inspection only; use sin four for native text inference",
        "native_max_positions": 2048,
        "missing": [
            "sparse indexed attention beyond 2048 positions",
            "multimodal inputs",
        ],
    }


def main(args):
    if len(args) != 3:
        print("usage: python -m hybrid.qwen4 FIRST SECOND MTP", file=sys.stderr)
        return 2
    try:
        report = inspect_model(*args)
    except (OSError, ValueError, OverflowError):
        print("Cannot verify stock GGUF layout", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
