"""CPU-only, text-only GGUF binding plan for four Qwen3.8-27B profiles."""

import argparse
import json
import math
import os
import stat

from forge.io import mapping, model_open

from .backbone import Binding
from .inspect_model import directory, plan, require

# file type -> profile, default matrix type, delta output type
PROFILES = {
    15: ("Q4_K_M", 12, 13),
    17: ("Q5_K_M", 13, 14),
    18: ("Q6_K", 14, 8),
    7: ("Q8_0", 8, 8),
}
DIMS = {
    "block_count": 65,
    "nextn_predict_layers": 1,
    "full_attention_interval": 4,
    "context_length": 262144,
    "embedding_length": 5120,
    "feed_forward_length": 17408,
    "attention.head_count": 24,
    "attention.head_count_kv": 4,
    "attention.key_length": 256,
    "attention.value_length": 256,
    "rope.dimension_count": 64,
    "rope.freq_base": 10000000,
    "ssm.conv_kernel": 4,
    "ssm.state_size": 128,
    "ssm.group_count": 16,
    "ssm.time_step_rank": 48,
    "ssm.inner_size": 6144,
}
# Gather indices to convert GGUF h % 16 key sharing to contiguous triples.
GROUPED = tuple(k + 16 * lane for k in range(16) for lane in range(3))
UNGROUPED = tuple(GROUPED.index(h) for h in range(48))


def _kind(name, shape, base, ssm_out):
    if len(shape) == 1 or name.endswith(".ssm_conv1d.weight"):
        return 0
    if name == "output.weight":
        return 8 if base == 8 else 14
    if name == "token_embd.weight":
        return base
    _, index, role = name.split(".", 2)
    if role == "nextn.eh_proj.weight":
        return 8
    if role == "ssm_out.weight":
        return ssm_out
    if role in ("ssm_alpha.weight", "ssm_beta.weight"):
        return 8 if base == 8 else 0
    if base in (12, 13) and role in (
        "attn_qkv.weight",
        "attn_v.weight",
        "ffn_down.weight",
    ):
        i = int(index)
        if i < 8 or i >= 56 or i % 3 == 1:
            return 14
    return base


def layout(f):
    """Validate a whole directory before exposing any absolute byte offsets."""
    raw = {}
    meta, shapes, types = directory(f, raw)
    require(meta.get("general.architecture") == "qwen35", "expected dense qwen35")
    profile = meta.get("general.file_type")
    require(
        profile in PROFILES and meta.get("general.quantization_version") == 2,
        "unsupported quantization profile",
    )
    label, base, ssm_out = PROFILES[profile]
    for key, value in DIMS.items():
        require(meta.get("qwen35." + key) == value, "unsupported " + key)
    eps = meta.get("qwen35.attention.layer_norm_rms_epsilon")
    require(
        isinstance(eps, float) and math.isclose(eps, 1e-6, rel_tol=1e-6), "RMS epsilon"
    )
    # The generic planner checks every mandatory name and shape. With this
    # schedule and count there is no room for extra tensors (including biases).
    info = plan(meta, shapes, types)
    require(info["interval_matches"] and info["mtp"] == [64], "unexpected schedule")
    require(info["vocab"] == 248320 and len(raw) == 866, "unexpected tensor set")
    align = meta.get("general.alignment", 32)
    start = (f.tell() + align - 1) // align * align
    bindings = {}
    payload = sidecar = 0
    for name, (kind, offset) in raw.items():
        shape = shapes[name]
        require(kind == _kind(name, shape, base, ssm_out), "wrong type: " + name)
        t = bindings[name] = Binding(shape, kind, start + offset)
        size = t.stride * math.prod(shape[1:])
        payload += size
        if name.startswith("blk.64."):
            sidecar += size
    info.update(
        profile=label,
        rms_epsilon=eps,
        dimensions=DIMS.copy(),
        tensor_bytes=payload,
        nextn_tensor_bytes=sidecar,
        max_projection_columns=max(t.shape[0] for t in bindings.values()),
        max_projection_rows=max(
            t.shape[1] for t in bindings.values() if len(t.shape) == 2
        ),
        nextn_kv_f16_bytes_per_token=4 * 4 * 256,
        missing=[
            "dense27 forward and state integration",
            "wide FFN and NextN projections",
            "numerical parity validation",
        ],
    )
    return info, bindings


class Dense27:
    """Private mapping of a trusted immutable local checkpoint, no device work."""

    def __init__(self, path):
        require(stat.S_ISREG(os.stat(path).st_mode), "expected regular file")
        with model_open(path) as f:
            self.wave32 = getattr(f, "wave32", None)
            self.info, self.tensors = layout(f)
            self.eps = self.info["rms_epsilon"]
            self.data = mapping(f)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.data.close()

    def rows(self, name, first, count=1):
        """Return absolute byte offset and byte length, never materialize weights."""
        require(not getattr(self, "wave32", None), "packed image requires GPU bindings")
        t = self.tensors[name]
        n = t.shape[1] if len(t.shape) == 2 else 1
        require(
            type(first) is int
            and type(count) is int
            and first >= 0
            and count > 0
            and first + count <= n,
            "invalid row range",
        )
        return t.offset + first * t.stride, count * t.stride


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    try:
        with Dense27(parser.parse_args().model) as model:
            print(json.dumps(model.info, indent=2))
    except OSError:
        parser.error("cannot map model")
    except UnicodeError:
        parser.error("invalid UTF-8")
    except ValueError as error:
        parser.error(str(error))
