"""Bounded zero-extraction views of SHNF v2 execution sections or ordinary GGUFs."""

import hashlib
import json
import mmap
import os
import stat
import struct
from contextlib import contextmanager

MAGIC = b"SHNF\x02\x00\x00\x00"
PREFIX = struct.Struct("<8sQ32s")
HEADER = 1 << 20
PAGE = 4096
DECODERS = {
    "qwen3": "qwen",
    "qwen3moe": "qwen",
    "qwen35": "pipeline",
    "qwen35moe": "pipeline",
    "qwen4exp": "four",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def align(n):
    return (n + PAGE - 1) // PAGE * PAGE


def encode(meta):
    data = json.dumps(
        meta, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()
    check(len(data) <= HEADER - PREFIX.size, "SHNF directory too large")
    return (PREFIX.pack(MAGIC, len(data), hashlib.sha256(data).digest()) + data).ljust(
        HEADER, b"\0"
    )


def digest(value):
    return (
        type(value) is str
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def ordered(p):
    rows = p["rows"]
    start = p["start"]
    end = start
    check(type(rows) is list and 0 < len(rows) <= 16385, "invalid relocation count")
    for name, field, src, length, kind, dst in rows:
        check(
            type(name) is str
            and all(type(v) is int for v in (field, src, length, kind, dst))
            and length > 0
            and dst >= end
            and dst + length <= p["bytes"],
            "invalid relocation",
        )
        check(
            (name and dst == align(end) and 24 <= field <= start - 8 and kind >= 0)
            or (not name and field == 0 and kind == -1 and dst == end),
            "invalid tensor alignment",
        )
        end = dst + length
    check(align(end) == p["bytes"], "bad section length")
    pos = start
    for row in sorted(rows, key=lambda r: r[2]):
        check(row[2] == pos, "noncontiguous reconstruction")
        pos += row[3]
        yield row
    check(pos == p["source_bytes"], "source length mismatch")


def manifest(f):
    st = os.fstat(f.fileno())
    check(stat.S_ISREG(st.st_mode), "expected regular file")
    prefix = os.pread(f.fileno(), PREFIX.size, 0)
    if prefix[:4] == b"GGUF":
        return None
    check(
        len(prefix) == PREFIX.size and prefix[:8] == MAGIC,
        "expected GGUF or complete SHNF v2 (not a v1 layer)",
    )
    _, n, h = PREFIX.unpack(prefix)
    check(0 < n <= HEADER - PREFIX.size, "invalid directory length")
    block = os.pread(f.fileno(), HEADER, 0)
    data = block[PREFIX.size : PREFIX.size + n]
    check(hashlib.sha256(data).digest() == h, "corrupt directory")
    try:
        m = json.loads(data)
        check(
            encode(m) == block
            and m["format"] == "SHNF v2"
            and m["target"] == "gfx1151"
            and m["layout"] in ("execution-page-v1", "wave32-v1"),
            "unknown SHNF layout",
        )
        check(
            m["bytes"] == st.st_size and DECODERS[m["architecture"]] == m["decoder"],
            "incompatible model or length",
        )
        parts = m["parts"]
        check(
            type(parts) is list
            and len(parts) in ((2, 3) if m["decoder"] == "four" else (1,)),
            "invalid sections",
        )
        cursor = HEADER
        for index, part in enumerate(parts):
            check(
                part["role"] == ("target", "ple", "mtp")[index]
                and type(part["source_bytes"]) is int
                and part["source_bytes"] > 0,
                "invalid section type",
            )
            off, size, start = part["offset"], part["bytes"], part["start"]
            check(
                all(type(x) is int for x in (off, size, start))
                and off == cursor
                and size % PAGE == 0
                and 24 <= start <= min(64 << 20, size)
                and off + size <= st.st_size,
                "invalid section bounds",
            )
            check(
                all(
                    digest(part[k])
                    for k in ("sha256", "directory_sha256", "source_sha256")
                ),
                "invalid section digest",
            )
            for _ in ordered(part):
                pass
            if m["layout"] == "wave32-v1" and index != 1:
                from .wave import transforms

                check(
                    m["decoder"] in ("pipeline", "four")
                    and part["wave32"]
                    == (5120 if m["architecture"] == "qwen35" else 2048)
                    and bool(transforms(part)),
                    "invalid wave32 geometry",
                )
            else:
                check("wave32" not in part, "unexpected wave32 section")
            cursor = align(off + size)
        check(cursor == st.st_size, "invalid final section")
        return m
    except (KeyError, IndexError, TypeError, RecursionError, OverflowError) as e:
        raise ValueError("invalid SHNF manifest") from e


class Part(str):
    def __new__(cls, path, index):
        obj = super().__new__(cls, os.fspath(path))
        obj.index_in_model = index
        return obj


class Section:
    def __init__(self, f, part):
        self.file = f
        self.wave32 = None
        if "wave32" in part:
            from .wave import transforms

            self.wave32 = transforms(part)
        self.base = part["offset"]
        self.size = part["bytes"]
        f.seek(self.base)
        check(
            hashlib.sha256(f.read(part["start"])).hexdigest()
            == part["directory_sha256"],
            "invalid tensor directory",
        )
        f.seek(self.base)

    def fileno(self):
        return self.file.fileno()

    def tell(self):
        return self.file.tell() - self.base

    def read(self, n):
        return self.file.read(min(n, self.size - self.tell()))


@contextmanager
def model_open(path):
    with open(path, "rb") as f:
        m = manifest(f)
        index = getattr(path, "index_in_model", 0)
        if m is None:
            check(not index, "missing SHNF section")
            yield f
        else:
            check(0 <= index < len(m["parts"]), "missing model section")
            yield Section(f, m["parts"][index])


def mapping(f):
    return mmap.mmap(
        f.fileno(),
        getattr(f, "size", 0),
        access=mmap.ACCESS_COPY,
        offset=getattr(f, "base", 0),
    )
