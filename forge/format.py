"""SHNF v2: page-aligned execution images with reversible GGUF relocation."""

import hashlib
import os
import shutil
import struct
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .io import HEADER, align, check, encode, manifest, ordered
from .wave import LAYOUT, convert, transforms

CHUNK = 8 << 20


def prepare(path, second=None, sidecar=None, *, wave32=False):
    from .plan import plan, sources

    files = sources(path, second, sidecar)
    parts = []
    base = HEADER
    for index, file in enumerate(files):
        info = plan(file, index)
        if index == 0:
            arch, decoder = info["architecture"], info["decoder"]
        check(
            info["decoder"] == decoder and (decoder == "four") == (len(files) > 1),
            "wrong sections for model",
        )
        start = info["start"]
        cursor = start
        rows = []
        for name, field, src, length, kind in info["tensors"]:
            cursor = align(cursor)
            rows.append([name, field, src, length, kind, cursor])
            cursor += length
        # Preserve any padding or trailing bytes as opaque reversible ranges.
        pos = start
        for src, length in sorted([(r[2], r[3]) for r in rows] + [(info["size"], 0)]):
            check(src >= pos, "overlapping source tensors")
            if src > pos:
                rows.append(["", 0, pos, src - pos, -1, cursor])
                cursor += src - pos
            pos = src + length
        size = align(cursor)
        parts.append(
            {
                "offset": base,
                "bytes": size,
                "start": start,
                "source_bytes": info["size"],
                "role": ("target", "ple", "mtp")[index],
                "rows": rows,
            }
        )
        if wave32 and index != 1:
            check(decoder in ("pipeline", "four"), "wave32 requires a hybrid model")
            parts[-1]["wave32"] = 5120 if arch == "qwen35" else 2048
            check(transforms(parts[-1]), "no wave32 transforms")
        base += size
    return files, {
        "architecture": arch,
        "decoder": decoder,
        "layout": LAYOUT if wave32 else "execution-page-v1",
        "format": "SHNF v2",
        "target": "gfx1151",
        "parts": parts,
        "bytes": base,
    }


def report(m):
    return {
        **m,
        "parts": [
            {
                **{k: v for k, v in p.items() if k != "rows"},
                "tensors": sum(1 for row in p["rows"] if row[0]),
            }
            for p in m["parts"]
        ],
    }


def inspect(path, second=None, sidecar=None, *, wave32=False):
    with open(path, "rb") as src:
        m = manifest(src)
    if m is not None:
        check(not second and not sidecar, "SHNF already includes its sections")
        return report(m)
    _, m = prepare(path, second, sidecar, wave32=wave32)
    return {
        **report(m),
        "format": "GGUF",
        "source_bytes": sum(p["source_bytes"] for p in m["parts"]),
    }


def chunks(f, start, n):
    f.seek(start)
    while n:
        data = f.read(min(n, CHUNK))
        check(data, "truncated model")
        n -= len(data)
        yield data


def hash_range(f, start, n):
    h = hashlib.sha256()
    for data in chunks(f, start, n):
        h.update(data)
    return h.hexdigest()


def relocate(header, p, reverse):
    start = p["start"]
    check(len(header) == start and header[:8] == b"GGUF\x03\0\0\0", "bad metadata")
    for name, field, src, _, _, dst in ordered(p):
        if not name:
            continue
        if reverse:
            src, dst = dst, src
        check(
            struct.unpack_from("<Q", header, field)[0] == src - start,
            "tensor offset mismatch",
        )
        struct.pack_into("<Q", header, field, dst - start)


def pack(src, out, p):
    base = p["offset"]
    h = hashlib.sha256()
    header = bytearray(src.read(p["start"]))
    h.update(header)
    relocate(header, p, False)
    out.seek(base)
    out.write(header)
    p["directory_sha256"] = hashlib.sha256(header).hexdigest()
    ops = transforms(p) if "wave32" in p else {}
    for name, _, old, length, _, new in ordered(p):
        out.seek(base + new)
        if name in ops:
            for data in chunks(src, old, length):
                h.update(data)
            if not ops[name][3]:
                for data in convert(src, 0, ops[name]):
                    out.write(data)
        else:
            for data in chunks(src, old, length):
                h.update(data)
                out.write(data)
    check(os.fstat(src.fileno()).st_size == p["source_bytes"], "source length changed")
    p["source_sha256"] = h.hexdigest()


def reconstruct(f, p, out=None):
    base = p["offset"]
    f.seek(base)
    header = bytearray(f.read(p["start"]))
    check(
        hashlib.sha256(header).hexdigest() == p["directory_sha256"],
        "directory checksum mismatch",
    )
    relocate(header, p, True)
    h = hashlib.sha256(header)
    if out:
        out.write(header)
    ops = transforms(p) if "wave32" in p else {}
    for name, _, _, length, _, off in ordered(p):
        stream = (
            convert(f, base, ops[name], True)
            if name in ops
            else chunks(f, base + off, length)
        )
        for data in stream:
            h.update(data)
            if out:
                out.write(data)
    check(h.hexdigest() == p["source_sha256"], "reconstructed source checksum mismatch")


def check_part(f, p):
    check(
        hash_range(f, p["offset"], p["bytes"]) == p["sha256"],
        "section checksum mismatch",
    )


@contextmanager
def staging(output, size):
    path = Path(output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    check(not os.path.lexists(path), f"output exists: {path}")
    check(
        shutil.disk_usage(path.parent).free >= size + (1 << 30),
        "insufficient free space (1 GiB reserve)",
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".forge-") as out:
        yield out
        out.flush()
        os.fsync(out.fileno())
        os.link(out.name, path)
        fd = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def compile_model(path, output, second=None, sidecar=None, *, wave32=False):
    start = time.perf_counter()
    files, m = prepare(path, second, sidecar, wave32=wave32)
    with staging(output, m["bytes"]) as out:
        out.truncate(m["bytes"])
        for file, p in zip(files, m["parts"], strict=True):
            with open(file, "rb") as src:
                pack(src, out, p)
        out.flush()
        os.fsync(out.fileno())
        packed = time.perf_counter()
        for p in m["parts"]:
            p["sha256"] = hash_range(out, p["offset"], p["bytes"])
            reconstruct(out, p)
        out.seek(0)
        out.write(encode(m))
        out.flush()
        check(manifest(out) == m, "manifest readback mismatch")
    return {
        **report(m),
        "output": str(output),
        "verified": True,
        "pack_s": packed - start,
        "total_s": time.perf_counter() - start,
    }


def verify(path, against=None, second=None, sidecar=None):
    start = time.perf_counter()
    with open(path, "rb") as f:
        m = manifest(f)
        check(m is not None, "expected SHNF v2")
        if against:
            files, expected = prepare(
                against, second, sidecar, wave32=m["layout"] == LAYOUT
            )
            for file, p in zip(files, expected["parts"], strict=True):
                with open(file, "rb") as src:
                    p["source_sha256"] = hash_range(src, 0, p["source_bytes"])
            for p, q in zip(m["parts"], expected["parts"], strict=True):
                for k in ("sha256", "directory_sha256"):
                    q[k] = p[k]
            check(m == expected, "different source or execution plan")
        else:
            check(not second and not sidecar, "provide --against with source shards")
        for p in m["parts"]:
            check_part(f, p)
            reconstruct(f, p)
    return {
        **report(m),
        "verified": True,
        "against": bool(against),
        "seconds": time.perf_counter() - start,
    }


def restore(path, output):
    target = Path(output).expanduser()
    with open(path, "rb") as f, ExitStack() as stack:
        m = manifest(f)
        check(m is not None, "expected SHNF v2")
        names = [
            target,
            target.with_name(target.stem + ".ple.gguf"),
            target.with_name(target.stem + ".mtp.gguf"),
        ][: len(m["parts"])]
        for dest, p in zip(names, m["parts"], strict=True):
            out = stack.enter_context(staging(dest, p["source_bytes"]))
            check_part(f, p)
            reconstruct(f, p, out)
    return {"restored": list(map(str, names)), "verified": True}
