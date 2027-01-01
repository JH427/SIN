"""Fixed public standard library corpus; local data only, never imported."""

import hashlib
import json
import sysconfig
from pathlib import Path


def modules():
    folder = Path(sysconfig.get_path("stdlib"))
    entries = json.loads(Path(__file__).with_name("modules.json").read_text())
    if len(entries) != 200:
        raise ValueError("corpus size")
    for name, digest in entries.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder) or path.suffix != ".py":
            raise ValueError("invalid module")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("requires pinned CPython 3.14.9 library: " + name)
        yield raw.decode("utf8")[:8192]
