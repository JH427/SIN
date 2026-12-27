"""Isolated read-only Horizon Code task. No existing workspace or service needed."""

import argparse
import json
import os
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path


def run(model, cached):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        work = root / "work"
        logs = root / "logs"
        work.mkdir()
        logs.mkdir()
        marker = f"ONYX-{1000 + secrets.randbelow(9000)}"
        (work / "marker.txt").write_text(marker + "\n")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = dict(
            os.environ,
            SIN_MODEL=str(model.absolute()),
            SIN_PORT=str(port),
            SIN_PREFIX_CACHE=str(int(cached)),
            SIN_DRAFT="",
            SIN_ADAPTIVE="0",
        )
        start = time.perf_counter()
        r = subprocess.run(
            [
                "./horizon",
                "--workspace",
                str(work),
                "--session-dir",
                str(logs),
                "--max-steps",
                "3",
                "--prompt",
                "Use the read_file tool to read marker.txt. Reply only with the marker in that file.",
            ],
            check=False,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
        )
        output = r.stdout + "\n" + r.stderr
        with socket.socket() as s:
            closed = s.connect_ex(("127.0.0.1", port)) != 0
        passed = (
            r.returncode == 0
            and "READ_FILE_OK" in output
            and marker in output.splitlines()
            and closed
        )
        print(
            json.dumps(
                {
                    "cached": cached,
                    "wall": time.perf_counter() - start,
                    "read_ok": "READ_FILE_OK" in output,
                    "returned_marker": marker in output.splitlines(),
                    "closed": closed,
                    "pass": passed,
                }
            ),
            flush=True,
        )
        if not passed:
            raise SystemExit("task check failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    args = p.parse_args()
    for cached in (False, True):
        run(args.model, cached)
