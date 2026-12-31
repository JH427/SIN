"""Print an allowlisted receipt after make check-halo. Never upload it."""

import json
import platform
import re
import subprocess


def output(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()


def version(text, pattern):
    result = re.search(pattern, text)
    return result[1] if result else "unknown"


if __name__ == "__main__":
    try:
        commit = version(output("git", "rev-parse", "HEAD"), r"^([a-f0-9]{40})$")
        modified = bool(output("git", "status", "--porcelain", "--untracked-files=no"))
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit, modified = "unknown", None
    print(
        json.dumps(
            {
                "target": "gfx1151",
                "commit": commit,
                "tracked_edits": modified,
                "kernel": version(platform.release(), r"^(\d+\.\d+(?:\.\d+)?)"),
                "python": platform.python_version(),
                "hipcc": version(
                    output("hipcc", "--version"), r"HIP version:\s*([\d.]+)"
                ),
            },
            sort_keys=True,
        )
    )
