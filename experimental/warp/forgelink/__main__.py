"""Synthetic in-memory repository edits; no shell, workspace, service or tool calls."""

import argparse
import json
import re
import time

from hybrid.inspect_model import require

ARMS = ("cold", "auto", "pinned")
PROJECTS = ("storage", "renderer", "scheduler")
KEYS = ("workers", "capacity", "retries", "timeout", "buffer")


def repository(name, revision):
    return f"# Project: {name} / revision {revision}\n" + "".join(
        f"# src/{name}/module_{j}.py: load settings from config.ini; never override explicit user values.\n"
        for j in range(14)
    )


def task(repo, config, key, value):
    return (
        repo
        + f"# Task: replace {key} with the integer {value}. Leave every other setting unchanged.\n# config.ini before\n"
        + config
        + f"# Replacement line only, no explanation:\n{key} = "
    )


def replace(config, key, completion):
    # Reject malformed output and ambiguous destinations. Never evaluate model text.
    lines = completion.split("\n")
    if key not in KEYS or len(lines) < 2 or not re.fullmatch("[0-9]{1,4}", lines[0]):
        return None
    updated, n = re.subn(rf"(?m)^{key} = [0-9]+$", f"{key} = {lines[0]}", config)
    return updated if n == 1 else None


def session(e, project, arm, reference=None):
    require(arm in ARMS, "unknown arm")
    e.cached = None
    config = "".join(f"{key} = {j + 1}\n" for j, key in enumerate(KEYS))
    answers = []
    rows = []
    start = time.perf_counter()
    for i, key in enumerate(KEYS):
        repo = repository(project, 1 + int(i >= 3))
        value = (PROJECTS.index(project) + 1) * 100 + 11 * i + 7
        text = task(repo, config, key, value)
        ids = e.bpe.encode(text)
        # Leave a full token and BPE join margin on the stable side. No
        # knowledge of future tasks or use of a raw byte offset as an ID count.
        at = (len(e.bpe.encode(repo)) - 8) // 16 * 16 if arm == "pinned" else None
        r = e.generate(ids, 8, set(), "mtp", tile=128, width=4, prefix_boundary=at)
        if reference is not None:
            require(r["ids"] == reference[i], "output drift")
        answers.append(r["ids"])
        completion = b"".join(e.bpe.decode(t) for t in r["ids"]).decode(
            "utf-8", errors="replace"
        )
        updated = replace(config, key, completion)
        expected = config.replace(f"{key} = {i + 1}\n", f"{key} = {value}\n")
        passed = updated == expected
        if passed:
            config = updated
        if arm == "pinned":
            require(
                r["reused"] == (0 if i in (0, 3) else at), "unexpected prefix reuse"
            )
        rows.append(
            {
                "length": len(ids),
                "restored": r["reused"],
                "edit": passed,
                "first": r["prefill_ms"],
                "wall": r["wall_ms"],
            }
        )
    return answers, rows, (time.perf_counter() - start) * 1000


def run(image):
    from forge.runtime import paths
    from hybrid.four import Four

    with Four(*paths(image), context=16384, quad=True) as e:
        e.early_text = e.draft_tail = True
        e.draft_vocab = 65536
        e.min_gap = 1
        e.enable_prefix_cache()
        saved = e.snapshot
        for j, name in enumerate(PROJECTS):
            ref = None
            for turn in range(3):
                seq = ARMS if not turn else ARMS[j:] + ARMS[:j]
                for arm in seq[::-1] if turn == 2 else seq:
                    e.snapshot = None if arm == "cold" else saved
                    answers, rows, elapsed = session(e, name, arm, ref)
                    if ref is None:
                        ref = answers
                    print(
                        json.dumps(
                            {
                                "project": name,
                                "turn": turn,
                                "arm": arm,
                                "ms": elapsed,
                                "steps": rows,
                            },
                            separators=(",", ":"),
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("image")
    run(cli.parse_args().image)
