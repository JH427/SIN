"""Short-context, target-only FRACTAL verifier. No speculative predictor state in the tree."""

import ctypes as C
from pathlib import Path

from hybrid.inspect_model import require

I, P = C.c_int, C.c_void_p
LIMIT = 2048


class Plan:
    """Deduplicate branch prefixes, preserving topological order."""

    def __init__(self, paths):
        self.tokens = []
        self.parents = []
        self.paths = []
        self.edges = {}
        self.leaves = []
        for path in paths:
            require(path, "empty branch")
            parent = -1
            for token in path:
                require(type(token) is int and 0 <= token < 248320, "invalid token")
                edge = parent, token
                if edge not in self.edges:
                    require(
                        len(self.tokens) < 15 and (parent != -1 or not self.tokens),
                        "expected one root and at most 15 nodes",
                    )
                    i = len(self.tokens)
                    self.edges[edge] = i
                    self.tokens.append(token)
                    self.parents.append(parent)
                    self.paths.append((self.paths[parent] if parent >= 0 else []) + [i])
                parent = self.edges[edge]
            self.leaves.append(parent)
        require(self.tokens, "empty tree")
        self.n = len(self.tokens)
        self.depth = max(map(len, self.paths))
        self.indices = (I * self.n)(*self.parents)
        self.inputs = (I * self.n)(*self.tokens)

    def select(self, winners, budget, stop):
        require(len(winners) == self.n and budget > 0, "invalid verification result")
        node = 0
        out = []
        while True:
            token = winners[node]
            out.append(token)
            child = self.edges.get((node, token))
            if child is None or token in stop or len(out) == budget:
                return node, out
            node = child


def attach(e):
    g = C.CDLL(str(Path("build/hybrid/four-fractal.so")))
    g.four_bytes.restype = g.four_model_bytes.restype = C.c_size_t
    require(
        e.context == 16384
        and g.pipeline_context() == 16384
        and g.pipeline_banks() == 16
        and g.pipeline_prompt_rows() == 128
        and g.four_model_bytes() == C.sizeof(e.plan),
        "wrong build",
    )
    g.pipeline_reset.argtypes = [P]
    g.four_step.argtypes = e.ops.four_step.argtypes
    g.tree_score.argtypes = [P, P, I, I, P, P, C.c_char_p, I, P]
    g.tree_commit.argtypes = [P, I, I, P, I]
    g.pipeline_logits.argtypes = [P, I, P]
    e.ops = g
    e.mem = e.alloc(g.four_bytes())
    e.verification_banks = 16


def score(e, plan, pos, bank):
    require(
        0 <= pos <= len(e.history) and pos + plan.depth <= LIMIT and 0 <= bank < 16,
        "outside short tree context",
    )
    prefix = e.history[max(0, pos - 2) : pos]
    raw = []
    for path in plan.paths:
        suffix = prefix + [plan.tokens[i] for i in path[-3:]]
        raw.append(e.ple.gather(suffix[-3:]))
    data = b"".join(raw)
    require(len(data) == 1152 * plan.n, "bad PLE")
    best = (I * plan.n)()
    require(
        e.ops.tree_score(
            e.mem, e.plan, pos, plan.n, plan.indices, plan.inputs, data, bank, best
        )
        == 0,
        "tree scoring failed",
    )
    return list(best)


def commit(e, plan, pos, bank, last):
    """Immediately after score: compact the chosen inputs, leave bonus live."""
    require(
        0 <= last < plan.n and 0 <= pos <= len(e.history) and pos + plan.depth <= LIMIT,
        "invalid commit",
    )
    require(
        e.ops.tree_commit(e.mem, pos, plan.n, plan.indices, last) == 0,
        "tree commit failed",
    )
    e.history[pos:] = [plan.tokens[i] for i in plan.paths[last]]
    return (bank + last + 1) % 16
