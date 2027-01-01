"""Wide target and NextN fallback, with optional arithmetic proposals."""

from time import perf_counter

from hybrid.pipeline import LAST_PROMPT_WINNER, require

from .pattern import Ruler


def generate(e, bpe, ids, count, stop, *, policy=Ruler):
    require(
        ids
        and e.snapshot is None
        and e.cached is None
        and e.verification_banks == 16
        and e.draft_tail
        and e.draft_recall
        and e.early_text
        and e.draft_ramp == 4
        and 0 < count <= e.context + 1 - len(ids),
        "expected fresh Wide",
    )
    start = perf_counter()
    rule = policy([bpe.ids[str(i)] for i in range(10)])
    require(not e.ops.pipeline_reset(e.mem), "reset")
    pos = bank = 0
    history = list(ids)
    cap = 4
    streak = 0
    cooldown = 0
    checks = hits = trials = predicted = accepted = blocks = 0

    def prepare(pos, bank, successors):
        remaining = count - len(out) - 1
        if remaining <= 0 or out[-1] in stop:
            return [], False
        proposal = [] if cooldown else rule.proposal(history, min(15, remaining))
        # Always restore the predictor's causal history using verified target
        # states. No proposal gets to write unverified successor IDs into KV.
        guess = e.forward(pos, successors, bank, True, not proposal)
        if proposal:
            for i, t in enumerate(proposal):
                if t in stop:
                    return proposal[: i + 1], True
            return proposal, True
        return guess, False

    while pos < len(ids):
        end = min(pos + 128, len(ids))
        last = end == len(ids)
        chunk = ids[pos:end]
        answer = e.forward(
            pos, chunk, bank, score=LAST_PROMPT_WINNER if last else False
        )
        if last:
            out = [answer[-1]]
            first = perf_counter()
            history.extend(out)
            guess, pattern = prepare(pos, bank, ids[pos + 1 : end] + out)
        elif count > 1:
            e.forward(pos, ids[pos + 1 : end + 1], bank, True, False)
        bank = (bank + len(chunk) - 1) % 16
        pos = end
    while len(out) < count and out[-1] not in stop:
        chunk = [out[-1], *guess]
        if not pattern:
            limit = min(cap, count - len(out) - 1)
            while len(chunk) <= limit and chunk[-1] not in stop and e.gap >= e.min_gap:
                chunk.extend(e.forward(pos + len(chunk) - 2, [chunk[-1]], bank, 2))
        answer = e.forward(pos, chunk, bank)
        keep = 1
        for draft, actual in zip(chunk[1:], answer):
            if draft != actual or actual in stop:
                break
            keep += 1
        checks += 1
        hits += keep - 1
        trials += len(chunk) - 1
        cooldown = max(0, cooldown - 1)
        if pattern:
            blocks += 1
            accepted += keep - 1
            predicted += len(chunk) - 1
            if keep < len(chunk):
                cooldown = 3
        if not pattern and keep == len(chunk) == cap + 1:
            streak += 1
            if streak >= 3:
                cap = min(15, cap + 4)
        else:
            cap = 4
            streak = 0
        committed = answer[:keep]
        out.extend(committed)
        history.extend(committed)
        bank = (bank + keep - 1) % 16
        guess, pattern = prepare(pos, bank, committed)
        pos += keep
    now = perf_counter()
    require(pos == len(ids) + len(out) - 1, "cursor")
    return {
        "ids": out,
        "hits": hits,
        "checks": checks,
        "trials": trials,
        "pattern": [blocks, predicted, accepted],
        "wall_ms": (now - start) * 1000,
        "prefill_ms": (first - start) * 1000,
    }
