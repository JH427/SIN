"""Opt-in one-slot resident prefix reuse and target-verified greedy drafting."""

import time

from .engine import Engine, I, lib, require
from .policy import Policy, SourceIndex


class Resident:
    """One exact token prefix per loaded model. No disk or cross-model KV sharing."""

    def __init__(self, engine):
        require(engine.mode == "fast", "Ascend requires SIN_Q_MODE=fast")
        self.engine = engine
        self.prefix = []

    def reset(self):
        self.prefix = []
        require(lib.wf_q_rewind(self.engine.handle, 0) == 0, "reset failed")

    def advance(self, tokens, head):
        n = len(tokens)
        best = lib.wf_q_batch(
            self.engine.handle,
            (I * n)(*tokens),
            n,
            len(self.prefix),
            4 + int(head),
            None,
        )
        require(best >= 0, f"advance failed {best}")
        self.prefix.extend(tokens)
        return best

    def prepare(self, ids):
        # Always evaluate the last prompt token to obtain fresh next-token scores.
        keep = 0
        for a, b in zip(self.prefix, ids[:-1]):
            if a != b:
                break
            keep += 1
        require(lib.wf_q_rewind(self.engine.handle, keep) == 0, "invalid prefix")
        del self.prefix[keep:]
        for i in range(keep, len(ids), 32):
            best = self.advance(ids[i : i + 32], i + 32 >= len(ids))
        return best, keep

    def verify(self, token, proposal):
        if not proposal:
            return [self.advance([token], True)]
        n = 1 + len(proposal)
        pos = len(self.prefix)
        scores = (I * n)()
        block = [token, *proposal]
        rc = lib.wf_q_verify(self.engine.handle, (I * n)(*block), n, pos, scores)
        require(rc == 0, f"verification failed {rc}")
        # On mismatch emit the target correction, not the rejected draft.
        matched = 0
        for proposed, actual in zip(proposal, scores):
            if proposed != actual:
                break
            matched += 1
        committed = 1 + matched
        require(
            lib.wf_q_rewind(self.engine.handle, pos + committed) == 0, "rollback failed"
        )
        self.prefix.extend(block[:committed])
        return scores[:committed]


class GPUDraft(Resident):
    def propose(self, history, limit):
        if not limit:
            return []
        t, _ = self.prepare(history)
        draft = [t]
        while len(draft) < limit and t not in self.engine.bpe.end:
            t = self.advance([t], True)
            draft.append(t)
        return draft

    def close(self):
        self.engine.close()


class Ascend:
    def __init__(
        self, engine, cache=False, draft=None, width=3, *, adaptive=False, sources=()
    ):
        require(1 <= width <= 7, "draft width must be 1..7")
        self.target = Resident(engine)
        self.engine = engine
        self.cache = cache
        self.width = width
        self.adaptive = adaptive or bool(sources)
        self.source = SourceIndex(sources, engine.bpe.encode) if sources else None
        self.lookup = None
        self.draft = None
        if draft == "lookup":
            from .lookup import Lookup

            self.draft = Lookup()
        elif draft:
            d = Engine(draft, engine.cfg.ctx)
            try:
                # Some GGUFs pad the output vocabulary with unused entries.
                require(
                    d.bpe.tokens == engine.bpe.tokens and d.bpe.end == engine.bpe.end,
                    "incompatible draft tokenizer",
                )
                self.draft = GPUDraft(d)
            except BaseException:
                d.close()
                raise

        if self.adaptive and draft != "lookup":
            from .lookup import Lookup

            try:
                self.lookup = Lookup()
            except BaseException:
                self.close()
                raise

    def generate(self, ids, count):
        start = time.perf_counter()
        e = self.engine
        if not self.cache:
            self.target.reset()
            if isinstance(self.draft, GPUDraft):
                self.draft.reset()
        token, reused = self.target.prepare(ids)
        first = time.perf_counter()
        history = list(ids)
        generated = rounds = proposed = accepted = 0
        draft_time = 0.0
        policy = Policy(self.width, bool(e.cfg.experts)) if self.adaptive else None
        pending = [token]
        while True:
            for token in pending:
                history.append(token)
                generated += 1
                yield token
                if token in e.bpe.end or generated == count:
                    now = time.perf_counter()
                    e.metrics = {
                        "prompt": len(ids),
                        "generated": generated,
                        "reused": reused,
                        "prefill_ms": (first - start) * 1000,
                        "decode_tps": (generated - 1) / (now - first)
                        if generated > 1
                        else 0.0,
                        "rounds": rounds,
                        "proposed": proposed,
                        "accepted": accepted,
                        "draft_ms": 1000 * draft_time,
                        **(policy.metrics() if policy else {}),
                    }
                    return
            limit = min(self.width, count - generated - 1)
            guesses = []
            t = time.perf_counter()
            if policy:
                policy.index(history)
                lane, guesses = policy.choose(
                    history,
                    limit,
                    self.source,
                    self.lookup or self.draft,
                    self.draft if isinstance(self.draft, GPUDraft) else None,
                )
            elif self.draft and limit:
                guesses = self.draft.propose(history, limit)
            if policy or (self.draft and limit):
                draft_time += time.perf_counter() - t
            if guesses:
                require(
                    len(guesses) <= limit
                    and all(0 <= i < e.cfg.vocab for i in guesses),
                    "invalid proposal",
                )
                for j, g in enumerate(guesses):
                    if g in e.bpe.end:
                        guesses = guesses[:j]
                        break
            pending = self.target.verify(token, guesses)
            if policy:
                policy.observe(
                    lane, len(guesses), len(pending) - 1, time.perf_counter() - t
                )
            rounds += 1
            proposed += len(guesses)
            accepted += len(pending) - 1

    def close(self):
        if self.lookup:
            self.lookup.close()
        if self.draft:
            self.draft.close()
