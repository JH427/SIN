"""Opt-in one-slot resident prefix reuse and target-verified greedy drafting."""

import time

from .engine import Engine, I, lib, require
from .policy import Policy, PredictivePolicy, SourceIndex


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

    def reusable(self, ids):
        # Always evaluate the last prompt token to obtain fresh next-token scores.
        keep = 0
        for a, b in zip(self.prefix, ids[:-1]):
            if a != b:
                break
            keep += 1
        return keep

    def prepare(self, ids):
        keep = self.reusable(ids)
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
        self,
        engine,
        cache=False,
        draft=None,
        width=3,
        *,
        adaptive=False,
        sources=(),
        predictive=False,
        branch_mib=0,
    ):
        require(1 <= width <= 7, "draft width must be 1..7")
        self.target = Resident(engine)
        self.engine = engine
        self.cache = cache or bool(branch_mib)
        self.branch_cap = 0
        self.parked = []
        self.complete = False
        self.width = width
        self.predictive = predictive
        self.adaptive = adaptive or bool(sources) or predictive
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

        if branch_mib:
            try:
                c = engine.cfg
                require(
                    type(branch_mib) is int and 1 <= branch_mib <= 4096,
                    "branch budget must be 1..4096 MiB",
                )
                capacity = min(
                    c.ctx, (branch_mib << 20) // (2 * c.layers * c.kv * 128 * 4)
                )
                require(
                    capacity > 0 and lib.wf_q_branch(engine.handle, capacity) == 0,
                    "alternate KV allocation failed",
                )
                self.branch_cap = capacity
            except BaseException:
                self.close()
                raise

    def select_branch(self, ids):
        # Only a completed request can seed the next one. Drop both indexes on
        # interruption, before touching the cache, including after HIP errors.
        previous, self.complete = self.complete, False
        if not previous:
            self.parked = []
            self.target.reset()
            if isinstance(self.draft, GPUDraft):
                self.draft.reset()
            return 0
        live = self.target.prefix
        keep = self.target.reusable(ids)
        alt = 0
        for a, b in zip(self.parked, ids[:-1]):
            if a != b:
                break
            alt += 1
        if alt > keep or (
            keep < min(len(live), len(ids) - 1) and keep < self.branch_cap
        ):
            save = min(len(live), self.branch_cap)
            load = alt if alt > keep else 0
            require(
                lib.wf_q_exchange(self.engine.handle, save, load) == 0,
                "branch exchange failed",
            )
            self.target.prefix, self.parked = (
                (self.parked[:load] if load else live[:keep]),
                live[:save],
            )
            return load
        return 0

    def generate(self, ids, count):
        start = time.perf_counter()
        e = self.engine
        if not self.cache:
            self.target.reset()
            if isinstance(self.draft, GPUDraft):
                self.draft.reset()
        restored = self.select_branch(ids) if self.branch_cap else 0
        token, reused = self.target.prepare(ids)
        first = time.perf_counter()
        history = list(ids)
        generated = rounds = proposed = accepted = 0
        draft_time = 0.0
        controller = PredictivePolicy if self.predictive else Policy
        policy = controller(self.width, bool(e.cfg.experts)) if self.adaptive else None
        pending = [token]
        while True:
            for token in pending:
                history.append(token)
                generated += 1
                yield token
                if token in e.bpe.end or generated == count:
                    now = time.perf_counter()
                    self.complete = True
                    e.metrics = {
                        **(
                            {
                                "alternate_hit": restored,
                                "alternate_capacity": self.branch_cap,
                            }
                            if self.branch_cap
                            else {}
                        ),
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
                    **({"remaining": count - generated} if self.predictive else {}),
                )
            elif self.draft and limit:
                guesses = self.draft.propose(history, limit)
            if policy or (self.draft and limit):
                proposal_time = time.perf_counter() - t
                draft_time += proposal_time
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
                    lane,
                    len(guesses),
                    len(pending) - 1,
                    time.perf_counter() - t,
                    **({"proposal_seconds": proposal_time} if self.predictive else {}),
                )
            rounds += 1
            proposed += len(guesses)
            accepted += len(pending) - 1

    def close(self):
        if self.branch_cap:
            lib.wf_q_branch(self.engine.handle, 0)
            self.branch_cap = 0
        if self.lookup:
            self.lookup.close()
        if self.draft:
            self.draft.close()
