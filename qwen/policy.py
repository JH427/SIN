"""Per-request drafting policy. No model dependencies or unverified output."""

from collections import Counter, defaultdict
from pathlib import Path


class SourceIndex:
    """Bounded four-token index of explicitly supplied local source files."""

    def __init__(self, paths, encode):
        self.postings = defaultdict(list)
        total = 0
        for path in paths:
            p = Path(path)
            if not p.is_file() or p.stat().st_size > 65536:
                raise ValueError("source must be a regular file of at most 64 KiB")
            with p.open("rb") as f:
                raw = f.read(65537)
            total += len(raw)
            if len(raw) > 65536 or total > 512 * 1024:
                raise ValueError("source budget exceeded")
            tokens = encode(raw.decode("utf-8"))
            for i in range(4, len(tokens)):
                key = tuple(tokens[i - 4 : i])
                entries = self.postings[key]
                if len(entries) < 16:
                    entries.append((tokens, i))

    def propose(self, history, limit):
        best = 3
        guess = []
        for tokens, i in self.postings.get(tuple(history[-4:]), ()):
            n = 4
            while n < min(64, len(history), i) and tokens[i - n - 1] == history[-n - 1]:
                n += 1
            if n > best:
                best = n
                guess = tokens[i : i + limit]
        return guess


class Policy:
    """Compare time per verified output, not acceptance alone. Reset each request."""

    def __init__(self, limit, moe):
        self.limit = limit
        self.width = min(limit, 2 if moe else 3)
        self.moe = moe
        self.seen = set()
        self.pos = 4 if moe else 3
        self.cost = {}
        self.counts = Counter()
        self.cooldown = Counter()
        self.hits = 0
        self.misses = 0
        self.windows = Counter()

    def choose(self, history, limit, source, lookup, gpu):
        if not limit or self.counts["plain"] < 2:
            return "plain", []
        if source and not self.cooldown["source"]:
            guess = source.propose(history, limit)
            if guess:
                return "source", guess
        # Avoid single-token coincidences, especially expensive in MoE.
        n = 4 if self.moe else 3
        if (
            lookup
            and len(history) > n
            and not self.cooldown["lookup"]
            and tuple(history[-n:]) in self.seen
        ):
            guess = lookup.propose(history, limit)
            if guess:
                return "lookup", guess
        if gpu and not self.cooldown["gpu"]:
            return "gpu", gpu.propose(history, min(self.width, limit))
        return "plain", []

    def index(self, history):
        n = 4 if self.moe else 3
        while self.pos < len(history):
            self.seen.add(tuple(history[self.pos - n : self.pos]))
            self.pos += 1

    def observe(self, lane, n, hits, seconds):
        for name in tuple(self.cooldown):
            self.cooldown[name] = max(0, self.cooldown[name] - 1 - hits)
        self.counts[lane] += 1
        self.windows[(lane, n)] += 1
        # First neural call includes draft prompt startup. Charge it to wall time
        # but not the steady-state estimate, also after a long pause.
        if lane == "gpu" and self.counts[lane] == 1:
            return
        cost = seconds / (1 + hits)
        self.cost[lane] = 0.75 * self.cost.get(lane, cost) + 0.25 * cost
        if lane == "plain":
            return
        if lane == "gpu":
            self.hits = self.hits + 1 if hits == n else 0
            self.misses = self.misses + 1 if not hits else 0
            if self.hits >= 2:
                self.width = min(self.limit, self.width + 1)
                self.hits = 0
            if self.misses >= 2:
                self.width = max(1, self.width - 1)
                self.misses = 0
        if self.counts[lane] >= 6 and self.cost[lane] > self.cost["plain"] * 1.08:
            self.cooldown[lane] = 48 if lane == "gpu" else 16
            self.cost[lane] = self.cost["plain"]

    def metrics(self):
        return {
            "rounds_by_lane": dict(self.counts),
            "proposal_widths": {
                f"{lane}:{n}": c for (lane, n), c in self.windows.items()
            },
        }


class PredictivePolicy(Policy):
    """Request-local cost model; score before invoking the neural drafter."""

    def __init__(self, limit, moe):
        super().__init__(limit, moe)
        self.trials = Counter()
        self.matches = Counter()
        self.elapsed = Counter()
        self.positions = Counter()
        self.gates = Counter()
        self.startup = 0.0
        self.charged = 0.0

    def survival(self, lane, width):
        # Two pseudo-observations per conditional transition. A mismatch
        # censors subsequent transitions, not the failed transition itself.
        prior = {"source": 0.85, "lookup": 0.75, "gpu": 0.7}[lane]
        prob = 1.0
        for i in range(width):
            key = lane, i
            prob *= (2 * prior + self.matches[key]) / (2 + self.trials[key])
            yield prob

    def best(self, lane, limit, remaining, missing=0):
        """Return predicted seconds/output and width, with plain winning ties."""
        plain = self.cost["plain"]
        best = plain, 0
        # Cold priors in units of an observed plain step. Pool incremental
        # round cost across widths to avoid escaping a loss via an unseen k.
        slope = 0.52 if self.moe else 0.12
        if lane == "gpu":
            slope += 0.22 if self.moe else 0.16
        extra = self.elapsed[lane] - self.counts[lane] * plain
        positions = self.positions[lane]
        marginal = max(0, (2 * slope * plain + extra) / (2 + positions))
        emitted = 1.0
        for k, prob in enumerate(self.survival(lane, limit), 1):
            emitted += prob
            rate = (plain + marginal * k) / emitted
            rate += self.catchup(missing) / remaining
            if rate < best[0]:
                best = rate, k
        return best

    def catchup(self, missing):
        # One input with a head is already included in the GPU round slope.
        return max(0, missing - 1) * self.cost["plain"] * (0.04 if self.moe else 0.02)

    def choose(self, history, limit, source, lookup, gpu, *, remaining):
        self.startup = 0.0
        if not limit or self.counts["plain"] < 2:
            self.gates["tail" if not limit else "calibration"] += 1
            return "plain", []
        rate = self.cost["plain"]
        lane, guesses = "plain", []
        n = 4 if self.moe else 3
        for name, proposer in (("source", source), ("lookup", lookup)):
            if not proposer or (
                name == "lookup" and tuple(history[-n:]) not in self.seen
            ):
                continue
            if self.best(name, limit, remaining)[0] >= rate:
                continue
            candidate = proposer.propose(history, limit)
            score, k = self.best(name, len(candidate), remaining)
            if score < rate:
                rate, lane, guesses = score, name, candidate[:k]
        if gpu:
            missing = len(history) - gpu.reusable(history)
            score, k = self.best("gpu", limit, remaining, missing)
            if score < rate:
                self.startup = self.catchup(missing)
                self.gates["gpu_selected"] += 1
                return "gpu", gpu.propose(history, k)
            reason = (
                "catchup" if self.best("gpu", limit, remaining)[0] < rate else "rate"
            )
            self.gates["gpu_skip_" + reason] += 1
        return lane, guesses

    def observe(self, lane, n, hits, seconds, *, proposal_seconds=0.0):
        self.counts[lane] += 1
        self.windows[lane, n] += 1
        if lane == "plain":
            self.cost[lane] = 0.75 * self.cost.get(lane, seconds) + 0.25 * seconds
            return
        for i in range(min(n, hits + 1)):
            self.trials[lane, i] += 1
            self.matches[lane, i] += int(i < hits)
        # Keep actual wall time intact. Only remove the estimated one-off
        # portion from steady-state training; never subtract verifier time.
        startup = min(self.startup, proposal_seconds) if lane == "gpu" else 0.0
        self.charged += startup
        self.elapsed[lane] += seconds - startup
        self.positions[lane] += n

    def metrics(self):
        return {
            **super().metrics(),
            "predictive": {
                "gates": dict(self.gates),
                "estimated_catchup_ms": 1000 * self.charged,
                "plain_ms": 1000 * self.cost.get("plain", 0.0),
                "survival": {
                    lane: list(self.survival(lane, self.limit))
                    for lane in self.counts
                    if lane != "plain"
                },
            },
        }
