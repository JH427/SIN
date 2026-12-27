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
