"""Extend RULER with literal continuations from the current request only."""

from ..ruler.pattern import Ruler


class Structure(Ruler):
    def proposal(self, history, limit):
        arithmetic = super().proposal(history, limit)
        if arithmetic or limit < 4:
            return arithmetic
        # Find the longest recent suffix match. Require agreement on ties;
        # never synthesize a field beyond a known disagreement.
        n = len(history)
        start = max(0, n - 4096)
        best = 5
        candidate = []
        for end in range(n - 4, start + 5, -1):
            if history[end - 1] != history[-1]:
                continue
            length = 1
            while (
                length < min(end - start, 64)
                and history[end - length - 1] == history[-length - 1]
            ):
                length += 1
            if length < max(6, best):
                continue
            following = history[end : min(n, end + limit, end + length)]
            if length > best:
                best = length
                candidate = following
            else:
                candidate = candidate[: len(following)]
                for k, (a, b) in enumerate(zip(candidate, following)):
                    if a != b:
                        candidate = candidate[:k]
                        break
        return candidate if len(candidate) >= 4 else []
