"""Causal byte-span alignment. Only the target can commit a substitution."""

import re

from ..structure.policy import Structure

WORD = re.compile(rb"[a-zA-Z_][a-zA-Z_0-9]*")
PART = re.compile(rb"[a-zA-Z_][a-zA-Z_0-9]*|\d+|\s+|.")


def continuation(text):
    # The suffix must align to a non-overlapping earlier run. A single
    # consistent identifier substitution may recur. Never match substrings.
    parts = PART.findall(text[-8192:])
    n = len(parts)
    best = 0
    answer = None
    if n < 10:
        return None
    for end in range(n - 5, 4, -1):
        if parts[end - 1] != parts[-1]:
            continue
        change = None
        length = 0
        anchor = 0
        for k in range(1, min(end, n - end, 192) + 1):
            old, new = parts[end - k], parts[-k]
            if old != new:
                if change is None:
                    if not WORD.fullmatch(old) or not WORD.fullmatch(new):
                        break
                    change = (old, new)
                    anchor = k
                elif change != (old, new):
                    break
            length = k
        if change is None or length < max(5, best) or length - anchor < 3:
            continue
        # Reject weak coincidences such as adjacent closing punctuation.
        if sum(map(len, parts[n - length :])) < 14:
            continue
        tail = parts[end : min(end + 128, n - length)]
        if not tail:
            continue
        old, new = change
        draft = b"".join(new if x == old else x for x in tail)
        if length > best:
            best = length
            answer = draft
        elif draft != answer:
            answer = None
    return answer


class Mutation(Structure):
    def __init__(self, digits, bpe):
        super().__init__(digits)
        self.bpe = bpe
        self.cache = {}
        self.used = 0

    def proposal(self, history, limit):
        if limit >= 4:
            try:
                tokens = history[-1024:]
                for t in tokens:
                    if t not in self.cache:
                        self.cache[t] = self.bpe.decode(t)
                draft = continuation(b"".join(self.cache[t] for t in tokens))
                if draft:
                    ids = self.bpe.encode(draft.decode("utf8"))[:limit]
                    if len(ids) >= 4:
                        self.used += 1
                        return ids
            except (ValueError, KeyError, IndexError):
                # Partial UTF-8, a special token or an oversized BPE piece.
                pass
        return super().proposal(history, limit)
