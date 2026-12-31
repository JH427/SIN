"""Closed integer mutations: no program execution or model access here."""

from statistics import median

SEED = (4, 4)


def candidates(generation, parent):
    w, r = parent
    if generation == 0 and parent == SEED:
        return [parent, *[(x, r) for x in (2, 6, 8)]]
    if generation == 1 and w in (2, 4, 6, 8) and r == 4:
        return [parent, *[(w, x) for x in (0, 2, 8)]]
    raise ValueError("out of bounds")


def scores(arms, rows):
    # Each row is a full rotated round, aligned to arms in canonical order.
    if len(rows) != 4 or any(
        len(t) != len(arms) or not all(0 < x < 1e6 for x in t) for t in rows
    ):
        raise ValueError("incomplete trial")
    return [median(t[0] / t[i] for t in rows) for i in range(len(arms))]
