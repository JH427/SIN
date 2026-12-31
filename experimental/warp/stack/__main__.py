"""FRACTAL II: synthetic, layer-serial recurrent scheduling. No model imports."""

LAYERS = 30
MATRIX = 32 * 128 * 128 * 4
BANK = LAYERS * MATRIX
TAPE = LAYERS * (2048 + 4096 + 32 + 32) * 4  # one row, K/V/alpha/beta
MOVE = (32 * 8192 + 10 * 2 * 512) * 4  # compact: conv, lexical, x, KV
FIXED = 2_442_120_708 - 16 * BANK


def schedule(parent):
    """Return peak writable slots and (physical row, source, destination)."""
    n = len(parent)
    if not 1 <= n <= 15 or type(parent[0]) is not int or parent[0] != -1:
        raise ValueError("expected one FRACTAL root and 1..15 rows")
    children = [[] for _ in parent]
    for i, p in enumerate(parent[1:], 1):
        if type(p) is not int or not 0 <= p < i:
            raise ValueError("expected an earlier parent")
        children[p].append(i)

    need = [1] * n
    for i in reversed(range(n)):
        kids = children[i]
        if kids:
            kids.sort(key=need.__getitem__)
            need[i] = need[kids[-1]]
            if len(kids) > 1:
                need[i] = max(need[i], 1 + need[kids[-2]])

    steps = []

    def visit(i, src, dst):
        steps.append((i, src, dst))  # -1 denotes the immutable incoming bank
        kids = children[i]
        for j, child in enumerate(kids):
            visit(child, dst, dst + int(j + 1 < len(kids)))

    visit(0, -1, 0)
    return need[0], steps


def verify(program, tape, emit, initial=1):
    """One layer. Immutable path tuples stand in for opaque recurrence values."""
    peak, steps = program
    slots = [None] * peak
    for row, src, dst in steps:
        before = (initial,) if src == -1 else slots[src]
        slots[dst] = before + (tape[row],)
        emit(row, slots[dst])  # observer only; no state retained for commit


def path(parent, last):
    if not 0 <= last < len(parent):
        raise ValueError("invalid endpoint")
    rows = []
    while True:
        rows.append(last)
        if last == 0:
            break
        if not 0 <= parent[last] < last:
            raise ValueError("invalid ancestor")
        last = parent[last]
    return rows[::-1]


def commit(parent, last, tape, initial=1):
    """Replay into a distinct output bank; return state, updates, moved rows."""
    state = (initial,)
    rows = path(parent, last)
    for row in rows:
        state += (tape[row],)
    return state, len(rows), sum(i != row for i, row in enumerate(rows))


def examples():
    return {
        "chain": (-1, *range(14)),
        "star": (-1,) + (0,) * 14,
        "fork": (-1, 0, 1, 2, 3, 2, 5),
        "comb": (-1, *range(7), *range(7)),
        "binary": (-1, *(i // 2 for i in range(14))),
    }


def report():
    print("shape n slots verify replay_max moved_max tape_B peak_B workspace_B")
    for name, parent in examples().items():
        n = len(parent)
        program = schedule(parent)
        slots, _ = program
        tape = range(n)
        verify(program, tape, lambda *_: None)
        costs = [commit(parent, i, tape) for i in tape]
        peak = 2 * BANK + slots * MATRIX + n * TAPE
        print(
            name,
            n,
            slots,
            n * LAYERS,
            max(c[1] for c in costs) * LAYERS,
            max(c[2] for c in costs),
            n * TAPE,
            peak,
            FIXED + peak,
        )


if __name__ == "__main__":
    report()
