"""One discarded round, balanced order and equal arm counts per fixture."""

LENGTHS = (
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    12,
    15,
    16,
    19,
    24,
    31,
    32,
    40,
    47,
    64,
    72,
    89,
    112,
    127,
    128,
    3,
)
ARMS = ("wide", "octave", "relay", "breeze")


def order(i, t, arms=ARMS):
    return tuple(arms[(i + max(0, t - 1) + k) % 4] for k in (0, 1, 3, 2))


def workloads():
    return [
        (24, 24),
        (31, 24),
        (128, 12),
        (256, 12),
        (29, 24),
        (48, 24),
        (96, 12),
        (192, 12),
        (27, 24),
        (40, 24),
        (128, 12),
        (256, 12),
    ]
