"""CPU oracle for the four-per-wave shortlist partition."""


def bucket(token, striped=False):
    if type(token) is not int or not 0 <= token < 248320:
        raise ValueError("invalid vocabulary ID")
    local = token % 65536
    start = local // 256 * 256 + local % 8 if striped else local // 32 * 32
    stride = 8 if striped else 1
    return [
        base + i * stride for base in range(start, 248320, 65536) for i in range(32)
    ]
