"""Bounded causal proposal from three repeated periods. No token is trusted."""


class Ruler:
    def __init__(self, digits):
        if len(set(digits)) != 10 or len(digits) != 10:
            raise ValueError("ten distinct digit IDs required")
        self.digits = tuple(digits)
        self.decode = {t: str(i) for i, t in enumerate(digits)}

    def proposal(self, history, limit):
        if not 0 <= limit <= 15:
            raise ValueError("width")
        if not limit:
            return []
        items = []
        for t in history[-320:]:
            if t not in self.decode:
                items.append(t)
                continue
            if not items or type(items[-1]) != str:
                items.append("")
            items[-1] += self.decode[t]
        # The last emitted token may cut a multi-digit field in half.
        partial = items.pop() if items and isinstance(items[-1], str) else ""
        for period in range(3, min(80, len(items) // 3) + 1):
            a, b, c = (
                items[-3 * period : -2 * period],
                items[-2 * period : -period],
                items[-period:],
            )
            if not (a[-1] == b[-1] == c[-1]):
                continue
            if partial and type(c[0]) != str:
                continue
            fields = {}
            literals = 0
            for i, (x, y, z) in enumerate(zip(a, b, c, strict=True)):
                if type(z) == int:
                    if x != z or y != z:
                        break
                    literals += 1
                else:
                    if type(x) != str or type(y) != str or max(map(len, (x, y, z))) > 9:
                        break
                    delta = int(z) - int(y)
                    if int(y) - int(x) != delta:
                        break
                    pad = (
                        len(z)
                        if len(x) == len(y) == len(z) and x.startswith("0")
                        else 1
                    )
                    fields[i] = (int(z), delta, pad)
            else:
                if literals < 2:
                    continue
                out = []
                for repeat in range(1, 7):
                    for i, t in enumerate(c):
                        if i not in fields:
                            out.append(t)
                        else:
                            value, step, width = fields[i]
                            number = value + repeat * step
                            if not 0 <= number < 10**9:
                                return []
                            text = str(number).zfill(width)
                            if not i and repeat == 1:
                                if not text.startswith(partial):
                                    return []
                                text = text[len(partial) :]
                            out.extend(self.digits[int(d)] for d in text)
                        if len(out) >= limit:
                            return out[:limit]
        return []
