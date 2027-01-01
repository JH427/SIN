from ..structure.design import cases
from ..structure.rewrite import FILES

ARMS = ("structure", "mutation", "fusion", "both")
COUNT = 64


def requests():
    for path in FILES:
        yield "rename", path
    for group, i, text in cases():
        if i in (0, 2):
            yield group, text
