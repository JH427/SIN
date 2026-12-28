"""Host-side Qwen validation shared by the loader and HTTP adapter."""


def require(ok, message):
    if not ok:
        raise ValueError(message)
