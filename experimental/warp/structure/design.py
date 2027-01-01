"""New synthetic cases, no model-generated text ever executed."""

ARMS = ("wide", "solo", "ruler", "structure")
COUNT = 48


def cases():
    names = ("amber", "cedar", "flint", "lilac", "maple", "raven", "coral", "larch")
    for i, body in enumerate(
        (
            'def read_entry(source, key):\n    if key not in source:\n        raise ValueError("entry not found")\n    return source[key].strip().lower()\n',
            'export function isReady(record) {\n  return record != null && record.status === "ready" && record.pending.length === 0;\n}\n',
            "[transport]\nmode = local\nretries = 4\nbackoff_ms = 350\n[logging]\nlevel = warn\nformat = plain\n",
            '{"name":"read_file","arguments":{"path":"src/reader/configuration.py","start":1,"end":120}}\n',
        )
    ):
        yield (
            "copy",
            i,
            "Original:\n"
            + body
            + "\nRepeat the original verbatim below.\nCopy:\n"
            + body[:25],
        )
    for i, fmt in enumerate(
        (
            'def load_{0}(self, path):\n    return self.storage.read(path, namespace="{0}", validate=True)\n\n',
            '{{"item":"{0}","status":"enabled","retry":false,"policy":"local-only"}}\n',
            '<tool_call>{{"name":"read_file","arguments":{{"path":"lib/{0}.py"}}}}</tool_call>\n',
            "  - id: {0}\n    options:\n      enabled: true\n      timeout: 30\n    label: {0}\n",
        )
    ):
        yield (
            "fields",
            i,
            "".join(fmt.format(k) for k in names[:5])
            + fmt.format(names[5]).split(names[5])[0]
            + names[5],
        )
    for i, fmt in enumerate(
        (
            "record {0}: status active\n",
            "  test_case_{0}: accepted\n",
            "event[{0}] = schedule({0});\n",
            "Line {0} | next | pending\n",
        )
    ):
        yield (
            "boundary",
            i,
            "Print exactly ten lines then summarize the result in English.\n"
            + "".join(fmt.format(k) for k in range(1, 10)),
        )
    for i, text in enumerate(
        (
            "Explain why an apparently healthy apple tree might not produce fruit in its third season.\n",
            'def merge_events_by_timestamp(left, right):\n    """Prefer the left event when timestamps tie."""\n',
            "La pendiente del sendero cambiaba de manera abrupta al llegar al viejo puente, donde",
            "A forgotten ticket inside the envelope gave the conductor an idea. He turned and",
        )
    ):
        yield "irregular", i, text
