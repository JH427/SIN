"""Keep target mistakes visible next to per-request speed changes."""

from pathlib import Path

from .rewrite import COUNT, FILES
from .score import records, score


def render():
    data = score(records())
    rows = []
    rows.append(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 520" font-family="sans-serif" fill="#e3edf7">'
    )
    rows.append('<rect width="940" height="520" rx="8" fill="#101a27"/>')

    def label(x, y, value, size=17):
        rows.append(f'<text x="{x}" y="{y}" font-size="{size}">{value}</text>')

    label(28, 40, "RULER II    /    Qwen4 · source rewrite screen", 26)
    label(
        28,
        73,
        "Full time saved vs RULER I, including misses. All generated IDs matched serial Quad.",
    )
    label(28, 112, "SIN excerpt")
    label(255, 112, "Paired full saving")
    label(700, 112, "Rename prefix / 64 IDs")
    scale = 175 / max(1, max(abs(d) for d, _, _ in data))
    for i, (name, (delta, prefix, _)) in enumerate(zip(FILES, data, strict=True)):
        y = 143 + i * 29
        pos = delta * scale
        label(28, y, name)
        color = "#63dabc" if delta > 0 else "#fa947e"
        rows.append(
            f'<rect x="{430 + min(0, pos):.1f}" y="{y - 14}" width="{abs(pos):.1f}" height="14" fill="{color}"/>'
        )
        label(617, y, f"{delta:+.1f}%")
        label(708, y, f"{prefix} / {COUNT}")
        label(805, y, "exact" if prefix == COUNT else "mismatch")
    rows.append('<path d="M430 123V470" stroke="#9db0c2"/>')
    label(
        28,
        497,
        "Partial text continuations only. Matching the model is not the same as completing an edit.",
        16,
    )
    rows.append("</svg>")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    (Path(__file__).resolve().parents[3] / "assets/structure.svg").write_text(render())
