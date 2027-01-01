"""Show edit correctness separately from matching the model's decisions."""

from pathlib import Path
from statistics import median

from ..structure.rewrite import FILES
from .report import audit, records
from .transfer import COUNT, TASKS


def render():
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 570" font-family="sans-serif" fill="#e3edf7">',
        '<rect width="1080" height="570" rx="8" fill="#101a27"/>',
    ]

    def label(x, y, v, size=16, color="#e3edf7"):
        rows.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{v}</text>'
        )

    label(
        28,
        41,
        "RULER III    /    time saved vs RULER II on partial source rewrites",
        26,
    )
    label(
        28,
        74,
        "Qwen4 · paired whole-call savings, including mistakes. Prefix = IDs correct before first rename error.",
        18,
    )
    groups = (audit(records("screen"))[:12], audit(records("transfer"), True))

    def gain(r):
        return median(100 * (1 - t["mutation"] / t["structure"]) for t in r[-1])

    scale = 92 / max(1, max(abs(gain(r)) for group in groups for r in group))
    for col, group in enumerate(groups):
        x = 26 + 535 * col
        label(x, 117, "Python   /   replay" if not col else "C++   /   transfer", 19)
        label(x + 370, 117, "Full")
        label(x + 449, 117, "Prefix")
        for i, r in enumerate(group):
            _, prefix, _, _ = r
            y = 151 + i * 31
            delta = gain(r)
            bar = scale * delta
            label(x, y, TASKS[i][0] if col else FILES[i])
            color = "#74e1c9" if delta >= 0 else "#ff967a"
            rows.append(
                f'<rect x="{x + 267 + min(bar, 0):.1f}" y="{y - 13}" width="{abs(bar):.1f}" height="13" fill="{color}"/>'
            )
            label(x + 370, y, f"{delta:+.1f}%", 16, color)
            n = COUNT if col else 64
            label(
                x + 450, y, f"{prefix}/{n}", 16, "#e3edf7" if prefix == n else "#ffbd77"
            )
        rows.append(f'<path d="M{x + 267} 130V502" stroke="#758795"/>')
    label(
        28,
        542,
        "One repository. Both policies matched serial inference. Neither changed the model’s edit accuracy.",
        17,
    )
    return "\n".join([*rows, "</svg>", ""])


if __name__ == "__main__":
    (Path(__file__).resolve().parents[3] / "assets/mutation.svg").write_text(render())
