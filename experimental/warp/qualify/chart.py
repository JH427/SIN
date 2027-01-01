"""Draw paired savings and 95% prompt intervals without chart dependencies."""

from .report import ROOT, SIZES, summary

LABELS = {
    "language": "Multilingual",
    "code": "Code",
    "structured": "Records",
    "tail": "Library modules",
}


def chart():
    data = [summary(k) for k in SIZES]
    lines = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 470" role="img" aria-labelledby="heading explainer">
<title id="heading">CASCADE Wide vs IGNITION: paired latency reduction</title>
<desc id="explainer">Each point is the median across prompt medians. Lines span the prompt-resampled 95% interval. Positive means faster. Only the library module cohort has 200 inputs.</desc>
<rect width="960" height="470" rx="14" fill="#101925"/>
<g font-family="system-ui,sans-serif" fill="#ebf5ff">"""
    ]

    def label(x, y, s, size=15, fill="#b3c5d8", anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{s}</text>'
        )

    def x(v):
        return round(286 + 66 * v, 2)

    label(28, 42, "CASCADE Wide   /   Qwen4 · time saved vs IGNITION", 24, "#ffffff")
    label(
        28,
        74,
        "Radeon 8060S     •     no prefix reuse     •     5 timed pairs per prompt",
    )
    colors = ["#6fbbff", "#68e1b2"]
    label(680, 74, "● First ID", 16, colors[0])
    label(805, 74, "● Full call", 16, colors[1])
    for v in range(-1, 9):
        color = {0: "#adc0cc", 5: "#ffba55"}.get(v, "#2a3d50")
        label(x(v), 111, f"{v}%", 13, "#ffba55" if v == 5 else "#a8bdd2", "middle")
        lines.append(
            f'<path d="M{x(v)} 120 V388" stroke="{color}" stroke-dasharray="{4 if v == 5 else 0}"/>'
        )
    for i, r in enumerate(data):
        y = 144 + 67 * i
        n, count = SIZES[r["name"]]
        label(28, y + 5, LABELS[r["name"]], 18, "#e8f2ff")
        label(28, y + 26, f"{n} inputs · {count} out", 14)
        for j, k in enumerate(("first", "wall")):
            mid = y + j * 21
            color = colors[j]
            m = r[k]["saving"]
            lo, hi = r[k]["ci"]
            if not -1 < lo <= m <= hi < 8:
                raise ValueError("axis limits")
            lines.append(
                f'<path d="M{x(lo)} {mid} H{x(hi)} M{x(lo)} {mid - 4} v8 M{x(hi)} {mid - 4} v8" fill="none" stroke="{color}" stroke-width="2"/><circle cx="{x(m)}" cy="{mid}" r="5" fill="{color}"/>'
            )
            label(916, mid + 5, f"{m:+.2f}%", 16, color, "end")
    label(
        28,
        420,
        "Median paired savings · whiskers: 95% prompt bootstrap · dashed: 5% full-call threshold",
    )
    label(
        28,
        447,
        "Experimental fixed lengths. Different workloads and output budgets. Not a general decode or task-success score.",
        14,
    )
    return "\n".join(lines + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT.parents[2] / "assets/warp-qualification.svg").write_text(chart())
