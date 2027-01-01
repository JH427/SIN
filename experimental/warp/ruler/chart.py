"""Render audited paired savings, including every loss, without dependencies."""

from pathlib import Path

from .report import PILOT, TRIAL, audit, records, summary


def render():
    trial = audit(records("trial"), TRIAL, 6)
    pilot = audit(records("pilot"), PILOT, 5)
    s = summary(trial)
    rows = []

    def text(x, y, v, size=18, color="#dce8f3", weight=400):
        rows.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}">{v}</text>'
        )

    def rect(x, y, w, h, c):
        rows.append(
            f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{h}" fill="{c}" rx="2"/>'
        )

    def saving(key, case):
        return summary({key: case})["saving"]

    gains = sorted(saving(k, v) for k, v in trial.items())
    lo, hi = s["ci"]
    rect(0, 0, 1000, 500, "#101a27")
    text(38, 46, "RULER   /   Qwen4 35B   ·   Strix Halo", 26, weight=700)
    text(
        38,
        80,
        "Full-call time saved vs Wide  ·  30 synthetic formats  ·  96 output IDs  ·  no prefix reuse",
    )
    text(38, 128, f"{s['saving']:+.2f}% median", 26, "#65e2c2", 700)
    text(38, 159, f"95% interval  [{lo:+.2f}, {hi:+.2f}]%")
    text(38, 195, f"{s['wins']}/30 faster  ·  sorted by paired saving", 16)
    low = min(-2, min(gains))
    high = max(2, max(gains))
    scale = 196 / (high - low)
    zero = 215 + high * scale
    rect(38, zero, 527, 1, "#7291a8")
    for i, v in enumerate(gains):
        rect(
            39 + i * 17.5,
            min(zero, zero - v * scale),
            13,
            max(0.6, abs(v) * scale),
            "#65e2c2" if v > 0 else "#ff997e",
        )
    text(38, 438, f"Range   {min(gains):+.2f}%   to   {max(gains):+.2f}%", 16)
    text(605, 128, "Separate pilot", 23, weight=700)
    text(605, 159, "Workload           ", 16)
    text(760, 159, "IDs/s", 16)
    text(899, 159, "Full", 16)
    for i, (k, case) in enumerate(pilot.items()):
        q = summary({k: case})
        y = 195 + i * 34
        v = q["saving"]
        text(605, y, k)
        text(760, y, f"{q['wide']['decode']:.0f} → {q['ruler']['decode']:.0f}")
        text(899, y, f"{v:+.2f}%", 17, "#65e2c2" if v > 0 else "#ff997e")
    text(
        38,
        474,
        "IDs/s excludes first ID. Full includes prefill and rejected proposals. No general speed claim.",
        17,
        "#b8cedf",
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 500" font-family="sans-serif">\n'
        + "\n".join(rows)
        + "\n</svg>\n"
    )


if __name__ == "__main__":
    (Path(__file__).resolve().parents[3] / "assets/ruler.svg").write_text(render())
