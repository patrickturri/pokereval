"""Dependency-free SVG line chart for the tabular self-play convergence curve.

Renders exploitability (of the time-average policy) vs. training step as a
self-contained SVG string — no matplotlib, no runtime deps — so the committed
artifact in ``docs/assets/`` stays reproducible from a clean clone. Reference
lines mark the uniform-random start, the collapsed Phase-2 RLVR policy, and the
Nash floor, so a viewer reads the whole story off one picture.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReferenceLine:
    """A horizontal annotation (dashed) at a fixed exploitability value."""

    value: float
    label: str
    color: str


# The three fixed reference levels the offline result is told against.
DEFAULT_REFERENCES = (
    ReferenceLine(2.37, "uniform random (canonical)", "#94a3b8"),
    ReferenceLine(1.75, "collapsed Phase-2 RLVR", "#f97316"),
    ReferenceLine(0.0, "Nash (solved)", "#22c55e"),
)


def _fmt(x: float) -> str:
    """Compact fixed-precision number for SVG coordinates (avoids 1.7000000002)."""
    return f"{x:.2f}".rstrip("0").rstrip(".")


def render_curve_svg(
    steps: list[int],
    exploitability: list[float],
    *,
    references: tuple[ReferenceLine, ...] = DEFAULT_REFERENCES,
    width: int = 720,
    height: int = 420,
    title: str = "Tabular self-play: exploitability of the time-average policy",
) -> str:
    """Return an SVG document (string) plotting ``exploitability`` vs ``steps``.

    ``steps`` and ``exploitability`` must be equal-length and non-empty. The
    y-axis spans ``[0, y_max]`` where ``y_max`` covers both the curve and every
    reference line (with a small headroom), so nothing is clipped.
    """
    if len(steps) != len(exploitability):
        raise ValueError("steps and exploitability must be the same length")
    if not steps:
        raise ValueError("need at least one point to render a curve")

    pad_l, pad_r, pad_t, pad_b = 64, 210, 48, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_min, x_max = min(steps), max(steps)
    x_span = (x_max - x_min) or 1
    y_top = max([*exploitability, *(r.value for r in references)]) * 1.08 or 1.0

    def sx(step: int) -> float:
        return pad_l + (step - x_min) / x_span * plot_w

    def sy(val: float) -> float:
        return pad_t + (1.0 - val / y_top) * plot_h

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, sans-serif">'
    )
    parts.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    parts.append(
        f'<text x="{pad_l}" y="26" font-size="16" font-weight="600" '
        f'fill="#0f172a">{title}</text>'
    )

    # y grid + ticks (0 .. y_top in 4 steps)
    for i in range(5):
        val = y_top * i / 4
        y = sy(val)
        parts.append(
            f'<line x1="{pad_l}" y1="{_fmt(y)}" x2="{pad_l + plot_w}" y2="{_fmt(y)}" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{_fmt(y + 4)}" font-size="11" '
            f'fill="#64748b" text-anchor="end">{val:.2f}</text>'
        )

    # axes
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        f'stroke="#cbd5e1" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
        f'y2="{pad_t + plot_h}" stroke="#cbd5e1" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w / 2}" y="{height - 12}" font-size="12" '
        f'fill="#475569" text-anchor="middle">training step</text>'
    )
    parts.append(
        f'<text x="16" y="{pad_t + plot_h / 2}" font-size="12" fill="#475569" '
        f'text-anchor="middle" transform="rotate(-90 16 {pad_t + plot_h / 2})">'
        f'exploitability vs CFR (mixed)</text>'
    )

    # x ticks (start / mid / end)
    for step in (x_min, (x_min + x_max) // 2, x_max):
        x = sx(step)
        parts.append(
            f'<text x="{_fmt(x)}" y="{pad_t + plot_h + 20}" font-size="11" '
            f'fill="#64748b" text-anchor="middle">{step}</text>'
        )

    # reference lines + right-hand labels
    for ref in references:
        y = sy(ref.value)
        parts.append(
            f'<line x1="{pad_l}" y1="{_fmt(y)}" x2="{pad_l + plot_w}" y2="{_fmt(y)}" '
            f'stroke="{ref.color}" stroke-width="1.5" stroke-dasharray="5 4"/>'
        )
        parts.append(
            f'<text x="{pad_l + plot_w + 10}" y="{_fmt(y + 4)}" font-size="11.5" '
            f'fill="{ref.color}">{ref.label} ({ref.value:.2f})</text>'
        )

    # the curve
    pts = " ".join(f"{_fmt(sx(s))},{_fmt(sy(v))}" for s, v in zip(steps, exploitability))
    parts.append(
        f'<polyline points="{pts}" fill="none" stroke="#2563eb" stroke-width="2.5" '
        f'stroke-linejoin="round"/>'
    )
    # endpoint dots + value labels
    for step, val, anchor in (
        (steps[0], exploitability[0], "start"),
        (steps[-1], exploitability[-1], "end"),
    ):
        parts.append(
            f'<circle cx="{_fmt(sx(step))}" cy="{_fmt(sy(val))}" r="3.5" fill="#2563eb"/>'
        )
    parts.append(
        f'<text x="{_fmt(sx(steps[-1]))}" y="{_fmt(sy(exploitability[-1]) - 10)}" '
        f'font-size="12" font-weight="600" fill="#2563eb" text-anchor="end">'
        f'{exploitability[-1]:.2f}</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)
