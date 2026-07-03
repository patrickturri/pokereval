"""Dependency-free SVG renderer for the self-play exploitability curve.

The tabular self-play loop records an ``eval_curve`` — the mixed exploitability
(vs the CFR solver) of the time-average policy, sampled every ``eval_every``
steps. Plotting that trajectory is the credential-free money shot: exploitability
*descending* over self-play iterations, the inverse of the Phase-2 RLVR collapse
where per-decision optimization pushed it *up*.

This module renders that curve to a standalone SVG with **no matplotlib / plotly
dependency** — the repo stays dependency-light and the artifact regenerates from a
clean clone with nothing beyond the offline stack. The SVG is self-contained
(inline styles, no external fonts) so it renders inline in GitHub Markdown.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RefLine:
    """A labeled horizontal reference line (e.g. the Nash floor)."""

    y: float
    label: str
    color: str


# Reference levels the descent is measured against. Kept here (not hard-coded in
# the renderer) so callers can tweak/extend them and tests can assert on them.
COLLAPSED_RLVR_EXPLOITABILITY = 1.75  # Phase-2 collapsed policy (docs/phase2-findings.md)
NASH_EXPLOITABILITY = 0.0


def _fmt(x: float) -> str:
    """Compact fixed-point number for SVG coordinates (avoids 1e-05 noise)."""
    return f"{x:.2f}".rstrip("0").rstrip(".") if x != int(x) else str(int(x))


def render_curve_svg(
    steps: list[int],
    exploitability: list[float],
    *,
    before: float | None = None,
    ref_lines: list[RefLine] | None = None,
    width: int = 720,
    height: int = 420,
    title: str = "Self-play drives exploitability down (tabular, offline)",
    subtitle: str = "Leduc mixed exploitability vs CFR · time-average policy",
) -> str:
    """Render an exploitability-vs-step line chart to an SVG string.

    ``steps``/``exploitability`` are the recorded curve (equal length, >=1
    point). ``before`` is the pre-training (uniform) exploitability, drawn as the
    curve's starting anchor at x=0 so the drop from the uniform baseline is
    visible. ``ref_lines`` default to the collapsed-RLVR and Nash levels.
    """
    if len(steps) != len(exploitability):
        raise ValueError("steps and exploitability must be the same length")
    if not steps:
        raise ValueError("need at least one curve point to render")
    if ref_lines is None:
        ref_lines = [
            RefLine(COLLAPSED_RLVR_EXPLOITABILITY, "collapsed RLVR (1.75)", "#d9534f"),
            RefLine(NASH_EXPLOITABILITY, "Nash (0.0)", "#5cb85c"),
        ]

    # Anchor the curve at x=0 with the pre-training value, so the plotted line
    # tells the whole before→after story in one stroke.
    xs = list(steps)
    ys = list(exploitability)
    if before is not None:
        xs = [0] + [s + 1 for s in steps]  # +1: eval at step index i is after (i+1) updates
        ys = [before] + ys

    pad_l, pad_r, pad_t, pad_b = 64, 150, 56, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    x_min, x_max = 0, max(xs)
    all_y = ys + [r.y for r in ref_lines]
    y_min = min(0.0, min(all_y))
    y_max = max(all_y) * 1.08
    x_span = (x_max - x_min) or 1
    y_span = (y_max - y_min) or 1

    def px(x: float) -> float:
        return pad_l + (x - x_min) / x_span * plot_w

    def py(y: float) -> float:
        return pad_t + (1 - (y - y_min) / y_span) * plot_h

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="-apple-system,Segoe UI,Roboto,sans-serif">'
    )
    parts.append(f'<rect width="{width}" height="{height}" fill="#ffffff"/>')
    parts.append(
        f'<text x="{pad_l}" y="26" font-size="17" font-weight="700" fill="#1a1a1a">{title}</text>'
    )
    parts.append(
        f'<text x="{pad_l}" y="44" font-size="12" fill="#666">{subtitle}</text>'
    )

    # y grid + axis labels
    n_ticks = 5
    for i in range(n_ticks + 1):
        yval = y_min + y_span * i / n_ticks
        yy = py(yval)
        parts.append(
            f'<line x1="{pad_l}" y1="{_fmt(yy)}" x2="{pad_l + plot_w}" y2="{_fmt(yy)}" '
            f'stroke="#eee" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 10}" y="{_fmt(yy + 4)}" font-size="11" fill="#999" '
            f'text-anchor="end">{yval:.2f}</text>'
        )
    # axis titles
    parts.append(
        f'<text x="{pad_l + plot_w / 2}" y="{height - 12}" font-size="12" fill="#666" '
        f'text-anchor="middle">self-play step</text>'
    )
    parts.append(
        f'<text x="16" y="{pad_t + plot_h / 2}" font-size="12" fill="#666" '
        f'text-anchor="middle" transform="rotate(-90 16 {_fmt(pad_t + plot_h / 2)})">'
        f'exploitability vs CFR</text>'
    )
    # x tick labels (first + last)
    for xv in (x_min, x_max):
        parts.append(
            f'<text x="{_fmt(px(xv))}" y="{pad_t + plot_h + 20}" font-size="11" '
            f'fill="#999" text-anchor="middle">{int(xv)}</text>'
        )

    # reference lines
    for r in ref_lines:
        if not (y_min <= r.y <= y_max):
            continue
        yy = py(r.y)
        parts.append(
            f'<line x1="{pad_l}" y1="{_fmt(yy)}" x2="{pad_l + plot_w}" y2="{_fmt(yy)}" '
            f'stroke="{r.color}" stroke-width="1.5" stroke-dasharray="5 4" opacity="0.8"/>'
        )
        parts.append(
            f'<text x="{pad_l + plot_w + 8}" y="{_fmt(yy + 4)}" font-size="11" '
            f'fill="{r.color}">{r.label}</text>'
        )

    # the curve
    pts = " ".join(f"{_fmt(px(x))},{_fmt(py(y))}" for x, y in zip(xs, ys))
    parts.append(
        f'<polyline points="{pts}" fill="none" stroke="#2c6fbb" stroke-width="2.5" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for x, y in zip(xs, ys):
        parts.append(f'<circle cx="{_fmt(px(x))}" cy="{_fmt(py(y))}" r="2.6" fill="#2c6fbb"/>')

    # endpoint annotations
    parts.append(
        f'<text x="{_fmt(px(xs[0]) + 6)}" y="{_fmt(py(ys[0]) - 8)}" font-size="11" '
        f'font-weight="600" fill="#2c6fbb">start {ys[0]:.2f}</text>'
    )
    parts.append(
        f'<text x="{_fmt(px(xs[-1]) - 6)}" y="{_fmt(py(ys[-1]) - 10)}" font-size="11" '
        f'font-weight="600" fill="#2c6fbb" text-anchor="end">{ys[-1]:.2f}</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)
