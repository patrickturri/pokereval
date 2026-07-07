"""Empirical convergence of the CFR / CFR+ Nash solver.

[`solver-validation.md`](../../../docs/solver-validation.md) pins the solver to
Kuhn's *closed-form* equilibrium at a single, large iteration count (8000). That
proves the solver lands on the right answer, but says nothing about *how* it
gets there. This module measures the other half of the correctness story — the
**convergence trajectory**: exploitability as a function of iteration count.

Two claims are made checkable here, both credential-free and offline:

1. **CFR converges to Nash.** Vanilla CFR's average policy has exploitability
   bounded by ``O(1/sqrt(T))`` (Zinkevich, Johanson, Bowling & Piccione,
   *Regret Minimization in Games with Incomplete Information*, NeurIPS 2007), so
   exploitability must decay toward the Nash floor of 0 as iterations grow. The
   measured curve confirms it on both Kuhn (analytic floor = 0) and Leduc.

2. **CFR+ is materially faster.** ``nash.py`` claims CFR+ (Tammelin, *Solving
   Large Imperfect Information Games Using CFR+*, 2014) reaches a given
   exploitability in "~5x fewer iterations." :func:`speedup_to_target` turns that
   assertion into a measured number.

The solver is stepped **incrementally** — one solver instance advanced through
the whole schedule — so a doubling schedule up to ``T`` costs ``T`` iterations
total, not the sum of every checkpoint.

Public API
----------
convergence_curve(variant, method="cfr", schedule=None) -> list[ConvergencePoint]
    Exploitability of the average policy at each iteration count in ``schedule``.

iterations_to_target(curve, target) -> int | None
    First checkpoint in ``curve`` whose exploitability <= ``target`` (or None).

speedup_to_target(baseline, faster, target) -> float | None
    ``iterations_to_target(baseline)/iterations_to_target(faster)`` — how many
    fewer iterations ``faster`` needs to reach ``target``.

render_convergence_svg(curves, ...) -> str
    A dependency-free log-log SVG of one or more convergence curves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pokereval.interface.types import GameVariant

# Doubling schedule: cheap incremental stepping means the whole curve costs only
# `max(schedule)` solver iterations. 512 already resolves the CFR/CFR+ gap on
# both variants while keeping the OpenSpiel-marked test fast (~a few seconds).
DEFAULT_SCHEDULE: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

# Iteration-count -> checkpoints, keeps the y-axis off log(0).
_EPS = 1e-9


@dataclass(frozen=True)
class ConvergencePoint:
    """Exploitability of the average policy after ``iterations`` solver steps."""

    iterations: int
    exploitability: float


def convergence_curve(
    variant: GameVariant,
    method: str = "cfr",
    schedule: tuple[int, ...] | list[int] | None = None,
) -> list[ConvergencePoint]:
    """Measure exploitability vs. iteration count for one solver method.

    A single solver instance is advanced through the sorted schedule and its
    average-policy exploitability is recorded at each checkpoint, so the total
    solver work is ``max(schedule)`` iterations regardless of how many
    checkpoints are requested.

    Parameters
    ----------
    variant:
        The GameVariant to solve (KUHN or LEDUC).
    method:
        ``"cfr"`` (vanilla) or ``"cfr+"`` — passed straight to the solver factory
        in :mod:`pokereval.solver.nash`.
    schedule:
        Strictly-increasing iteration counts to checkpoint at. Defaults to
        :data:`DEFAULT_SCHEDULE`. Must be positive and sorted.

    Returns
    -------
    list[ConvergencePoint]
        One point per checkpoint, in schedule order.
    """
    sched = list(DEFAULT_SCHEDULE if schedule is None else schedule)
    if not sched:
        raise ValueError("schedule must be non-empty")
    if any(a <= 0 for a in sched):
        raise ValueError("schedule iteration counts must be positive")
    if any(b <= a for a, b in zip(sched, sched[1:])):
        raise ValueError("schedule must be strictly increasing")

    # Deferred so the module imports without OpenSpiel (pure helpers stay usable).
    from pokereval.engine.kuhn_leduc import load_game
    from pokereval.solver.nash import _make_solver, nash_exploitability

    game = load_game(variant)
    solver = _make_solver(game, method)

    curve: list[ConvergencePoint] = []
    done = 0
    for target in sched:
        while done < target:
            solver.evaluate_and_update_policy()
            done += 1
        expl = nash_exploitability(game, solver.average_policy())
        curve.append(ConvergencePoint(iterations=target, exploitability=expl))
    return curve


def iterations_to_target(
    curve: list[ConvergencePoint],
    target: float,
) -> int | None:
    """Return the first checkpoint whose exploitability is at or below ``target``.

    ``None`` if the curve never reaches ``target`` within its schedule — a signal
    to extend the schedule rather than a silently-wrong small number.
    """
    for point in curve:
        if point.exploitability <= target:
            return point.iterations
    return None


def speedup_to_target(
    baseline: list[ConvergencePoint],
    faster: list[ConvergencePoint],
    target: float,
) -> float | None:
    """How many fewer iterations ``faster`` needs than ``baseline`` to reach
    ``target`` exploitability: ``iters(baseline) / iters(faster)``.

    ``None`` if *either* curve fails to reach ``target`` (the ratio would be
    undefined / misleading).
    """
    base_iters = iterations_to_target(baseline, target)
    fast_iters = iterations_to_target(faster, target)
    if base_iters is None or fast_iters is None:
        return None
    return base_iters / fast_iters


# --------------------------------------------------------------------------- #
# Dependency-free log-log SVG renderer (no matplotlib / plotly).
# --------------------------------------------------------------------------- #

# Colorblind-safe, distinguishable in light and dark: Okabe-Ito blue / vermilion.
_SERIES_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


def _log10_floor(expl: float) -> float:
    return math.log10(max(expl, _EPS))


def render_convergence_svg(
    curves: dict[str, list[ConvergencePoint]],
    *,
    title: str = "CFR convergence",
    width: int = 640,
    height: int = 400,
) -> str:
    """Render one or more convergence curves as a self-contained log-log SVG.

    Both axes are logarithmic: iterations on a log-2-friendly log-x axis and
    exploitability on a log-10 y axis, the natural frame for an ``O(1/sqrt(T))``
    decay (it shows up as a straight-ish downward line). The SVG inlines its own
    styles so it renders in GitHub Markdown with no external assets.

    Parameters
    ----------
    curves:
        Mapping of series label -> convergence curve. Each curve must be
        non-empty; all points must have positive iteration counts.
    title:
        Chart title.
    width, height:
        SVG canvas size in pixels.
    """
    if not curves:
        raise ValueError("need at least one curve to render")
    for label, curve in curves.items():
        if not curve:
            raise ValueError(f"curve {label!r} is empty")

    pad_l, pad_r, pad_t, pad_b = 64, 16, 40, 48
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_pts = [p for curve in curves.values() for p in curve]
    xs = [p.iterations for p in all_pts]
    x_lo, x_hi = math.log2(min(xs)), math.log2(max(xs))
    ys = [_log10_floor(p.exploitability) for p in all_pts]
    y_lo, y_hi = min(ys), max(ys)
    # Guard against degenerate (single-x or flat) ranges.
    x_span = (x_hi - x_lo) or 1.0
    y_span = (y_hi - y_lo) or 1.0

    def sx(iters: int) -> float:
        return pad_l + (math.log2(iters) - x_lo) / x_span * plot_w

    def sy(expl: float) -> float:
        # Larger exploitability -> higher on the y axis (smaller pixel y).
        return pad_t + (y_hi - _log10_floor(expl)) / y_span * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'font-family="system-ui,sans-serif" font-size="12">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width / 2:.0f}" y="22" text-anchor="middle" '
        f'font-size="15" font-weight="600">{_esc(title)}</text>',
    ]

    # Y grid + labels at each integer power of ten within range.
    y_top = math.ceil(y_hi)
    y_bot = math.floor(y_lo)
    for e in range(y_bot, y_top + 1):
        yy = sy(10 ** e)
        if not (pad_t - 1 <= yy <= pad_t + plot_h + 1):
            continue
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + plot_w}" y2="{yy:.1f}" '
            f'stroke="#e6e6e6" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" '
            f'fill="#555">1e{e}</text>'
        )

    # X labels at each power-of-two checkpoint present in the union of curves.
    x_ticks = sorted({p.iterations for p in all_pts})
    for it in x_ticks:
        xx = sx(it)
        parts.append(
            f'<text x="{xx:.1f}" y="{pad_t + plot_h + 18:.0f}" text-anchor="middle" '
            f'fill="#555">{it}</text>'
        )

    # Axis titles.
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.0f}" y="{height - 6}" text-anchor="middle" '
        f'fill="#333">CFR iterations (log2)</text>'
    )
    parts.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.0f}" text-anchor="middle" fill="#333" '
        f'transform="rotate(-90 14 {pad_t + plot_h / 2:.0f})">exploitability (log10)</text>'
    )

    # Series polylines + a legend.
    legend_y = pad_t + 4
    for i, (label, curve) in enumerate(curves.items()):
        color = _SERIES_COLORS[i % len(_SERIES_COLORS)]
        pts = " ".join(f"{sx(p.iterations):.1f},{sy(p.exploitability):.1f}" for p in curve)
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>'
        )
        for p in curve:
            parts.append(
                f'<circle cx="{sx(p.iterations):.1f}" cy="{sy(p.exploitability):.1f}" '
                f'r="2.5" fill="{color}"/>'
            )
        ly = legend_y + i * 18
        parts.append(
            f'<rect x="{pad_l + plot_w - 120}" y="{ly - 9}" width="12" height="12" '
            f'fill="{color}"/>'
        )
        parts.append(
            f'<text x="{pad_l + plot_w - 104}" y="{ly + 1}" fill="#333">{_esc(label)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
