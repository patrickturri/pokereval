"""Tests for the CFR / CFR+ convergence measurement and its SVG renderer.

Pure-Python tests (schedule validation, target lookups, speedup arithmetic, SVG
well-formedness) run without OpenSpiel. The solver-behavior tests — CFR decays
toward the Nash floor and CFR+ is faster — are ``@pytest.mark.openspiel`` and
skip when ``pyspiel`` is unavailable.
"""

from xml.dom import minidom

import pytest

from pokereval.interface.types import GameVariant
from pokereval.solver.convergence import (
    DEFAULT_SCHEDULE,
    ConvergencePoint,
    convergence_curve,
    iterations_to_target,
    render_convergence_svg,
    speedup_to_target,
)


def _curve(pairs) -> list[ConvergencePoint]:
    return [ConvergencePoint(iterations=i, exploitability=e) for i, e in pairs]


# --------------------------------------------------------------------------- #
# Pure-Python: target lookup + speedup arithmetic.
# --------------------------------------------------------------------------- #

def test_iterations_to_target_returns_first_checkpoint_at_or_below():
    curve = _curve([(1, 0.5), (2, 0.2), (4, 0.05), (8, 0.01)])
    # 0.05 is exactly the third checkpoint's value (<=, not <).
    assert iterations_to_target(curve, 0.05) == 4
    assert iterations_to_target(curve, 0.2) == 2
    assert iterations_to_target(curve, 0.5) == 1


def test_iterations_to_target_none_when_never_reached():
    curve = _curve([(1, 0.5), (2, 0.2), (4, 0.1)])
    assert iterations_to_target(curve, 0.001) is None


def test_speedup_is_ratio_of_iterations():
    cfr = _curve([(1, 0.5), (64, 0.05), (256, 0.005)])
    cfrp = _curve([(1, 0.5), (32, 0.005)])
    # CFR reaches 0.005 at 256, CFR+ at 32 -> 8x.
    assert speedup_to_target(cfr, cfrp, 0.005) == pytest.approx(8.0)


def test_speedup_none_when_either_curve_misses_target():
    reaches = _curve([(1, 0.5), (2, 0.001)])
    misses = _curve([(1, 0.5), (2, 0.1)])
    assert speedup_to_target(reaches, misses, 0.001) is None
    assert speedup_to_target(misses, reaches, 0.001) is None


# --------------------------------------------------------------------------- #
# Pure-Python: schedule validation (raised before any OpenSpiel import).
# --------------------------------------------------------------------------- #

def test_convergence_curve_rejects_empty_schedule():
    with pytest.raises(ValueError, match="non-empty"):
        convergence_curve(GameVariant.KUHN, "cfr", [])


def test_convergence_curve_rejects_non_increasing_schedule():
    with pytest.raises(ValueError, match="strictly increasing"):
        convergence_curve(GameVariant.KUHN, "cfr", [1, 2, 2, 4])


def test_convergence_curve_rejects_non_positive_schedule():
    with pytest.raises(ValueError, match="positive"):
        convergence_curve(GameVariant.KUHN, "cfr", [0, 1, 2])


# --------------------------------------------------------------------------- #
# Pure-Python: SVG renderer.
# --------------------------------------------------------------------------- #

def test_render_svg_is_well_formed_xml_with_one_polyline_per_series():
    svg = render_convergence_svg(
        {"CFR": _curve([(1, 0.5), (2, 0.2), (4, 0.05)]),
         "CFR+": _curve([(1, 0.5), (2, 0.1), (4, 0.01)])},
        title="test",
    )
    doc = minidom.parseString(svg)
    assert doc.documentElement.tagName == "svg"
    assert len(doc.getElementsByTagName("polyline")) == 2
    # The two series labels appear as legend text.
    text = svg
    assert "CFR" in text and "CFR+" in text and "test" in text


def test_render_svg_escapes_title():
    svg = render_convergence_svg({"a": _curve([(1, 0.5)])}, title="x <b> & y")
    assert "&lt;b&gt;" in svg and "&amp;" in svg
    minidom.parseString(svg)  # still valid XML


def test_render_svg_handles_single_point_curve():
    # Degenerate x/y range must not divide by zero.
    svg = render_convergence_svg({"a": _curve([(4, 0.02)])})
    minidom.parseString(svg)


def test_render_svg_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        render_convergence_svg({})
    with pytest.raises(ValueError, match="empty"):
        render_convergence_svg({"a": []})


# --------------------------------------------------------------------------- #
# OpenSpiel-backed: actual solver convergence behavior.
# --------------------------------------------------------------------------- #

_SHORT = (1, 2, 4, 8, 16, 32, 64, 128, 256)


@pytest.mark.openspiel
def test_curve_shape_matches_schedule():
    curve = convergence_curve(GameVariant.KUHN, "cfr", _SHORT)
    assert [p.iterations for p in curve] == list(_SHORT)
    assert all(p.exploitability >= 0.0 for p in curve)


@pytest.mark.openspiel
@pytest.mark.parametrize("variant", [GameVariant.KUHN, GameVariant.LEDUC])
def test_cfr_exploitability_decays_toward_zero(variant):
    curve = convergence_curve(variant, "cfr", _SHORT)
    # Overall decay: the end is far below the start, and monotone-ish (allow a
    # little regret-averaging noise but require the last point to be tiny
    # relative to the first).
    assert curve[-1].exploitability < 0.15 * curve[0].exploitability
    # Kuhn's analytic Nash floor is exactly 0; 256 CFR iters gets comfortably low.
    if variant is GameVariant.KUHN:
        assert curve[-1].exploitability < 0.01


@pytest.mark.openspiel
@pytest.mark.parametrize(
    "variant,target", [(GameVariant.KUHN, 0.005), (GameVariant.LEDUC, 0.05)]
)
def test_cfr_plus_reaches_target_in_fewer_iterations(variant, target):
    cfr = convergence_curve(variant, "cfr", _SHORT)
    cfrp = convergence_curve(variant, "cfr+", _SHORT)
    speedup = speedup_to_target(cfr, cfrp, target)
    assert speedup is not None
    assert speedup > 1.0  # CFR+ is strictly faster to the same accuracy


@pytest.mark.openspiel
def test_curve_is_deterministic():
    a = convergence_curve(GameVariant.KUHN, "cfr", (1, 8, 64))
    b = convergence_curve(GameVariant.KUHN, "cfr", (1, 8, 64))
    assert [p.exploitability for p in a] == [p.exploitability for p in b]


@pytest.mark.openspiel
def test_default_schedule_runs_end_to_end():
    curve = convergence_curve(GameVariant.LEDUC, "cfr+", DEFAULT_SCHEDULE)
    assert len(curve) == len(DEFAULT_SCHEDULE)
    assert curve[-1].exploitability < curve[0].exploitability
