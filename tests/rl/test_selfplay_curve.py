"""Tests for the dependency-free self-play exploitability-curve SVG renderer.

Pure Python — no OpenSpiel, no matplotlib. Validates that the renderer produces
well-formed SVG carrying the curve, its endpoints, and the reference lines.
"""

import xml.dom.minidom as minidom

import pytest

from pokereval.rl.selfplay.curve import (
    render_curve_svg,
    RefLine,
    COLLAPSED_RLVR_EXPLOITABILITY,
    NASH_EXPLOITABILITY,
)


def _parse(svg: str):
    # minidom raises on malformed XML — a cheap well-formedness gate.
    return minidom.parseString(svg)


def test_renders_wellformed_svg():
    svg = render_curve_svg([9, 19, 29], [2.3, 1.8, 1.4])
    doc = _parse(svg)
    assert doc.documentElement.tagName == "svg"
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")


def test_curve_becomes_a_polyline_with_one_point_per_sample():
    svg = render_curve_svg([9, 19, 29], [2.3, 1.8, 1.4])
    doc = _parse(svg)
    polylines = doc.getElementsByTagName("polyline")
    assert len(polylines) == 1
    # three samples → three "x,y" coordinate pairs
    pts = polylines[0].getAttribute("points").split()
    assert len(pts) == 3


def test_before_anchor_prepends_a_starting_point():
    svg = render_curve_svg([9, 19], [1.9, 1.5], before=2.37)
    doc = _parse(svg)
    pts = doc.getElementsByTagName("polyline")[0].getAttribute("points").split()
    assert len(pts) == 3  # before + two curve points
    # the starting value is annotated
    assert "start 2.37" in svg


def test_default_reference_lines_are_present():
    svg = render_curve_svg([9, 19], [1.9, 1.5])
    assert f"{COLLAPSED_RLVR_EXPLOITABILITY}" in svg
    assert "collapsed RLVR" in svg
    assert "Nash" in svg
    assert NASH_EXPLOITABILITY == 0.0


def test_custom_reference_lines_override_defaults():
    svg = render_curve_svg([9], [1.9], ref_lines=[RefLine(1.0, "custom-ref", "#123456")])
    assert "custom-ref" in svg
    assert "collapsed RLVR" not in svg


def test_endpoints_annotated_with_values():
    svg = render_curve_svg([9, 29], [2.30, 1.42], before=2.37)
    assert "start 2.37" in svg
    assert "1.42" in svg


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        render_curve_svg([1, 2, 3], [1.0, 2.0])


def test_empty_curve_raises():
    with pytest.raises(ValueError):
        render_curve_svg([], [])
