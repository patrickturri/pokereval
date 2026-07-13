"""Tests for the tabular self-play convergence curve.

The SVG renderer is pure Python (no OpenSpiel). The end-to-end curve — the
time-average policy's exploitability sampled across steps — is OpenSpiel-gated.
"""

import dataclasses
import xml.etree.ElementTree as ET

import pytest

from pokereval.rl.selfplay.curve_svg import (
    render_curve_svg,
    DEFAULT_REFERENCES,
    ReferenceLine,
)


# --- SVG renderer (pure Python) ---------------------------------------------

def test_render_curve_svg_is_well_formed_xml():
    svg = render_curve_svg([0, 10, 20], [2.37, 1.9, 1.5])
    root = ET.fromstring(svg)  # parses → well-formed
    assert root.tag.endswith("svg")
    # one polyline for the curve, with three plotted vertices
    polylines = [e for e in root.iter() if e.tag.endswith("polyline")]
    assert len(polylines) == 1
    assert len(polylines[0].attrib["points"].split()) == 3


def test_render_curve_svg_includes_reference_labels():
    svg = render_curve_svg([0, 5], [2.3, 1.6])
    for ref in DEFAULT_REFERENCES:
        assert ref.label in svg


def test_render_curve_svg_custom_references():
    refs = (ReferenceLine(1.0, "target", "#000000"),)
    svg = render_curve_svg([0, 1], [2.0, 1.0], references=refs)
    assert "target" in svg
    assert "collapsed Phase-2 RLVR" not in svg


def test_render_curve_svg_rejects_bad_input():
    with pytest.raises(ValueError):
        render_curve_svg([0, 1], [1.0])          # length mismatch
    with pytest.raises(ValueError):
        render_curve_svg([], [])                 # empty


def test_render_curve_svg_ymax_covers_curve_and_refs():
    # A curve value above every reference must still fit inside the viewBox:
    # its plotted y stays within the plot area (never above the top padding).
    svg = render_curve_svg([0, 1], [5.0, 4.0])
    pts = [
        e for e in ET.fromstring(svg).iter() if e.tag.endswith("polyline")
    ][0].attrib["points"]
    ys = [float(p.split(",")[1]) for p in pts.split()]
    assert min(ys) >= 0  # nothing clipped above the canvas


# --- end-to-end curve (OpenSpiel) -------------------------------------------

@pytest.mark.openspiel
def test_tabular_curve_populated_and_descends():
    from pokereval.interface.types import GameVariant
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.rl.dataset import split_spots
    from pokereval.rl.config import RLConfig
    from pokereval.rl.selfplay.tabular import tabular_selfplay_train

    variant = GameVariant.LEDUC
    spots = build_labeled_spots(variant, iterations=200)
    train, eval_spots = split_spots(spots, 0.2, 0)
    all_spots = list(train) + list(eval_spots)

    cfg = dataclasses.replace(
        RLConfig(), variant="leduc", num_steps=120, deals_per_step=10,
        hands_per_deal=6, learning_rate=0.4, temperature=1.0,
        opponent_refresh_every=10, eval_samples=16, eval_curve_every=20, seed=0,
    )
    result = tabular_selfplay_train(cfg, all_spots, eval_spots)

    # 120 steps / every 20 → 6 curve points, at the expected steps.
    assert len(result.eval_curve) == cfg.num_steps // cfg.eval_curve_every
    assert [p.step for p in result.eval_curve] == [19, 39, 59, 79, 99, 119]
    # the last curve point matches the reported `after` (both = final average)
    assert result.eval_curve[-1].report.mixed_exploitability == pytest.approx(
        result.after.mixed_exploitability
    )
    # the trajectory ends well below where it started (self-play reduces expl.)
    assert (
        result.eval_curve[-1].report.mixed_exploitability
        < result.before.mixed_exploitability - 0.25
    )


@pytest.mark.openspiel
def test_tabular_curve_off_by_default():
    """With eval_curve_every=0 (default) the curve stays empty — endpoints only,
    so the headline run is not slowed by extra evals."""
    from pokereval.interface.types import GameVariant
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.rl.dataset import split_spots
    from pokereval.rl.config import get_preset
    from pokereval.rl.selfplay.tabular import tabular_selfplay_train

    spots = build_labeled_spots(GameVariant.LEDUC, iterations=100)
    train, eval_spots = split_spots(spots, 0.2, 0)
    cfg = dataclasses.replace(get_preset("tabular_smoke"), variant="leduc")
    assert cfg.eval_curve_every == 0
    result = tabular_selfplay_train(cfg, list(train) + list(eval_spots), eval_spots)
    assert result.eval_curve == []
