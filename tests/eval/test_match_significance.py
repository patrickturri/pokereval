"""Tests for the head-to-head significance / sample-size tool.

The statistics (normal CDF/quantile, sample-size, duplicate variance reduction)
are pure Python and tested without OpenSpiel. The end-to-end match — which needs
pyspiel + the CFR solver — is openspiel-marked.
"""
from __future__ import annotations

import math

import pytest

from pokereval.eval.match_significance import (
    EstimatorReport,
    MatchSamples,
    _norm_cdf,
    _norm_ppf,
    _obs_for_significance,
    _sample_var,
    analyze_match,
    render_markdown,
)


# --------------------------------------------------------------------------- #
# Statistics primitives.
# --------------------------------------------------------------------------- #
def test_norm_cdf_known_points():
    assert _norm_cdf(0.0) == pytest.approx(0.5)
    assert _norm_cdf(1.959963985) == pytest.approx(0.975, abs=1e-6)
    assert _norm_cdf(-1.959963985) == pytest.approx(0.025, abs=1e-6)


def test_norm_ppf_inverts_cdf():
    for p in (0.001, 0.025, 0.2, 0.5, 0.8, 0.975, 0.999):
        assert _norm_cdf(_norm_ppf(p)) == pytest.approx(p, abs=1e-6)


def test_norm_ppf_standard_quantiles():
    assert _norm_ppf(0.975) == pytest.approx(1.959963985, abs=1e-4)   # z for 95% two-sided
    assert _norm_ppf(0.80) == pytest.approx(0.841621234, abs=1e-4)     # z for 80% power


def test_norm_ppf_domain_guard():
    with pytest.raises(ValueError):
        _norm_ppf(0.0)
    with pytest.raises(ValueError):
        _norm_ppf(1.0)


def test_sample_var_matches_manual():
    xs = [1.0, 2.0, 3.0, 4.0]
    # unbiased variance of 1..4 is 5/3
    assert _sample_var(xs) == pytest.approx(5.0 / 3.0)
    assert _sample_var([7.0]) == 0.0  # n<2 → 0


def test_obs_for_significance_scales_and_guards():
    # n ∝ variance / edge²
    base = _obs_for_significance(0.5, 1.0, 0.05, 0.80)
    assert _obs_for_significance(0.5, 2.0, 0.05, 0.80) >= 2 * base - 1  # ~2x variance
    assert _obs_for_significance(1.0, 1.0, 0.05, 0.80) <= base          # bigger edge, fewer obs
    assert _obs_for_significance(0.0, 1.0, 0.05, 0.80) == 10 ** 12      # zero edge → sentinel
    assert _obs_for_significance(0.5, 0.0, 0.05, 0.80) == 10 ** 12      # zero variance guard


# --------------------------------------------------------------------------- #
# analyze_match — the core sample-size / variance-reduction accounting.
# --------------------------------------------------------------------------- #
def _samples_from_pairs(pairs: list[tuple[float, float]]) -> MatchSamples:
    single: list[float] = []
    pair_edges: list[float] = []
    for r0, r1 in pairs:
        single.extend((r0, r1))
        pair_edges.append((r0 + r1) / 2.0)
    return MatchSamples(single_hands=single, pair_edges=pair_edges)


def test_analyze_match_edge_is_seat_averaged():
    # A wins +1 in seat0, loses -0.6 in seat1 every deal → mean per hand +0.2.
    samples = _samples_from_pairs([(1.0, -0.6)] * 50)
    r = analyze_match(samples, variant="leduc", policy_a="nash", policy_b="collapsed")
    assert r.naive.edge_per_hand == pytest.approx(0.2)
    assert r.duplicate.edge_per_hand == pytest.approx(0.2)


def test_analyze_match_duplicate_cancels_perfectly_correlated_luck():
    # Card luck is a big swing that is exactly anti-symmetric across seats, plus a
    # constant edge: seat0 = +L + e, seat1 = -L + e. The pair average is exactly e
    # every time (zero variance) while single hands swing with L. Duplicate should
    # need drastically fewer hands.
    import random

    rng = random.Random(0)
    e = 0.3
    pairs = []
    for _ in range(200):
        L = rng.uniform(-5.0, 5.0)
        pairs.append((L + e, -L + e))
    samples = _samples_from_pairs(pairs)
    r = analyze_match(samples, variant="leduc", policy_a="a", policy_b="b")
    assert r.naive.edge_per_hand == pytest.approx(e, abs=1e-9)
    assert r.duplicate.edge_per_hand == pytest.approx(e, abs=1e-9)
    # pair variance ~0 → enormous variance reduction and far fewer duplicate hands
    assert r.duplicate.hands_for_significance < r.naive.hands_for_significance
    assert r.hands_saved_factor > 10.0


def test_analyze_match_no_reduction_when_seats_independent():
    # If seat results are independent with equal variance, duplicate averaging is
    # no better per-hand than the naive estimator: hands_saved_factor ≈ 1.
    import random

    rng = random.Random(1)
    pairs = [(rng.gauss(0.2, 1.0), rng.gauss(0.2, 1.0)) for _ in range(4000)]
    samples = _samples_from_pairs(pairs)
    r = analyze_match(samples, variant="leduc", policy_a="a", policy_b="b")
    assert r.hands_saved_factor == pytest.approx(1.0, abs=0.15)


def test_analyze_match_hands_ratio_tracks_saved_factor():
    # Partially anti-correlated seats (shared luck L cancels; independent noise
    # does not) → a real but finite variance reduction, large sample so ceil
    # rounding is negligible.
    import random

    rng = random.Random(3)
    pairs = []
    for _ in range(6000):
        L = rng.gauss(0.0, 2.0)          # shared card luck (anti-symmetric)
        pairs.append((L + rng.gauss(0.3, 1.0), -L + rng.gauss(0.3, 1.0)))
    r = analyze_match(_samples_from_pairs(pairs), variant="leduc", policy_a="a", policy_b="b")
    assert 1.0 < r.hands_saved_factor < 10.0
    # hands_saved_factor = var_single / (2·var_pair); integer hand counts track it.
    ratio = r.naive.hands_for_significance / r.duplicate.hands_for_significance
    assert ratio == pytest.approx(r.hands_saved_factor, rel=0.1)


def test_render_markdown_contains_both_estimators():
    samples = _samples_from_pairs([(1.0, -0.6)] * 30)
    r = analyze_match(samples, variant="leduc", policy_a="nash", policy_b="collapsed")
    md = render_markdown(r)
    assert "nash vs collapsed" in md
    assert "naive" in md and "duplicate" in md
    assert "chips/hand" in md


# --------------------------------------------------------------------------- #
# End-to-end match (needs OpenSpiel + CFR solver).
# --------------------------------------------------------------------------- #
@pytest.mark.openspiel
def test_run_match_significance_nash_beats_collapsed():
    pytest.importorskip("pyspiel")
    from pokereval.interface.types import GameVariant
    from pokereval.eval.match_significance import run_match_significance

    r = run_match_significance(
        GameVariant.LEDUC, "nash", "collapsed",
        n_deals=200, iterations=200, seed=0,
    )
    # Nash is unexploitable, so its expected value against ANY opponent is ≥ the
    # game value (0, symmetric) — against the exploitable collapsed policy it wins.
    assert r.naive.edge_per_hand > 0.0
    assert r.duplicate.edge_per_hand == pytest.approx(r.naive.edge_per_hand, abs=1e-9)
    assert r.n_hands == 2 * r.n_deals == 400
    # Both estimates agree on the mean; duplicate never needs *more* hands.
    assert r.duplicate.hands_for_significance <= r.naive.hands_for_significance
    assert r.hands_saved_factor >= 1.0 - 1e-6


@pytest.mark.openspiel
def test_run_match_significance_is_deterministic():
    pytest.importorskip("pyspiel")
    from pokereval.interface.types import GameVariant
    from pokereval.eval.match_significance import run_match_significance

    kw = dict(n_deals=120, iterations=150, seed=7)
    a = run_match_significance(GameVariant.LEDUC, "nash", "uniform", **kw)
    b = run_match_significance(GameVariant.LEDUC, "nash", "uniform", **kw)
    assert a.naive.edge_per_hand == b.naive.edge_per_hand
    assert a.duplicate.hands_for_significance == b.duplicate.hands_for_significance
