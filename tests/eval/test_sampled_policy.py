"""Tests for the sampler ↔ policy bridge (``eval/sampled_policy.py``).

These cover the plumbing that lets leak attribution — and any other policy-space
tool — be pointed at a *sampled* policy (a frontier model, or the Phase-3
self-play average) rather than only at solver-derived policies.

The round-trip and the self-play attribution both need OpenSpiel (they build real
decision nodes and call the best-response solver), so they run on the smallest
game that exercises the path and assert structural facts, not brittle magic
numbers.
"""
from __future__ import annotations

import pytest


@pytest.mark.openspiel
def test_pointmass_policy_roundtrips_through_the_sampler():
    """``sampled_policy(policy_to_sampler(p)) == p`` for a point-mass policy.

    A greedy-collapsed policy is a per-node point mass; materialising it as a
    ``FrozenDistSampler`` and re-estimating it at temperature 0 must recover the
    exact same distribution on every covered node — proving the two helpers are
    inverses on deterministic policies (the noiseless case).
    """
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.interface.types import GameVariant
    from pokereval.eval.metric_divergence import (
        _normalize_int_keys,
        argmax_by_key,
        _point_mass,
    )
    from pokereval.eval.sampled_policy import policy_to_sampler, sampled_policy
    from pokereval.solver.nash import nash_probs_by_key

    variant = GameVariant.KUHN
    spots = build_labeled_spots(variant, 300)
    nash = _normalize_int_keys(nash_probs_by_key("kuhn", 300))
    collapsed = _point_mass(argmax_by_key(nash))

    sampler = policy_to_sampler(spots, collapsed)
    recovered = sampled_policy(variant, spots, sampler, samples=1, temperature=0.0)

    # Every node the sampler covers must be recovered exactly as a point mass.
    assert recovered
    for key, dist in recovered.items():
        assert key in collapsed
        # single action, all its mass — the collapsed choice
        assert dist == pytest.approx(collapsed[key])


@pytest.mark.openspiel
def test_sampled_policy_is_a_normalised_distribution():
    """Every returned node is a probability distribution (sums to 1, ≥ 0)."""
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.interface.types import GameVariant
    from pokereval.eval.metric_divergence import _normalize_int_keys
    from pokereval.eval.sampled_policy import policy_to_sampler, sampled_policy
    from pokereval.solver.nash import nash_probs_by_key

    variant = GameVariant.KUHN
    spots = build_labeled_spots(variant, 300)
    nash = _normalize_int_keys(nash_probs_by_key("kuhn", 300))

    sampler = policy_to_sampler(spots, nash)
    est = sampled_policy(variant, spots, sampler, samples=64, temperature=1.0)

    assert est
    for dist in est.values():
        assert all(p >= 0.0 for p in dist.values())
        assert sum(dist.values()) == pytest.approx(1.0)


@pytest.mark.openspiel
def test_roundtripped_nash_leaks_are_near_zero():
    """Attributing the Nash mix *through the sampler path* recovers the same
    'no leak' verdict the direct path gives — the bridge does not manufacture
    exploitability. Sampling adds Monte-Carlo noise, so the baseline sits near
    (not exactly on) the Nash floor and the check is a tolerance, not equality."""
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.interface.types import GameVariant
    from pokereval.eval.metric_divergence import _normalize_int_keys
    from pokereval.eval.sampled_policy import policy_to_sampler, sampled_policy
    from pokereval.eval.leak_attribution import attribute_leaks
    from pokereval.solver.nash import nash_probs_by_key

    variant = GameVariant.KUHN
    spots = build_labeled_spots(variant, 300)
    nash = _normalize_int_keys(nash_probs_by_key("kuhn", 300))

    sampler = policy_to_sampler(spots, nash)
    est = sampled_policy(variant, spots, sampler, samples=256, temperature=1.0)
    report = attribute_leaks("kuhn", est, nash=nash, iterations=300)

    # A faithfully-sampled Nash mix is only marginally exploitable.
    assert report.baseline_exploitability < report.nash_exploitability + 0.05


@pytest.mark.openspiel
def test_selfplay_average_policy_is_attributable():
    """End-to-end: train the tabular self-play average, bridge it to a policy,
    and attribute its exploitability. Structural invariants only:
    the average covers decision nodes, the bridged policy is at least as
    exploitable as Nash, and repairing every deviating node lands exactly on the
    Nash floor. Run on Kuhn to keep the best-response solves cheap (the Leduc
    headline is exercised by ``make leak-attribution-selfplay``, not the suite)."""
    import dataclasses

    from pokereval.synth.generator import build_labeled_spots
    from pokereval.interface.types import GameVariant
    from pokereval.rl.config import get_preset
    from pokereval.rl.selfplay.tabular import tabular_selfplay_average_sampler
    from pokereval.eval.metric_divergence import _normalize_int_keys
    from pokereval.eval.sampled_policy import sampled_policy
    from pokereval.eval.leak_attribution import attribute_leaks
    from pokereval.solver.nash import nash_probs_by_key

    variant = GameVariant.KUHN
    # Tiny loop: this asserts plumbing + invariants, not a convergence number.
    cfg = dataclasses.replace(
        get_preset("tabular_smoke"), variant="kuhn", num_steps=30, deals_per_step=4
    )
    spots = build_labeled_spots(variant, 300)
    nash = _normalize_int_keys(nash_probs_by_key("kuhn", 300))

    sampler = tabular_selfplay_average_sampler(cfg)
    policy = sampled_policy(variant, spots, sampler, samples=64, temperature=1.0)
    assert policy  # the average covers decision nodes

    report = attribute_leaks("kuhn", policy, nash=nash, iterations=300)
    # A partially-trained average is still exploitable, but attributable.
    assert report.baseline_exploitability >= report.nash_exploitability - 1e-6
    # Full repair reconstitutes the Nash policy → lands on the Nash floor.
    if report.cumulative:
        assert report.cumulative[-1][1] == pytest.approx(
            report.nash_exploitability, abs=1e-6
        )
