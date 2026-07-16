"""Strategy distance to Nash: the strategy-space companion to exploitability.

The pure-math tests (L1 / JS / mixed-node detection / aggregation) carry no
OpenSpiel dependency and always run. The panel/CLI tests need pyspiel and are
gated, like tests/eval/test_metric_divergence.py.
"""
import math

import pytest


# --- pure math (no OpenSpiel) -------------------------------------------------

from pokereval.eval.strategy_distance import (
    is_mixed,
    js_divergence,
    l1_distance,
    mean_distances,
    node_distances,
    support_size,
)


def test_l1_identical_distributions_is_zero():
    p = {0: 0.3, 1: 0.7}
    assert l1_distance(p, p) == 0.0


def test_l1_is_symmetric():
    p, q = {0: 0.2, 1: 0.8}, {0: 0.5, 1: 0.5}
    assert l1_distance(p, q) == pytest.approx(l1_distance(q, p))


def test_l1_disjoint_point_masses_is_two():
    # Two distributions on different actions are maximally L1-apart (= 2).
    assert l1_distance({0: 1.0}, {1: 1.0}) == pytest.approx(2.0)


def test_l1_handles_missing_actions_as_zero_mass():
    # q omits action 1 entirely; it should be treated as 0 mass there.
    assert l1_distance({0: 0.4, 1: 0.6}, {0: 1.0}) == pytest.approx(0.6 + 0.6)


def test_js_identical_distributions_is_zero():
    p = {0: 0.25, 1: 0.75}
    assert js_divergence(p, p) == pytest.approx(0.0, abs=1e-12)


def test_js_is_finite_against_point_mass_and_bounded_by_log2():
    # KL(nash‖collapsed) would be infinite; JS stays finite and ≤ log 2.
    js = js_divergence({0: 0.5, 1: 0.5}, {0: 1.0})
    assert 0.0 < js <= math.log(2) + 1e-12


def test_js_is_symmetric():
    p, q = {0: 0.1, 1: 0.9}, {0: 0.6, 1: 0.4}
    assert js_divergence(p, q) == pytest.approx(js_divergence(q, p))


def test_support_size_and_is_mixed():
    assert support_size({0: 1.0}) == 1
    assert support_size({0: 0.5, 1: 0.5}) == 2
    assert support_size({0: 0.999, 1: 1e-6}) == 1  # sub-threshold mass ignored
    assert not is_mixed({0: 1.0})
    assert is_mixed({0: 0.4, 1: 0.6})


def test_node_distances_absent_policy_node_defaults_to_uniform():
    nash = {"n": {0: 0.5, 1: 0.5}}
    # Empty policy → node defaults to uniform-over-support, which here *is* Nash.
    rows = node_distances({}, nash)
    assert len(rows) == 1
    assert rows[0].l1 == pytest.approx(0.0)
    assert rows[0].mixed is True


def test_mean_distances_mixed_only_filters_pure_nodes():
    nash = {"pure": {0: 1.0}, "mix": {0: 0.5, 1: 0.5}}
    # A policy that collapses the mixed node onto action 0.
    policy = {"pure": {0: 1.0}, "mix": {0: 1.0}}
    l1_all, _js_all, n_all = mean_distances(policy, nash, mixed_only=False)
    l1_mixed, _js_mixed, n_mixed = mean_distances(policy, nash, mixed_only=True)
    assert n_all == 2 and n_mixed == 1
    # All-nodes mean averages a 0 (pure) with a 1.0 (mixed) → 0.5; mixed-only = 1.0.
    assert l1_all == pytest.approx(0.5)
    assert l1_mixed == pytest.approx(1.0)


def test_mean_distances_no_qualifying_nodes_is_zero():
    assert mean_distances({}, {"pure": {0: 1.0}}, mixed_only=True) == (0.0, 0.0, 0)


# --- panel (OpenSpiel-gated) --------------------------------------------------

pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from pokereval.eval.strategy_distance import (  # noqa: E402
    evaluate_panel,
    render_panel_markdown,
    verdict,
)
from pokereval.cli import main  # noqa: E402


def _rows_by_name(rows):
    return {r.name: r for r in rows}


def test_nash_mix_is_the_l1_floor():
    rows = evaluate_panel("kuhn", iterations=2000)
    by = _rows_by_name(rows)
    # The Nash mix is (near-)zero distance from itself, on all nodes and mixed.
    assert by["nash_mixed"].mean_l1_all == pytest.approx(0.0, abs=1e-9)
    assert by["nash_mixed"].mean_l1_mixed == pytest.approx(0.0, abs=1e-9)
    assert by["nash_mixed"].mean_js_mixed == pytest.approx(0.0, abs=1e-9)


def test_collapse_moves_away_from_nash_in_strategy_space():
    rows = evaluate_panel("kuhn", iterations=2000)
    by = _rows_by_name(rows)
    mixed, greedy = by["nash_mixed"], by["nash_greedy"]
    # Collapsing onto the argmax scores a *perfect* action-match …
    assert greedy.action_match == pytest.approx(1.0, abs=1e-6)
    # … yet moves strictly away from Nash in strategy space AND up in exploitability.
    assert greedy.mean_l1_mixed > mixed.mean_l1_mixed
    assert greedy.mixed_exploitability > mixed.mixed_exploitability


def test_l1_and_exploitability_share_the_nash_minimum_but_action_match_does_not():
    rows = evaluate_panel("kuhn", iterations=2000)
    sweep = [r for r in rows if r.tau is not None]
    l1_min = min(sweep, key=lambda r: r.mean_l1_mixed)
    expl_min = min(sweep, key=lambda r: r.mixed_exploitability)
    am_max = max(sweep, key=lambda r: r.action_match)
    # L1 distance and exploitability are both minimised at the Nash mix (τ=1) …
    assert l1_min.tau == pytest.approx(1.0)
    assert expl_min.tau == pytest.approx(1.0)
    # … while action-match is *best* at the most-collapsed policy (smallest τ).
    assert am_max.tau == min(r.tau for r in sweep)
    assert am_max.tau < 1.0


def test_sharpening_monotonically_increases_l1_distance():
    # On the collapse side (τ ≤ 1), more sharpening = further from Nash.
    rows = evaluate_panel("kuhn", iterations=2000, taus=(1.0, 0.5, 0.25, 0.1))
    sweep = sorted((r for r in rows if r.tau is not None), key=lambda r: r.tau, reverse=True)
    l1s = [r.mean_l1_mixed for r in sweep]
    assert l1s == sorted(l1s)  # non-decreasing as τ falls 1.0 → 0.1


def test_render_panel_markdown_has_header():
    rows = evaluate_panel("kuhn", iterations=500)
    md = render_panel_markdown(rows)
    assert "| Policy |" in md
    assert "L1→Nash" in md


def test_verdict_contrasts_collapse_with_action_match():
    rows = evaluate_panel("kuhn", iterations=500)
    text = verdict(rows)
    assert "Nash mix" in text
    assert "collapse" in text
    assert "action-match" in text


def test_cli_strategy_distance_runs(capsys):
    code = main(["strategy-distance", "--variant", "kuhn", "--iterations", "500"])
    assert code == 0
    out = capsys.readouterr().out
    assert "| Policy |" in out


def test_cli_strategy_distance_json(capsys):
    import json

    code = main(["strategy-distance", "--variant", "kuhn",
                 "--iterations", "500", "--format", "json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, list)
    assert {"name", "mean_l1_mixed", "mixed_exploitability", "action_match"} <= set(data[0].keys())
