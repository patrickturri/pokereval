"""Head-to-head arena: average-case chips/hand between policies.

The policy classes are pure Python (no OpenSpiel) and always run. The match
engine, round-robin, and CLI need pyspiel and are gated, like
tests/eval/test_metric_divergence.py.
"""
import random

import pytest

from pokereval.eval.arena import (
    AntiNashPolicy,
    GreedyNashPolicy,
    MatchResult,
    NashPolicy,
    UniformPolicy,
)


# --- pure policy logic (no OpenSpiel) -----------------------------------------

# A tiny two-node Nash table keyed by info string; action ids are ints.
NASH = {
    "A": {"0": 0.7, "1": 0.2, "2": 0.1},
    "B": {"3": 0.4, "4": 0.6},
}


def test_uniform_only_returns_legal_ids():
    pol = UniformPolicy()
    rng = random.Random(0)
    seen = {pol.act("A", [10, 11, 12], rng) for _ in range(200)}
    assert seen == {10, 11, 12}


def test_greedy_picks_nash_argmax():
    pol = GreedyNashPolicy(NASH)
    rng = random.Random(0)
    # legal ids are the node's action ids; argmax of A is 0, of B is 4.
    assert pol.act("A", [0, 1, 2], rng) == 0
    assert pol.act("B", [3, 4], rng) == 4


def test_anti_nash_picks_nash_argmin():
    pol = AntiNashPolicy(NASH)
    rng = random.Random(0)
    assert pol.act("A", [0, 1, 2], rng) == 2  # least likely under Nash
    assert pol.act("B", [3, 4], rng) == 3


def test_nash_samples_proportionally():
    pol = NashPolicy(NASH)
    rng = random.Random(1234)
    n = 20000
    counts = {0: 0, 1: 0, 2: 0}
    for _ in range(n):
        counts[pol.act("A", [0, 1, 2], rng)] += 1
    # Empirical frequencies should track the Nash mix within sampling noise.
    assert abs(counts[0] / n - 0.7) < 0.03
    assert abs(counts[1] / n - 0.2) < 0.03
    assert abs(counts[2] / n - 0.1) < 0.03


def test_nash_restricts_to_legal_and_renormalizes():
    pol = NashPolicy(NASH)
    rng = random.Random(0)
    # Only actions 1 and 2 legal here → sampling stays within {1, 2}.
    seen = {pol.act("A", [1, 2], rng) for _ in range(200)}
    assert seen <= {1, 2}


def test_policies_fall_back_to_uniform_on_unknown_key():
    rng = random.Random(0)
    for pol in (NashPolicy(NASH), GreedyNashPolicy(NASH), AntiNashPolicy(NASH)):
        # Unknown info key → all-zero weights → must still return a legal id.
        assert pol.act("ZZZ", [5, 6], rng) in {5, 6}


def test_match_result_significance():
    # Edge clearly outside the CI → significant.
    assert MatchResult("a", "b", mean=0.5, stderr=0.1, n=100).significant
    # Edge inside the CI → not significant.
    r = MatchResult("a", "b", mean=0.05, stderr=0.1, n=100)
    assert not r.significant
    assert r.ci95 == pytest.approx(1.96 * 0.1)


# --- match engine / round-robin (OpenSpiel-gated) -----------------------------

pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from pokereval.eval.arena import play_match, round_robin, render_markdown
from pokereval.engine.kuhn_leduc import load_game
from pokereval.solver.nash import nash_probs_by_key
from pokereval.cli import main


def _nash(variant="kuhn"):
    return nash_probs_by_key(variant, 2000)


def test_self_play_is_zero_in_expectation():
    # A policy playing itself on seat-swapped duplicate deals has expected value 0
    # (the game is symmetric and zero-sum). The seat-swap cancels most variance, so
    # the estimate sits comfortably inside its own confidence interval.
    nash = _nash("kuhn")
    game = load_game("kuhn")
    res = play_match(game, NashPolicy(nash, "nash"), NashPolicy(nash, "nash2"),
                     n_deals=2000, rng=random.Random(0))
    assert not res.significant  # indistinguishable from a tie


def test_nash_does_not_lose_to_uniform():
    nash = _nash("kuhn")
    game = load_game("kuhn")
    res = play_match(game, NashPolicy(nash, "nash"), UniformPolicy(),
                     n_deals=3000, rng=random.Random(0))
    # Nash exploits uniform's mistakes → strictly positive, and significant.
    assert res.mean > 0
    assert res.significant


def test_anti_nash_loses_to_nash():
    nash = _nash("kuhn")
    game = load_game("kuhn")
    res = play_match(game, AntiNashPolicy(nash, "anti_nash"), NashPolicy(nash, "nash"),
                     n_deals=3000, rng=random.Random(0))
    assert res.mean < 0  # the deliberately bad policy loses chips


def test_round_robin_ranks_nash_first_and_reports_exploitability():
    result = round_robin("kuhn", iterations=2000, n_deals=3000, seed=0)
    assert result.names == ["nash", "nash_greedy", "uniform", "anti_nash"]

    by = {r.name: r for r in result.ranking}
    # Nash is un-exploitable and never loses the seat-averaged match.
    assert by["nash"].exploitability < 0.01
    assert by["nash"].mean_vs_field >= -1e-6
    # The collapsed policy is far more exploitable than Nash...
    assert by["nash_greedy"].exploitability > 10 * by["nash"].exploitability
    # ...yet the divergence: it still beats the weak field on average.
    assert by["nash_greedy"].mean_vs_field > 0
    # Nash ranks first by mean-vs-field.
    assert result.ranking[0].name == "nash"


def test_round_robin_matrix_is_antisymmetric_with_zero_diagonal():
    result = round_robin("kuhn", iterations=2000, n_deals=1500, seed=0)
    m = result.matrix
    k = len(result.names)
    for i in range(k):
        assert m[i][i] == 0.0
        for j in range(k):
            assert m[i][j] == pytest.approx(-m[j][i], abs=1e-12)


def test_cli_arena_runs_and_prints_table(capsys):
    rc = main(["arena", "--variant", "kuhn", "--iterations", "500", "--deals", "300"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Head-to-head arena" in out
    assert "nash_greedy" in out


def test_cli_arena_json(capsys):
    import json
    rc = main(["arena", "--variant", "kuhn", "--iterations", "500",
               "--deals", "300", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["variant"] == "kuhn"
    assert len(payload["matrix"]) == len(payload["names"])
