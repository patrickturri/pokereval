import pytest

pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from pokereval.interface.types import GameVariant
from pokereval.solver.nash import (
    solve_nash,
    nash_probs_by_key,
    nash_exploitability,
    exploitability_of_choices,
    exploitability_of_distribution,
)
from pokereval.engine.kuhn_leduc import load_game


def test_nash_policy_is_near_optimal():
    game = load_game(GameVariant.KUHN)
    avg = solve_nash(game, iterations=2000)
    assert nash_exploitability(game, avg) < 0.05


def test_nash_probs_by_key_structure():
    probs = nash_probs_by_key(GameVariant.KUHN, iterations=2000)
    # Kuhn poker has 12 decision nodes
    assert len(probs) == 12
    for key, dist in probs.items():
        assert isinstance(key, str)
        assert isinstance(dist, dict)
        # All action keys are string ints
        for a_str, p in dist.items():
            assert isinstance(a_str, str)
            int(a_str)  # should not raise
            assert isinstance(p, float)
        # Probabilities sum to ~1
        assert abs(sum(dist.values()) - 1.0) < 1e-6


def test_exploitability_of_choices_deterministic():
    # A deterministic strategy (all-fold) should have positive exploitability
    from pokereval.engine.kuhn_leduc import iter_nodes

    # Build a pure fold/pass strategy: always pick first action (action id 0)
    choices = {}
    for node in iter_nodes(GameVariant.KUHN):
        choices[node.info_key] = 0  # always pick first legal action

    exp = exploitability_of_choices(GameVariant.KUHN, choices)
    assert isinstance(exp, float)
    assert exp > 0.0


def test_exploitability_of_distribution_nash_is_near_zero():
    # Feeding the actual Nash mixed distribution must yield ~0 exploitability,
    # whereas its argmax-collapsed (deterministic) version is more exploitable.
    nash = nash_probs_by_key(GameVariant.KUHN, iterations=4000)
    dist = {k: {int(a): p for a, p in d.items()} for k, d in nash.items()}
    mixed_exp = exploitability_of_distribution(GameVariant.KUHN, dist)
    assert mixed_exp < 0.05  # near-Nash

    collapsed = {k: {max(d, key=d.get): 1} for k, d in dist.items()}
    pure_exp = exploitability_of_distribution(GameVariant.KUHN, collapsed)
    assert pure_exp > mixed_exp  # collapsing the mix raises exploitability


def test_distribution_bridge_reproduces_native_exploitability_leduc():
    """Ground truth: the exploitability the bridge assigns to a strategy must
    equal what OpenSpiel computes for that *same* strategy.

    This is the regression test for the action-indexing bug. A ``TabularPolicy``
    row has one slot per *distinct* action (Leduc: fold=0, call=1, raise=2) and
    is indexed by action id, but the bridge used to write masses positionally
    over ``legal_actions()``. At every Leduc node where fold is illegal
    (legal == [1, 2]) that shifted probability onto the wrong action and
    inflated exploitability (~0.19 measured as ~0.72). Kuhn hid the bug because
    every Kuhn node has exactly its two distinct actions legal.

    The reference policy is built entirely by OpenSpiel's own CFR solver and
    judged by OpenSpiel's own exploitability, so this comparison is independent
    of the bridge's reconstruction logic.
    """
    from pokereval.engine.kuhn_leduc import iter_nodes

    game = load_game(GameVariant.LEDUC)
    avg = solve_nash(game, iterations=40)  # a valid, non-uniform, non-Nash policy
    native = nash_exploitability(game, avg)

    dist = {}
    for node in iter_nodes(GameVariant.LEDUC):
        ap = avg.action_probabilities(node.os_state)
        dist[node.info_key] = {int(a): float(p) for a, p in ap.items()}
    bridge = exploitability_of_distribution(GameVariant.LEDUC, dist)

    assert bridge == pytest.approx(native, abs=1e-6)


def test_choices_and_distribution_agree_on_deterministic_leduc():
    """A deterministic strategy expressed as ``choices`` (info_key -> action id)
    and as a one-hot ``distribution`` must yield identical exploitability. This
    exercises the Leduc action space (including fold-illegal nodes) and pins the
    two bridges to each other."""
    from pokereval.engine.kuhn_leduc import iter_nodes

    # "Raise whenever legal, else call": at fold-illegal first-to-act nodes this
    # commits to action id 2, the slot the positional bug used to miss.
    choices = {}
    for node in iter_nodes(GameVariant.LEDUC):
        legal = list(node.os_state.legal_actions())
        choices[node.info_key] = legal[-1]
    dist = {k: {a: 1.0} for k, a in choices.items()}

    exp_choices = exploitability_of_choices(GameVariant.LEDUC, choices)
    exp_dist = exploitability_of_distribution(GameVariant.LEDUC, dist)
    assert exp_choices == pytest.approx(exp_dist, abs=1e-9)
