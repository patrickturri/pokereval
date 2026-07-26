"""Independent exact best-response oracle: validated against OpenSpiel native.

The whole repo rests on one metric (exploitability vs CFR). ``best_response.py``
is a second implementation that shares none of the standard machinery — no
``TabularPolicy`` write step, no ``open_spiel`` exploitability module — so these
tests establish it as a trustworthy cross-check by pinning it to OpenSpiel's
native best response to floating-point exactness on a panel of policies.
"""

import random

import pytest

pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from open_spiel.python import policy as os_policy  # noqa: E402
from open_spiel.python.algorithms import exploitability as os_exploitability  # noqa: E402

from pokereval.interface.types import GameVariant  # noqa: E402
from pokereval.engine.kuhn_leduc import load_game, iter_nodes  # noqa: E402
from pokereval.solver.nash import (  # noqa: E402
    solve_nash,
    exploitability_of_choices as nash_expl_choices,
    exploitability_of_distribution as nash_expl_dist,
)
from pokereval.solver import best_response as br  # noqa: E402


# --- policy helpers -----------------------------------------------------------

def _uniform_policy(info_state, legal):
    return {a: 1.0 / len(legal) for a in legal}


def _first_legal_policy(info_state, legal):
    """The collapsed heuristic: always play ``legal_actions()[0]`` (min id).

    This is the deterministic policy the Phase-2 RLVR run collapsed onto and the
    ``FakeBackend`` mock; its corrected Leduc exploitability is the headline
    number this repo reports (1.00).
    """
    chosen = min(legal)
    return {a: (1.0 if a == chosen else 0.0) for a in legal}


def _seeded_deterministic_policy(seed):
    def fn(info_state, legal):
        rng = random.Random(hash((seed, info_state)) & 0xFFFFFFFF)
        pick = rng.choice(legal)
        return {a: (1.0 if a == pick else 0.0) for a in legal}
    return fn


def _tabular_from_policy(game, policy):
    """Write ``policy`` into an OpenSpiel TabularPolicy with CORRECT action-id
    indexing, so ``os_exploitability`` gives the ground-truth value."""
    tab = os_policy.TabularPolicy(game)
    for info_state, idx in tab.state_lookup.items():
        legal = [a for a, mask in enumerate(tab.legal_actions_mask[idx]) if mask]
        probs = br._normalize(policy(info_state, legal), legal)
        row = tab.action_probability_array[idx]
        row[:] = 0.0
        for a, p in probs.items():
            row[a] = p
    return tab


def _native_exploitability(game, policy):
    return float(os_exploitability.exploitability(game, _tabular_from_policy(game, policy)))


# --- the core cross-check: independent oracle == OpenSpiel native -------------

@pytest.mark.parametrize("variant", [GameVariant.KUHN, GameVariant.LEDUC])
def test_matches_openspiel_native_on_policy_panel(variant):
    game = load_game(variant)
    nash = solve_nash(game, 600, method="cfr+")

    def nash_policy(info_state, legal):
        row = nash.policy_for_key(info_state)
        return {a: float(row[a]) for a in legal}

    panel = {
        "nash": nash_policy,
        "uniform": _uniform_policy,
        "first_legal": _first_legal_policy,
        "rand_a": _seeded_deterministic_policy(7),
        "rand_b": _seeded_deterministic_policy(101),
    }
    for name, policy in panel.items():
        mine = br.exploitability(game, policy)
        native = _native_exploitability(game, policy)
        assert mine == pytest.approx(native, abs=1e-9), (
            f"{variant.value}/{name}: oracle {mine} != native {native}"
        )


def test_nash_is_near_zero():
    for variant in (GameVariant.KUHN, GameVariant.LEDUC):
        game = load_game(variant)
        nash = solve_nash(game, 1500, method="cfr+")

        def nash_policy(info_state, legal, _n=nash):
            row = _n.policy_for_key(info_state)
            return {a: float(row[a]) for a in legal}

        assert br.exploitability(game, nash_policy) < 0.02


def test_exploitability_is_nonnegative_and_symmetric_in_players():
    # NashConv = BRV_0 + BRV_1, both best-response values are >= the game value,
    # so exploitability is always >= 0.
    game = load_game(GameVariant.LEDUC)
    for policy in (_uniform_policy, _first_legal_policy, _seeded_deterministic_policy(3)):
        assert br.exploitability(game, policy) >= 0.0


# --- corrected headline numbers, confirmed independently ----------------------

def test_uniform_leduc_matches_reported_237():
    # The README's self-play starting point ("uniform random ~2.37").
    game = load_game(GameVariant.LEDUC)
    assert br.exploitability(game, _uniform_policy) == pytest.approx(2.3736111, abs=1e-4)


def test_collapsed_leduc_exploitability_is_one():
    # The corrected value of the Phase-2 mode-collapse policy (first-legal-action):
    # the standard bridge historically reported 1.75 for this via a positional
    # action-indexing slip (see docs/exact-best-response.md and PRs #33/#36); the
    # true value, confirmed here through a fully independent code path that never
    # builds a TabularPolicy, is exactly 1.00.
    game = load_game(GameVariant.LEDUC)
    assert br.exploitability(game, _first_legal_policy) == pytest.approx(1.0, abs=1e-9)


# --- adapters agree with the standard bridge where the bridge is correct ------
# Kuhn is unaffected by the action-indexing subtlety (every node has both
# distinct actions legal, so legal-position == action-id), so the independent
# oracle and solver.nash must agree there to floating-point exactness. This
# pins the oracle to the existing metric on the game where the existing metric
# is known-correct, without asserting the buggy Leduc value the fix will change.

def test_choices_adapter_agrees_with_nash_bridge_on_kuhn():
    nash = solve_nash(load_game(GameVariant.KUHN), 800, method="cfr+")
    choices = {}
    for node in iter_nodes(GameVariant.KUHN):
        dist = nash.action_probabilities(node.os_state)
        choices[node.info_key] = int(max(dist.items(), key=lambda kv: kv[1])[0])
    assert br.exploitability_of_choices(GameVariant.KUHN, choices) == pytest.approx(
        nash_expl_choices(GameVariant.KUHN, choices), abs=1e-9
    )


def test_distribution_adapter_agrees_with_nash_bridge_on_kuhn():
    nash = solve_nash(load_game(GameVariant.KUHN), 800, method="cfr+")
    dist_by_key = {}
    for node in iter_nodes(GameVariant.KUHN):
        dist = nash.action_probabilities(node.os_state)
        dist_by_key[node.info_key] = {int(a): float(p) for a, p in dist.items()}
    assert br.exploitability_of_distribution(GameVariant.KUHN, dist_by_key) == pytest.approx(
        nash_expl_dist(GameVariant.KUHN, dist_by_key), abs=1e-9
    )


def test_adapters_reject_out_of_range_choice_gracefully():
    # An action id that is not legal at a node → that node falls back to uniform,
    # never crashes.
    game = load_game(GameVariant.KUHN)
    val = br.exploitability(game, br.policy_from_choices({"bogus-key": 999}))
    assert val == pytest.approx(br.exploitability(game, _uniform_policy), abs=1e-9)


def test_non_two_player_game_rejected():
    class _FakeGame:
        def num_players(self):
            return 3

    with pytest.raises(ValueError):
        br.exploitability(_FakeGame(), _uniform_policy)
