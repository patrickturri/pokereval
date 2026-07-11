"""Tests for Local Best Response (eval/lbr.py).

The core theorem — LBR is a *lower bound* on exact exploitability — is validated
against OpenSpiel's exact best response on both Kuhn and Leduc.  Pure-Python
argument validation runs without OpenSpiel; everything that builds the game tree
is marked ``openspiel``.
"""

import pytest

from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import exploitability as _expl

from pokereval.interface.types import GameVariant
from pokereval.engine.kuhn_leduc import load_game, iter_nodes
from pokereval.solver.nash import solve_nash
from pokereval.eval.lbr import (
    lbr_response,
    lbr_exploitability,
    argmax_policy,
    LBRResult,
)


# --- fixtures: solve Nash once per variant (CFR is the expensive part) --------

@pytest.fixture(scope="module")
def kuhn_nash():
    return load_game(GameVariant.KUHN), solve_nash(load_game(GameVariant.KUHN), 3000)


@pytest.fixture(scope="module")
def leduc_nash():
    return load_game(GameVariant.LEDUC), solve_nash(load_game(GameVariant.LEDUC), 2000)


# --- pure-Python argument validation (no OpenSpiel) ---------------------------

def test_bad_seat_raises():
    with pytest.raises(ValueError, match="lbr_seat"):
        lbr_response(GameVariant.KUHN, object(), 2)


def test_bad_rollout_raises():
    with pytest.raises(ValueError, match="rollout"):
        lbr_response(GameVariant.KUHN, object(), 0, rollout="wprollout")


# --- the core theorem: LBR <= exact exploitability ----------------------------

@pytest.mark.openspiel
def test_lbr_le_exact_kuhn(kuhn_nash):
    game, nash = kuhn_nash
    for pol in (nash, argmax_policy(GameVariant.KUHN, nash),
                os_policy.UniformRandomPolicy(game)):
        exact = float(_expl.exploitability(game, pol))
        lbr = lbr_exploitability(GameVariant.KUHN, pol)
        assert lbr <= exact + 1e-9, f"LBR {lbr} exceeded exact {exact}"


@pytest.mark.openspiel
def test_lbr_le_exact_leduc(leduc_nash):
    game, nash = leduc_nash
    for pol in (nash, argmax_policy(GameVariant.LEDUC, nash),
                os_policy.UniformRandomPolicy(game)):
        exact = float(_expl.exploitability(game, pol))
        lbr = lbr_exploitability(GameVariant.LEDUC, pol)
        assert lbr <= exact + 1e-9, f"LBR {lbr} exceeded exact {exact}"


# --- LBR against a near-equilibrium policy is ~0 (from below) ------------------

@pytest.mark.openspiel
def test_lbr_near_zero_vs_nash_kuhn(kuhn_nash):
    _, nash = kuhn_nash
    assert abs(lbr_exploitability(GameVariant.KUHN, nash)) < 0.01


@pytest.mark.openspiel
def test_lbr_near_zero_vs_nash_leduc(leduc_nash):
    _, nash = leduc_nash
    # A best responder cannot beat an equilibrium; the weak call-rollout responder
    # can only break even or (slightly) lose, so LBR sits just below 0.
    assert lbr_exploitability(GameVariant.LEDUC, nash) < 0.05


# --- LBR certifies the collapsed policy as exploitable ------------------------

@pytest.mark.openspiel
def test_lbr_positive_vs_collapsed_leduc(leduc_nash):
    game, nash = leduc_nash
    greedy = argmax_policy(GameVariant.LEDUC, nash)
    exact = float(_expl.exploitability(game, greedy))
    lbr = lbr_exploitability(GameVariant.LEDUC, greedy)
    # The mode-collapsed policy is provably exploitable; even the weak call-rollout
    # responder certifies it — LBR sits clearly above the ~0 Nash floor, and is a
    # strict lower bound (Leduc's depth leaves value the call-rollout can't take).
    assert lbr > 0.05
    assert lbr < exact


@pytest.mark.openspiel
def test_lbr_exact_on_kuhn_collapse(kuhn_nash):
    game, nash = kuhn_nash
    greedy = argmax_policy(GameVariant.KUHN, nash)
    exact = float(_expl.exploitability(game, greedy))
    lbr = lbr_exploitability(GameVariant.KUHN, greedy)
    # Kuhn is shallow enough that one-ply-plus-rollout coincides with the full
    # best response, so the bound is tight here.
    assert lbr == pytest.approx(exact, abs=1e-6)


# --- directed, solver-free correctness: LBR punishes a nit --------------------

def _always_fold_policy(variant: GameVariant):
    """A 'nit': fold whenever facing a bet, else check.  Trivially exploitable —
    an opponent can bet every hand and steal the pot."""
    game = load_game(variant)
    tab = os_policy.TabularPolicy(game)
    for node in iter_nodes(variant):
        legal = list(node.os_state.legal_actions())
        if node.facing_bet and "fold" in node.os_legal:
            target = node.os_legal["fold"]
        else:
            target = node.os_legal.get("check", legal[0])
        # rows are indexed by absolute action id (see argmax_policy)
        row = tab.policy_for_key(node.info_key)
        for a in legal:
            row[a] = 1.0 if a == target else 0.0
    return tab


@pytest.mark.openspiel
def test_lbr_exploits_the_nit_leduc():
    nit = _always_fold_policy(GameVariant.LEDUC)
    # No solver consulted: LBR alone should discover that betting steals pots.
    assert lbr_exploitability(GameVariant.LEDUC, nit) > 0.0


# --- structural / determinism -------------------------------------------------

@pytest.mark.openspiel
def test_response_shape_and_determinism(leduc_nash):
    _, nash = leduc_nash
    greedy = argmax_policy(GameVariant.LEDUC, nash)
    r0 = lbr_response(GameVariant.LEDUC, greedy, 0)
    r0b = lbr_response(GameVariant.LEDUC, greedy, 0)
    r1 = lbr_response(GameVariant.LEDUC, greedy, 1)
    assert isinstance(r0, LBRResult) and r0.seat == 0 and r1.seat == 1
    assert r0.strategy and all(isinstance(k, str) and isinstance(v, int)
                               for k, v in r0.strategy.items())
    # deterministic (no rng anywhere in LBR)
    assert r0.value == r0b.value and r0.strategy == r0b.strategy
    # seat-average matches lbr_exploitability
    assert lbr_exploitability(GameVariant.LEDUC, greedy) == pytest.approx(
        (r0.value + r1.value) / 2.0)


@pytest.mark.openspiel
def test_argmax_policy_is_one_hot(leduc_nash):
    _, nash = leduc_nash
    greedy = argmax_policy(GameVariant.LEDUC, nash)
    for node in iter_nodes(GameVariant.LEDUC):
        probs = list(greedy.action_probabilities(node.os_state).values())
        assert max(probs) == pytest.approx(1.0)
        assert sum(probs) == pytest.approx(1.0)
