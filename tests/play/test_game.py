"""Tests for the offline heads-up play driver.

Pure-Python tests cover the opponent sampler and the fixed challenger policies;
OpenSpiel-marked tests cover the hand/match driver and the headline pedagogical
claim (the Nash equilibrium is unbeatable).
"""

import random

import pytest

from pokereval.interface.types import GameVariant
from pokereval.play.game import (
    AGGRESSIVE, Opponent, make_fixed_preference_human, make_policy_human,
    make_scripted_human, nash_opponent, play_hand, play_match, uniform_opponent,
)


# --- pure-Python: opponent sampler + challenger policies -----------------------

def test_opponent_respects_distribution():
    opp = Opponent({"k": {"0": 1.0, "1": 0.0}}, name="test")
    rng = random.Random(0)
    picks = {opp.choose("k", [0, 1], rng) for _ in range(50)}
    assert picks == {0}  # all mass on id 0


def test_opponent_unseen_key_is_uniform():
    opp = Opponent({}, name="uniform")
    rng = random.Random(0)
    picks = {opp.choose("missing", [0, 1, 2], rng) for _ in range(200)}
    assert picks == {0, 1, 2}  # every legal id reachable


def test_fixed_preference_human_takes_first_legal_in_order():
    fn = make_fixed_preference_human(AGGRESSIVE)  # raise > bet > call > check > fold
    assert fn(_FakeState(), {"check": 0, "raise": 2}) == "raise"
    assert fn(_FakeState(), {"fold": 0, "call": 1}) == "call"


def test_scripted_human_returns_sequence_then_empty():
    fn = make_scripted_human(["call"])
    assert fn(_FakeState(), {"call": 1}) == "call"
    assert fn(_FakeState(), {"call": 1}) == ""  # exhausted → driver fallback


class _FakeState:
    """Minimal stand-in with the attributes the challenger policies read."""
    info_state_key = "k"

    class _A:
        value = "fold"

    legal_actions = [_A()]


# --- OpenSpiel: driver correctness --------------------------------------------

@pytest.mark.openspiel
def test_play_hand_is_zero_sum_and_records_seats():
    from pokereval.engine.kuhn_leduc import load_game
    game = load_game(GameVariant.LEDUC)
    human = make_fixed_preference_human(["call", "check", "fold", "raise"])
    hr = play_hand(game, GameVariant.LEDUC, human_seat=0, human_fn=human,
                   opponent=uniform_opponent(), rng=random.Random(3))
    assert abs(sum(hr.returns)) < 1e-9              # Leduc is zero-sum
    assert hr.human_return == hr.returns[0]
    assert hr.turns, "at least one decision was recorded"
    for t in hr.turns:
        assert t.is_human == (t.seat == 0)


@pytest.mark.openspiel
def test_illegal_challenger_action_falls_back_to_legal():
    from pokereval.engine.kuhn_leduc import load_game
    game = load_game(GameVariant.KUHN)
    # Always tries an action that is never legal in Kuhn → driver must substitute
    # a legal one, so the hand still reaches terminal and records legal actions.
    bogus = make_scripted_human(["teleport"] * 5)
    hr = play_hand(game, GameVariant.KUHN, human_seat=0, human_fn=bogus,
                   opponent=uniform_opponent(), rng=random.Random(1))
    legal_values = {"fold", "check", "call", "bet", "raise"}
    for t in hr.turns:
        if t.is_human:
            assert t.action in legal_values


@pytest.mark.openspiel
def test_play_match_alternates_seat():
    res = play_match(GameVariant.KUHN, uniform_opponent(),
                     make_fixed_preference_human(AGGRESSIVE), hands=4, seed=0)
    seats = [hr.human_seat for hr in res.hand_results]
    assert seats == [0, 1, 0, 1]
    assert res.human_total == sum(hr.human_return for hr in res.hand_results)


# --- OpenSpiel: the headline claim — Nash is unbeatable -----------------------

@pytest.mark.openspiel
def test_nash_is_unbeatable_but_uniform_is_exploitable():
    v = GameVariant.KUHN
    nash, uni = nash_opponent(v, iterations=400), uniform_opponent()
    nash_challenger = make_policy_human(v, iterations=400, seed=1)
    aggressive = make_fixed_preference_human(AGGRESSIVE)

    nash_v_nash = play_match(v, nash, nash_challenger, hands=400, seed=0).human_per_hand
    agg_v_nash = play_match(v, nash, aggressive, hands=400, seed=0).human_per_hand
    agg_v_uni = play_match(v, uni, aggressive, hands=400, seed=0).human_per_hand

    # A Nash challenger breaks even against Nash (positional value cancels).
    assert abs(nash_v_nash) < 0.1
    # No fixed strategy can beat the equilibrium: the best it does is ~break even.
    assert agg_v_nash < 0.05
    # The *same* aggressive strategy strongly exploits a uniform opponent —
    # exploitability is real and directional.
    assert agg_v_uni > 0.2
    assert agg_v_uni - agg_v_nash > 0.3
