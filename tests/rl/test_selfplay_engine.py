"""Tests for shared state-construction helpers in engine/kuhn_leduc.py."""

import pytest
from pokereval.interface.types import Action, GameVariant
from pokereval.engine.kuhn_leduc import build_state


def test_build_state_from_os_legal():
    os_legal = {"check": 1, "raise": 2}
    state = build_state(GameVariant.LEDUC, "Kp", os_legal)
    assert state.variant == GameVariant.LEDUC
    assert state.info_state_key == "Kp"
    assert state.hero_cards == ["Kp"]
    assert state.meta["os_legal"] == os_legal
    assert set(state.legal_actions) == {Action.CHECK, Action.RAISE}


@pytest.mark.openspiel
def test_node_to_state_on_live_leduc_root():
    from pokereval.engine.kuhn_leduc import load_game, node_to_state

    game = load_game(GameVariant.LEDUC)
    st = game.new_initial_state()
    # apply private-card chance deals to reach player 0's first decision
    while st.is_chance_node():
        st = st.child(st.chance_outcomes()[0][0])
    state, os_legal = node_to_state(GameVariant.LEDUC, st)
    # no bet open: check + raise are legal, fold is not
    assert Action.CHECK in state.legal_actions
    assert Action.FOLD not in state.legal_actions
    # os_legal maps rendered action value back to real OpenSpiel action id
    assert set(os_legal.values()) == set(st.legal_actions())


def _kuhn_facing_bet_node():
    """A live Kuhn node where player 1 faces player 0's opening bet (info '1b')."""
    from pokereval.engine.kuhn_leduc import load_game

    game = load_game(GameVariant.KUHN)
    st = game.new_initial_state()
    st = st.child(st.chance_outcomes()[0][0])  # deal p0
    st = st.child(st.chance_outcomes()[0][0])  # deal p1
    bet = next(a for a in st.legal_actions()
               if st.action_to_string(st.current_player(), a) == "Bet")
    return st.child(bet)  # p0 bets -> p1 to act, facing a bet


@pytest.mark.openspiel
def test_kuhn_facing_bet_maps_to_fold_and_call():
    """Regression: Kuhn only exposes 'Pass'/'Bet', never 'Fold'. A player facing
    a bet must see FOLD (pass) + CALL (bet), not the unopened CHECK + BET. A
    label-based facing-bet probe silently gets this wrong."""
    from pokereval.engine.kuhn_leduc import node_to_state

    st = _kuhn_facing_bet_node()
    state, os_legal = node_to_state(GameVariant.KUHN, st)
    assert set(os_legal) == {Action.FOLD.value, Action.CALL.value}
    assert set(state.legal_actions) == {Action.FOLD, Action.CALL}
    # os_legal still round-trips to real OpenSpiel action ids
    assert set(os_legal.values()) == set(st.legal_actions())


@pytest.mark.openspiel
def test_kuhn_open_node_maps_to_check_and_bet():
    """Sanity counterpart: with no bet open, Kuhn 'Pass'/'Bet' → CHECK/BET."""
    from pokereval.engine.kuhn_leduc import load_game, node_to_state

    game = load_game(GameVariant.KUHN)
    st = game.new_initial_state()
    while st.is_chance_node():
        st = st.child(st.chance_outcomes()[0][0])
    _, os_legal = node_to_state(GameVariant.KUHN, st)
    assert set(os_legal) == {Action.CHECK.value, Action.BET.value}


@pytest.mark.openspiel
@pytest.mark.parametrize("variant", [GameVariant.KUHN, GameVariant.LEDUC])
def test_state_facing_bet_matches_iter_nodes(variant):
    """``state_facing_bet`` (live-state) must equal the ``pending_bet`` signal
    ``iter_nodes`` threads through its tree walk, for every unique node — the
    tree walk is the independently-derived ground truth."""
    from pokereval.engine.kuhn_leduc import iter_nodes, state_facing_bet

    checked = 0
    for node in iter_nodes(variant):
        assert state_facing_bet(node.os_state) == node.facing_bet, node.info_key
        checked += 1
    assert checked > 0
