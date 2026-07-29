import pytest
pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from pokereval.interface.types import GameVariant, Action
from pokereval.engine.kuhn_leduc import (
    load_game,
    iter_nodes,
    normalize_os_action,
    node_to_state,
)


def _walk_decision_nodes(variant: GameVariant):
    """Yield every reachable live decision ``State`` in the full game tree.

    This is the ``node_to_state`` counterpart to ``iter_nodes`` (which enumerates
    unique info states from the same tree): here we visit *live* OpenSpiel nodes,
    the exact path the self-play rollout drives.
    """
    game = load_game(variant)

    def _walk(st):
        if st.is_terminal():
            return
        if st.is_chance_node():
            for a, _prob in st.chance_outcomes():
                yield from _walk(st.child(a))
            return
        yield node_to_state(variant, st)
        for a in st.legal_actions():
            yield from _walk(st.child(a))

    yield from _walk(game.new_initial_state())

def test_load_holdem_raises():
    with pytest.raises(ValueError):
        load_game(GameVariant.HOLDEM)

def test_kuhn_nodes_are_nonempty_with_unique_keys():
    nodes = list(iter_nodes(GameVariant.KUHN))
    keys = [n.info_key for n in nodes]
    assert len(keys) > 0
    assert len(set(keys)) == len(keys)              # info keys are unique
    for n in nodes:
        assert n.os_legal                            # every node has >=1 legal action
        assert all(v in {a.value for a in Action} for v in n.os_legal)

def test_leduc_has_more_decision_nodes_than_kuhn():
    assert len(list(iter_nodes(GameVariant.LEDUC))) > len(list(iter_nodes(GameVariant.KUHN)))

def test_normalize_pass_depends_on_facing_bet():
    assert normalize_os_action("Pass", facing_bet=False) is Action.CHECK
    assert normalize_os_action("Pass", facing_bet=True) is Action.FOLD


def test_normalize_leduc_call_is_check_when_not_facing_bet():
    # Leduc surfaces 'Call' both as a free check (no pending bet) and as a real
    # call (facing a bet); facing_bet disambiguates, exactly as for Kuhn 'Bet'.
    assert normalize_os_action("Call", facing_bet=False) is Action.CHECK
    assert normalize_os_action("Call", facing_bet=True) is Action.CALL
    assert normalize_os_action("Raise", facing_bet=False) is Action.RAISE
    assert normalize_os_action("Fold", facing_bet=True) is Action.FOLD


@pytest.mark.parametrize("variant", [GameVariant.KUHN, GameVariant.LEDUC])
def test_node_to_state_agrees_with_iter_nodes(variant):
    """The two OpenSpiel bridges must produce identical ``info_key -> os_legal``
    maps for every decision node.

    ``iter_nodes`` (used by eval/synth) threads ``facing_bet`` through the tree;
    ``node_to_state`` (used by the self-play rollout) must reconstruct the same
    thing from a live node in isolation. They diverged on Kuhn: OpenSpiel always
    labels Kuhn actions 'Pass'/'Bet', so the old fold-label heuristic in
    ``node_to_state`` reported ``facing_bet=False`` everywhere and mislabelled
    every facing-a-bet node as ``{check, bet}`` instead of ``{fold, call}`` — a
    silent semantic bug on the self-play path. This pins the two bridges together
    so the class of divergence cannot come back.
    """
    reference = {node.info_key: dict(node.os_legal) for node in iter_nodes(variant)}
    seen = set()
    for state, os_legal in _walk_decision_nodes(variant):
        key = state.info_state_key
        assert key in reference, f"{variant.value}: live key {key!r} absent from iter_nodes"
        assert os_legal == reference[key], (
            f"{variant.value}: node_to_state os_legal for {key!r} = {os_legal} "
            f"disagrees with iter_nodes {reference[key]}"
        )
        # os_legal must always resolve to the node's real OpenSpiel action ids.
        assert set(os_legal.values()) == set(state.meta["os_legal"].values())
        seen.add(key)
    assert seen == set(reference), (
        f"{variant.value}: live walk covered {len(seen)} info keys, "
        f"iter_nodes has {len(reference)}"
    )


def test_kuhn_node_to_state_labels_fold_call_when_facing_a_bet():
    """Direct regression pin for the bug: at a live Kuhn node where the player
    faces a bet (info-state history ends in 'b'), ``node_to_state`` must expose
    ``{fold, call}`` — never ``{check, bet}``."""
    game = load_game(GameVariant.KUHN)
    facing_bet_nodes = 0
    for state, os_legal in _walk_decision_nodes(GameVariant.KUHN):
        keys = set(os_legal)
        if state.info_state_key.endswith("b"):  # an unanswered bet stands
            facing_bet_nodes += 1
            assert keys == {"fold", "call"}, (
                f"facing-a-bet node {state.info_state_key!r} exposed {keys}"
            )
        else:
            assert keys == {"check", "bet"}, (
                f"open node {state.info_state_key!r} exposed {keys}"
            )
    assert facing_bet_nodes > 0, "expected at least one facing-a-bet Kuhn node"


def test_kuhn_facing_bet_determines_os_legal_keys():
    """Regression: Kuhn nodes facing a bet must expose fold/call, not check/bet.

    In Kuhn poker OpenSpiel always surfaces 'Pass' and 'Bet' regardless of
    context, so facing_bet must be derived from the betting history (not from
    label text).  This test pins the expected action-key sets per facing_bet
    value for every Kuhn decision node.
    """
    nodes = list(iter_nodes(GameVariant.KUHN))
    assert nodes, "iter_nodes(KUHN) returned no nodes"

    for node in nodes:
        keys = set(node.os_legal.keys())
        if node.facing_bet:
            assert keys == {"fold", "call"}, (
                f"Node {node.info_key!r} has facing_bet=True but os_legal keys={keys!r}; "
                "expected {'fold', 'call'}"
            )
        else:
            assert keys == {"check", "bet"}, (
                f"Node {node.info_key!r} has facing_bet=False but os_legal keys={keys!r}; "
                "expected {'check', 'bet'}"
            )
