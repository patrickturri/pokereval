"""Contract guard for the OpenSpiel ``TabularPolicy`` action-id indexing that the
exploitability bridge (``solver/nash.py``) depends on.

Every Leduc exploitability number in the repo is produced by writing per-node
action masses into an OpenSpiel ``TabularPolicy`` row and calling
``exploitability(game, policy)``. That round-trip is only correct if you index
the row the way OpenSpiel does: **by global action id**, over a row of length
``num_distinct_actions()`` with a legal-actions mask — *not* by position within
``legal_actions()``.

The two conventions coincide on Kuhn (every node has both of its distinct
actions legal, so ``legal_actions() == [0, 1]`` and position == action id) but
diverge on Leduc at every *first-to-act* node, where fold (action id 0) is
illegal and ``legal_actions() == [1, 2]``. Indexing such a row positionally
shifts each action's probability one slot to the left — onto the (masked-out)
fold slot and off the end — which silently inflates the measured
exploitability. This test pins the contract and the magnitude of that divergence
so the class of bug cannot creep back in unnoticed.

These are pure OpenSpiel + local constructions; they do not import
``solver.nash`` and therefore hold independently of how the bridge itself is
implemented — a defense-in-depth spec, not a re-test of one function.
"""

import pytest

pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import exploitability as _expl

from pokereval.interface.types import GameVariant
from pokereval.engine.kuhn_leduc import load_game, iter_nodes


# Leduc's global action ids (OpenSpiel `leduc_poker`): fold=0, call/check=1,
# raise/bet=2. A first-to-act node cannot fold, so its legal set is [1, 2].
FOLD, CALL, RAISE = 0, 1, 2


def _collapsed_choices(variant: GameVariant) -> dict[str, int]:
    """The Phase-2 "collapsed" policy: the first legal action at every node.

    This is byte-identical to the deterministic first-legal-action heuristic the
    RLVR run collapsed onto and to the offline mock backend, so its exploitability
    is a fixed, checkable ground-truth number.
    """
    return {node.info_key: node.os_state.legal_actions()[0] for node in iter_nodes(variant)}


def _exploitability_by_action_id(variant: GameVariant, choices: dict[str, int]) -> float:
    """Correct construction: write mass at the row slot named by the action id."""
    game = load_game(variant)
    tab = os_policy.TabularPolicy(game)
    for node in iter_nodes(variant):
        legal = list(node.os_state.legal_actions())
        row = tab.policy_for_key(node.info_key)
        chosen = choices[node.info_key]
        for a in legal:
            row[a] = 1.0 if a == chosen else 0.0
    return float(_expl.exploitability(game, tab))


def _exploitability_by_position(variant: GameVariant, choices: dict[str, int]) -> float:
    """The historical bug: write mass at the *position* within legal_actions()."""
    game = load_game(variant)
    tab = os_policy.TabularPolicy(game)
    for node in iter_nodes(variant):
        legal = list(node.os_state.legal_actions())
        row = tab.policy_for_key(node.info_key)
        chosen = choices[node.info_key]
        for i, a in enumerate(legal):
            row[i] = 1.0 if a == chosen else 0.0
    return float(_expl.exploitability(game, tab))


def test_tabular_policy_row_is_indexed_by_global_action_id():
    """A ``TabularPolicy`` row is length num_distinct_actions and indexed by
    action id: at a first-to-act Leduc node the default uniform mass sits at the
    *call/raise* slots (ids 1, 2) with a hard zero at the illegal fold slot (id
    0) — the exact fact positional indexing gets wrong."""
    game = load_game(GameVariant.LEDUC)
    assert game.num_distinct_actions() == 3

    first_to_act = None
    for node in iter_nodes(GameVariant.LEDUC):
        if node.os_state.legal_actions() == [CALL, RAISE]:  # fold illegal
            first_to_act = node
            break
    assert first_to_act is not None, "expected a first-to-act Leduc node (legal == [1, 2])"

    row = list(os_policy.TabularPolicy(game).policy_for_key(first_to_act.info_key))
    assert len(row) == 3, "row length must equal num_distinct_actions(), not len(legal)"
    # Default policy is uniform *over legal actions*, placed at action-id slots.
    assert row[FOLD] == pytest.approx(0.0), "illegal fold slot must carry zero mass"
    assert row[CALL] == pytest.approx(0.5)
    assert row[RAISE] == pytest.approx(0.5)


def test_collapsed_leduc_exploitability_is_one_when_indexed_correctly():
    """Ground-truth magnitude: the collapsed (first-legal-action) Leduc policy is
    exactly 1.00 exploitable under correct action-id indexing."""
    val = _exploitability_by_action_id(GameVariant.LEDUC, _collapsed_choices(GameVariant.LEDUC))
    assert val == pytest.approx(1.00, abs=1e-6)


def test_positional_indexing_inflates_leduc_exploitability_to_1_75():
    """Pin the historical bug's magnitude: positional indexing reports 1.75 for
    the same collapsed policy — the inflated number that once headlined the repo.
    Guarding both values documents the divergence and stops it drifting."""
    buggy = _exploitability_by_position(GameVariant.LEDUC, _collapsed_choices(GameVariant.LEDUC))
    correct = _exploitability_by_action_id(GameVariant.LEDUC, _collapsed_choices(GameVariant.LEDUC))
    assert buggy == pytest.approx(1.75, abs=1e-6)
    assert buggy > correct  # the bug always *inflates* exploitability
    assert buggy - correct == pytest.approx(0.75, abs=1e-6)


def test_kuhn_is_immune_because_position_equals_action_id():
    """Explains why Kuhn numbers were never affected: every Kuhn node has both
    distinct actions legal (legal == [0, 1]), so positional and action-id
    indexing are identical and yield the same exploitability."""
    choices = _collapsed_choices(GameVariant.KUHN)
    for node in iter_nodes(GameVariant.KUHN):
        assert node.os_state.legal_actions() == [0, 1]
    by_id = _exploitability_by_action_id(GameVariant.KUHN, choices)
    by_pos = _exploitability_by_position(GameVariant.KUHN, choices)
    assert by_id == pytest.approx(by_pos, abs=1e-9)
