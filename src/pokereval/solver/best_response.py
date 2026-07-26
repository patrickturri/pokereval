"""Independent exact best-response exploitability for Kuhn/Leduc.

Every headline number in this repo is *exploitability vs CFR*. On the standard
path that number is produced by writing a strategy into an OpenSpiel
``TabularPolicy`` and calling ``open_spiel``'s native best-response
(``solver/nash.py``: :func:`exploitability_of_choices` /
:func:`exploitability_of_distribution`). That write step is subtle — a policy
row is indexed by *global action id*, not by position within
``legal_actions()`` — and a positional-indexing slip there silently inflates
Leduc numbers while leaving Kuhn untouched (see ``docs/exact-best-response.md``).

Because the whole project rests on this one metric, it deserves a **second,
independent implementation** that shares *none* of that machinery. This module
computes exact best-response exploitability directly from the extensive-form
game tree (``pyspiel`` ``State`` traversal), taking the policy as a plain query
function ``(info_state_string, legal_action_ids) -> {action_id: prob}`` — the
same black-box interface a real model exposes. It never constructs a
``TabularPolicy`` and never calls ``open_spiel``'s exploitability module, so it
cannot inherit a bug from either. It agrees with OpenSpiel's native
exploitability to floating-point exactness on every policy tested (Nash,
uniform, deterministic) for both games — that cross-check is what makes it a
trustworthy oracle rather than just a duplicate.

Unlike Local Best Response (a deliberately weakened, *lower-bound* responder for
games too large to solve), this is the **exact** best response: it enumerates
the full tree, so it is ground truth on Kuhn/Leduc and complements LBR rather
than duplicating it.

Algorithm
---------
For a fixed opponent strategy ``sigma`` (and chance playing its natural
distribution), the best-responding player must commit to a *single* action
distribution per information set — it cannot condition on the opponent's hidden
cards. We therefore compute the best response in the textbook two-pass way
(Johanson et al., "Accelerating Best Response Calculation in Large Extensive
Games", IJCAI 2011; the algorithm behind ``open_spiel``'s
``BestResponsePolicy``):

1. Traverse the tree accumulating, for each best-response information set, the
   list of ``(state, counterfactual_reach)`` pairs — the reach probability
   contributed by chance and the opponent only (the responder's own action
   probabilities are omitted, i.e. set to 1).
2. Evaluate with a recursion in which each best-response information set picks
   the single action maximizing its counterfactual-reach-weighted continuation
   value (memoized per information set, so the choice is consistent across every
   history in the set — the imperfect-information constraint).

Exploitability of a two-player zero-sum policy is ``NashConv / 2 =
(BRV_0 + BRV_1) / 2`` where ``BRV_i`` is player ``i``'s value when it best
responds and the other player follows ``sigma`` (the two game values sum to
zero, so the ``sigma`` game-value terms cancel).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

import pyspiel

from pokereval.interface.types import GameVariant
from pokereval.engine.kuhn_leduc import load_game

# A policy is a pure query function: given an information-state string and the
# list of legal OpenSpiel action ids at that node, return a mapping of
# action id -> probability. Probabilities are renormalized over the legal
# actions; anything summing to <= 0 falls back to uniform.
Policy = Callable[[str, list[int]], "dict[int, float]"]


def _normalize(raw: "dict[int, float]", legal: list[int]) -> "dict[int, float]":
    masses = {a: max(0.0, float(raw.get(a, 0.0))) for a in legal}
    total = sum(masses.values())
    if total <= 0.0:
        return {a: 1.0 / len(legal) for a in legal}
    return {a: m / total for a, m in masses.items()}


def best_response_value(game: pyspiel.Game, policy: Policy, br_player: int) -> float:
    """Exact best-response value for ``br_player`` against ``policy``.

    ``policy`` supplies the *other* player's strategy (its own information sets
    are the ones optimized here; the two players' information sets are disjoint,
    so one ``policy`` covering both is unambiguous). Chance nodes play their
    natural distribution.
    """
    # Pass 1: gather counterfactual-reach-weighted decision nodes per infoset.
    infosets: dict[str, list[tuple[pyspiel.State, float]]] = defaultdict(list)

    def gather(state: pyspiel.State, cf_reach: float) -> None:
        if state.is_terminal():
            return
        if state.is_chance_node():
            for action, prob in state.chance_outcomes():
                gather(state.child(action), cf_reach * prob)
            return
        current = state.current_player()
        legal = list(state.legal_actions())
        if current == br_player:
            infosets[state.information_state_string(current)].append((state, cf_reach))
            for action in legal:
                gather(state.child(action), cf_reach)  # responder's own prob omitted
        else:
            probs = _normalize(policy(state.information_state_string(current), legal), legal)
            for action in legal:
                gather(state.child(action), cf_reach * probs[action])

    gather(game.new_initial_state(), 1.0)

    # Pass 2: evaluate, choosing one action per responder infoset (memoized).
    best_action: dict[str, int] = {}

    def value(state: pyspiel.State) -> float:
        if state.is_terminal():
            return state.returns()[br_player]
        if state.is_chance_node():
            return sum(prob * value(state.child(a)) for a, prob in state.chance_outcomes())
        current = state.current_player()
        legal = list(state.legal_actions())
        if current == br_player:
            key = state.information_state_string(current)
            action = best_action.get(key)
            if action is None:
                # Best action for the WHOLE infoset: maximize the counterfactual
                # reach-weighted continuation value over every history in it.
                best_a, best_v = legal[0], None
                for candidate in legal:
                    total = sum(cf * value(s.child(candidate)) for s, cf in infosets[key])
                    if best_v is None or total > best_v:
                        best_v, best_a = total, candidate
                best_action[key] = best_a
                action = best_a
            return value(state.child(action))
        probs = _normalize(policy(state.information_state_string(current), legal), legal)
        return sum(probs[a] * value(state.child(a)) for a in legal)

    return value(game.new_initial_state())


def exploitability(game: pyspiel.Game, policy: Policy) -> float:
    """Exact exploitability (``NashConv / 2``) of ``policy`` in a 2-player game."""
    if game.num_players() != 2:
        raise ValueError("exact best-response exploitability assumes 2 players")
    return (
        best_response_value(game, policy, 0) + best_response_value(game, policy, 1)
    ) / 2.0


# --- Adapters: build a Policy from the repo's strategy representations ---------
# These let the independent oracle measure exactly the strategies the standard
# bridge measures, WITHOUT going through the TabularPolicy write path.


def policy_from_choices(choices: "dict[str, int]") -> Policy:
    """A deterministic Policy from ``info_state_string -> chosen action id``.

    Mirrors :func:`solver.nash.exploitability_of_choices` (info keys absent from
    ``choices`` play uniformly over their legal actions).
    """

    def fn(info_state: str, legal: list[int]) -> "dict[int, float]":
        chosen = choices.get(info_state)
        if chosen is None or chosen not in legal:
            return {a: 1.0 / len(legal) for a in legal}
        return {a: (1.0 if a == chosen else 0.0) for a in legal}

    return fn


def policy_from_distribution(dist_by_key: "dict[str, dict[int, float]]") -> Policy:
    """A mixed Policy from ``info_state_string -> {action id: prob}``.

    Mirrors :func:`solver.nash.exploitability_of_distribution` (renormalized over
    legal actions; absent or zero-mass keys play uniformly).
    """

    def fn(info_state: str, legal: list[int]) -> "dict[int, float]":
        raw = dist_by_key.get(info_state) or {}
        return _normalize({a: raw.get(a, 0.0) for a in legal}, legal)

    return fn


def exploitability_of_choices(variant: GameVariant, choices: "dict[str, int]") -> float:
    """Exact exploitability of a deterministic strategy — independent-oracle
    counterpart of :func:`solver.nash.exploitability_of_choices`."""
    game = load_game(variant)
    return exploitability(game, policy_from_choices(choices))


def exploitability_of_distribution(
    variant: GameVariant, dist_by_key: "dict[str, dict[int, float]]"
) -> float:
    """Exact exploitability of a mixed strategy — independent-oracle counterpart
    of :func:`solver.nash.exploitability_of_distribution`."""
    game = load_game(variant)
    return exploitability(game, policy_from_distribution(dist_by_key))
