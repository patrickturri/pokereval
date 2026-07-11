"""Local Best Response (LBR) — a scalable exploitability *lower bound*.

Every headline number in PokerEval is **exploitability vs CFR**, computed by
OpenSpiel's exact best response over the full Kuhn/Leduc game tree.  That exact
computation enumerates the responder's optimal action at *every* information
state — feasible for Kuhn/Leduc, but intractable for a policy you can only
*query* (a frontier LLM) or for a game whose tree does not fit in memory
(no-limit Hold'em).  This is precisely the situation the gated Phase-3 live
self-play run faces: we can sample the trained model's action distribution at a
node, but we cannot tabulate its entire strategy to best-respond to it exactly.

**Local Best Response** (Lisý & Bowling, "Equilibrium Approximation Quality of
Current No-Limit Poker Bots", 2017) is the standard tool for exactly this.  It
replaces the full best response with a cheap, *local* one:

- At each of the responder's own decision points it looks **one action ahead**
  and, for the remainder of the hand, assumes it will follow a fixed, simple
  **rollout policy** (here: always check/call — never fold, never raise).
- It picks the action maximising expected value under the *counterfactual*
  reach of the opponent's known strategy (equivalently, under the Bayesian
  belief over the opponent's hidden cards implied by that strategy).

Because the responder is deliberately weakened (it never searches its own future
beyond the rollout), the value it extracts is a **guaranteed lower bound** on the
true best-response value, hence on exploitability::

    lbr_exploitability(σ)  ≤  exact_exploitability(σ)                (always)

and, since a best responder cannot beat an equilibrium::

    lbr_exploitability(Nash)  ≈  0   (from below)

So LBR *certifies* that a policy is at least this exploitable, without ever
enumerating the best response.  On Kuhn/Leduc — where the exact number is
available — we can validate the bound; on games where it is not, LBR is the only
affordable signal.  See ``docs/design/local-best-response.md`` for the full
argument and the measured bound-tightness table.

Public API
----------
lbr_response(variant, opponent, lbr_seat, *, rollout="call") -> LBRResult
    LBR's strategy and expected value in one seat against ``opponent``.

lbr_exploitability(variant, opponent, *, rollout="call") -> float
    The seat-averaged LBR value — a lower bound on exploitability, in the same
    NashConv/2 units as ``nash_exploitability``.

argmax_policy(variant, base) -> TabularPolicy
    Collapse a (mixed) policy to its per-node argmax — the Phase-2 mode-collapse
    reconstruction, handy as an attack target for demos and tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, runtime_checkable

import pyspiel

from pokereval.interface.types import Action, GameVariant
from pokereval.engine.kuhn_leduc import load_game, iter_nodes, normalize_os_action


@runtime_checkable
class OpponentPolicy(Protocol):
    """Duck-typed OpenSpiel policy: maps a state to ``{action_id: probability}``.

    Any ``open_spiel.python.policy.Policy`` (e.g. the ``TabularPolicy`` returned
    by :func:`pokereval.solver.nash.solve_nash`, or ``UniformRandomPolicy``)
    satisfies this.
    """

    def action_probabilities(self, state) -> dict[int, float]:  # pragma: no cover
        ...


@dataclass
class LBRResult:
    """The outcome of a one-seat Local Best Response.

    Attributes
    ----------
    seat:
        The seat LBR played (0 or 1); the opponent occupied the other seat.
    value:
        LBR's expected return (chips/hand) in ``seat`` against the opponent.
    strategy:
        The LBR strategy as ``info_state_key -> chosen OpenSpiel action id`` —
        one action per LBR information set (LBR is deterministic given beliefs).
    """

    seat: int
    value: float
    strategy: dict[str, int]


# --- rollout policies (the fixed continuation LBR assumes for its own future) --

def _facing_bet(state) -> bool:
    """Whether the acting player faces an open bet, by replaying the history.

    Mirrors the ``pending_bet`` signal ``iter_nodes`` threads through its walk:
    a bet is open iff the most recent *player* action in the current betting
    round was a ``bet``/``raise``; every chance node (the deal, or Leduc's public
    board card) starts a fresh round with no open bet.  This is variant-general
    and, unlike probing for a ``'Fold'`` label, works for Kuhn (which only ever
    exposes ``'Pass'``/``'Bet'``).
    """
    s = state.get_game().new_initial_state()
    pending = False
    for a in state.history():
        if s.is_chance_node():
            pending = False
        else:
            raw = s.action_to_string(s.current_player(), a).strip().lower()
            pending = raw in ("bet", "raise")
        s = s.child(a)
    return pending


def _call_rollout_action(state) -> int:
    """The check/call action id: stay in the hand, never fold, never raise.

    In Leduc this is always ``'Call'``; in Kuhn it is ``'Bet'`` when facing a bet
    (a call) and ``'Pass'`` otherwise (a check) — resolved via the shared
    :func:`normalize_os_action` semantics rather than hard-coded ids.
    """
    fb = _facing_bet(state)
    player = state.current_player()
    for a in state.legal_actions():
        act = normalize_os_action(state.action_to_string(player, a), fb)
        if act in (Action.CHECK, Action.CALL):
            return a
    return state.legal_actions()[0]


_ROLLOUTS: dict[str, Callable[[object], int]] = {
    "call": _call_rollout_action,
}


def _resolve_rollout(rollout: str) -> Callable[[object], int]:
    try:
        return _ROLLOUTS[rollout]
    except KeyError:
        raise ValueError(
            f"Unknown rollout {rollout!r}; choose one of {sorted(_ROLLOUTS)}"
        ) from None


# --- core LBR ---------------------------------------------------------------

def _rollout_value(state, opponent: OpponentPolicy, lbr_seat: int,
                   roll_action: Callable[[object], int]) -> float:
    """Value to ``lbr_seat`` if LBR follows ``roll_action`` and the opponent
    follows its known strategy for the rest of the hand."""
    if state.is_terminal():
        return state.returns()[lbr_seat]
    if state.is_chance_node():
        return sum(p * _rollout_value(state.child(a), opponent, lbr_seat, roll_action)
                   for a, p in state.chance_outcomes())
    if state.current_player() == lbr_seat:
        a = roll_action(state)
        return _rollout_value(state.child(a), opponent, lbr_seat, roll_action)
    return sum(p * _rollout_value(state.child(a), opponent, lbr_seat, roll_action)
               for a, p in opponent.action_probabilities(state).items() if p > 0.0)


def _lbr_strategy(variant: GameVariant, opponent: OpponentPolicy, lbr_seat: int,
                  roll_action: Callable[[object], int]) -> dict[str, int]:
    """Compute LBR's action at every one of its information sets.

    Walks the tree carrying the opponent+chance *counterfactual* reach (LBR's own
    probabilities factored out, i.e. it descends into all of its actions).  At
    each LBR info set it accumulates, per action, the reach-weighted value of the
    rollout continuation after that action, then takes the argmax.  The rollout
    tail makes each info set's decision independent of LBR's decisions elsewhere,
    so a single traversal suffices.
    """
    game = load_game(variant)
    q: dict[str, dict[int, float]] = {}

    def walk(state, cf: float) -> None:
        if state.is_terminal() or cf == 0.0:
            return
        if state.is_chance_node():
            for a, p in state.chance_outcomes():
                walk(state.child(a), cf * p)
            return
        cur = state.current_player()
        if cur == lbr_seat:
            key = state.information_state_string(cur)
            bucket = q.setdefault(key, {})
            for a in state.legal_actions():
                bucket[a] = bucket.get(a, 0.0) + cf * _rollout_value(
                    state.child(a), opponent, lbr_seat, roll_action)
                walk(state.child(a), cf)  # LBR reach factored out
        else:
            for a, p in opponent.action_probabilities(state).items():
                if p > 0.0:
                    walk(state.child(a), cf * p)

    walk(game.new_initial_state(), 1.0)
    return {key: max(actions, key=actions.get) for key, actions in q.items()}


def _strategy_value(variant: GameVariant, opponent: OpponentPolicy, lbr_seat: int,
                    strategy: dict[str, int],
                    roll_action: Callable[[object], int]) -> float:
    """Expected return to ``lbr_seat`` when LBR plays ``strategy`` (falling back
    to the rollout action at any unreached info set) vs the opponent."""
    game = load_game(variant)

    def val(state) -> float:
        if state.is_terminal():
            return state.returns()[lbr_seat]
        if state.is_chance_node():
            return sum(p * val(state.child(a)) for a, p in state.chance_outcomes())
        cur = state.current_player()
        if cur == lbr_seat:
            key = state.information_state_string(cur)
            a = strategy.get(key)
            if a is None:
                a = roll_action(state)
            return val(state.child(a))
        return sum(p * val(state.child(a))
                   for a, p in opponent.action_probabilities(state).items() if p > 0.0)

    return val(game.new_initial_state())


def lbr_response(variant: GameVariant, opponent: OpponentPolicy, lbr_seat: int,
                 *, rollout: str = "call") -> LBRResult:
    """Local Best Response against ``opponent`` from a single seat.

    Parameters
    ----------
    variant:
        The game variant (KUHN or LEDUC).
    opponent:
        The strategy under test — any object exposing ``action_probabilities``
        (see :class:`OpponentPolicy`).
    lbr_seat:
        The seat (0 or 1) LBR plays; the opponent occupies the other seat.
    rollout:
        The fixed continuation LBR assumes for its own future decisions.  Only
        ``"call"`` (always check/call) is currently implemented — the canonical
        weak rollout from the LBR paper. Taking the best over a richer set of
        rollouts can only *tighten* the resulting lower bound.

    Returns
    -------
    LBRResult
        LBR's expected value and its per-info-set strategy.
    """
    if lbr_seat not in (0, 1):
        raise ValueError(f"lbr_seat must be 0 or 1, got {lbr_seat!r}")
    roll_action = _resolve_rollout(rollout)
    strategy = _lbr_strategy(variant, opponent, lbr_seat, roll_action)
    value = _strategy_value(variant, opponent, lbr_seat, strategy, roll_action)
    return LBRResult(seat=lbr_seat, value=value, strategy=strategy)


def lbr_exploitability(variant: GameVariant, opponent: OpponentPolicy,
                       *, rollout: str = "call") -> float:
    """Seat-averaged Local Best Response value — a lower bound on exploitability.

    Reported in the same NashConv/2 units as
    :func:`pokereval.solver.nash.nash_exploitability`: the mean, over the two
    seats, of the return LBR extracts against ``opponent``.  Because the two
    on-policy seat values sum to zero in a zero-sum game, this equals
    ``(lbr_value_seat0 + lbr_value_seat1) / 2`` and satisfies
    ``lbr_exploitability(σ) ≤ exact_exploitability(σ)`` for every ``σ``.
    """
    total = sum(lbr_response(variant, opponent, seat, rollout=rollout).value
                for seat in (0, 1))
    return total / 2.0


def argmax_policy(variant: GameVariant, base: OpponentPolicy):
    """Collapse ``base`` to its per-node argmax as an OpenSpiel ``TabularPolicy``.

    Each information set is set to probability 1 on the base policy's most likely
    action (ties broken by OpenSpiel's action ordering).  This reconstructs the
    Phase-2 mode-collapsed policy from a Nash policy and is a convenient attack
    target for LBR demos and tests.
    """
    from open_spiel.python import policy as os_policy  # local: only needed here

    game = load_game(variant)
    tab = os_policy.TabularPolicy(game)
    for node in iter_nodes(variant):
        dist = base.action_probabilities(node.os_state)
        best = max(dist, key=dist.get)
        row = tab.policy_for_key(node.info_key)
        # ``policy_for_key`` returns a row indexed by *absolute* action id
        # (length ``num_distinct_actions``), not by legal-action position — so
        # index by the action id itself. Illegal actions keep their 0 default.
        for a in node.os_state.legal_actions():
            row[a] = 1.0 if a == best else 0.0
    return tab
