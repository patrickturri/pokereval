"""Interactive heads-up play against a fixed policy — default: the CFR Nash
equilibrium. Fully offline (no API keys, no Tinker).

The point is pedagogical and ties straight to the project's thesis. The CFR Nash
policy has **exploitability 0**, so it cannot be beaten: against it, the best any
challenger can do in the long run is *break even* (by also playing Nash), and a
suboptimal fixed strategy does strictly worse — it gets punished at exactly the
decision nodes where the equilibrium is not indifferent. ``play_match`` alternates
the challenger's seat every hand so the positional component of the game value
cancels, then reports the challenger's realized chips/hand. Empirically (Kuhn,
2000 hands): a Nash challenger nets ~0/hand, an always-aggressive one **loses**
~0.12/hand, an always-passive one ~0.19/hand. Point the *aggressive* challenger at
a ``uniform`` opponent instead and it wins +0.39/hand — you can exploit a bad
strategy, but not the equilibrium.

This module is I/O-free and deterministic under a seed so it is fully testable;
the interactive terminal loop lives in the CLI (`pokereval play`), which supplies
a ``human_fn`` that reads stdin.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from ..interface.types import Action, GameVariant, State

# NOTE: the OpenSpiel-backed helpers (``load_game``/``build_state``/
# ``normalize_os_action``) and the CFR solver (``nash_probs_by_key``) are imported
# lazily inside the functions that need them, so ``Opponent`` and the fixed
# challenger policies below import without ``pyspiel`` — mirroring the deferral in
# ``rl/selfplay/tabular.py``.

# A challenger action source: given the rendered ``State`` and the
# ``os_legal`` map ({Action.value: os_action_id}), return an ``Action.value``.
# The CLI's interactive loop and the auto-policies below both satisfy this.
HumanFn = Callable[[State, "dict[str, int]"], str]


def _node_view(variant: GameVariant, os_state, facing_bet: bool) -> tuple[State, dict[str, int]]:
    """Build a rendered ``State`` + ``os_legal`` for a live decision node.

    ``facing_bet`` is threaded in by the caller (mirroring ``iter_nodes``) rather
    than sniffed from action labels, so the Kuhn ``Pass``/``Bet`` → fold/call/
    check/bet mapping is correct even though Kuhn never exposes a literal ``Fold``
    label. (This is deliberately independent of ``node_to_state``'s label-based
    heuristic.)
    """
    from ..engine.kuhn_leduc import build_state, normalize_os_action

    player = os_state.current_player()
    info_key = os_state.information_state_string(player)
    os_legal: dict[str, int] = {}
    for a in os_state.legal_actions():
        label = os_state.action_to_string(player, a)
        os_legal[normalize_os_action(label, facing_bet).value] = a
    return build_state(variant, info_key, os_legal), os_legal


def _fallback_value(state: State, os_legal: dict[str, int]) -> str:
    """Safe legal action for an illegal/absent challenger choice: fold if legal
    (folding usually just concedes the pot), else the first legal action."""
    if Action.FOLD.value in os_legal:
        return Action.FOLD.value
    return state.legal_actions[0].value


@dataclass
class Opponent:
    """Samples OpenSpiel action ids from a fixed per-info-state distribution.

    ``probs_by_key`` maps ``info_key -> {str(os_action_id): probability}`` — the
    exact shape :func:`nash_probs_by_key` returns. Info states absent from the
    table (or with no legal mass) fall back to a uniform choice over the legal
    ids, so an opponent is always well-defined on the whole tree.
    """

    probs_by_key: dict[str, dict[str, float]]
    name: str = "nash"

    def choose(self, info_key: str, os_ids: list[int], rng: random.Random) -> int:
        dist = self.probs_by_key.get(info_key, {})
        weights = [max(0.0, float(dist.get(str(i), 0.0))) for i in os_ids]
        if sum(weights) <= 0.0:
            weights = [1.0] * len(os_ids)
        return rng.choices(os_ids, weights=weights, k=1)[0]


def nash_opponent(variant: GameVariant, iterations: int = 2000, method: str = "cfr") -> Opponent:
    """The CFR Nash equilibrium as an :class:`Opponent` (exploitability ~0)."""
    from ..solver.nash import nash_probs_by_key

    return Opponent(nash_probs_by_key(variant, iterations, method=method), name="nash")


def uniform_opponent() -> Opponent:
    """A uniform-random opponent — exploitable, for the contrast demo."""
    return Opponent({}, name="uniform")


@dataclass
class Turn:
    """One recorded decision within a hand."""

    seat: int
    is_human: bool
    info_key: str
    action: str  # Action.value chosen


@dataclass
class HandResult:
    returns: list[float]
    human_seat: int
    human_return: float
    turns: list[Turn] = field(default_factory=list)


@dataclass
class MatchResult:
    variant: str
    hands: int
    opponent_name: str
    human_total: float
    human_per_hand: float
    hand_results: list[HandResult] = field(default_factory=list)


def play_hand(game, variant: GameVariant, human_seat: int, human_fn: HumanFn,
              opponent: Opponent, rng: random.Random) -> HandResult:
    """Play one full hand: ``human_fn`` acts at ``human_seat``, ``opponent`` at the
    other seat, chance nodes are sampled from ``rng``. Returns the terminal chips
    and the sequence of decisions."""
    st = game.new_initial_state()
    facing_bet = False
    turns: list[Turn] = []
    while not st.is_terminal():
        if st.is_chance_node():
            outcomes = [a for a, _prob in st.chance_outcomes()]
            st = st.child(rng.choice(outcomes))
            facing_bet = False  # a chance node opens a fresh betting round
            continue
        player = st.current_player()
        state, os_legal = _node_view(variant, st, facing_bet)
        if player == human_seat:
            value = human_fn(state, os_legal)
            if value not in os_legal:
                value = _fallback_value(state, os_legal)
            os_id = os_legal[value]
        else:
            os_id = opponent.choose(state.info_state_key, list(os_legal.values()), rng)
            value = next(v for v, i in os_legal.items() if i == os_id)
        turns.append(Turn(seat=player, is_human=(player == human_seat),
                          info_key=state.info_state_key, action=value))
        raw = st.action_to_string(player, os_id).strip().lower()
        facing_bet = raw in ("bet", "raise")  # opening action → next player faces a bet
        st = st.child(os_id)
    returns = [float(x) for x in st.returns()]
    return HandResult(returns=returns, human_seat=human_seat,
                      human_return=returns[human_seat], turns=turns)


def play_match(variant: GameVariant, opponent: Opponent, human_fn: HumanFn,
               hands: int, seed: int = 0, start_seat: int = 0,
               on_hand: Callable[[int, HandResult], None] | None = None) -> MatchResult:
    """Play ``hands`` hands, alternating the challenger's seat each hand so the
    positional component of the game value cancels. Returns the challenger's
    aggregate chips and per-hand rate."""
    from ..engine.kuhn_leduc import load_game

    game = load_game(variant)
    rng = random.Random(seed)
    results: list[HandResult] = []
    total = 0.0
    for h in range(hands):
        human_seat = (start_seat + h) % 2
        hr = play_hand(game, variant, human_seat, human_fn, opponent, rng)
        total += hr.human_return
        results.append(hr)
        if on_hand is not None:
            on_hand(h, hr)
    per_hand = total / hands if hands else 0.0
    return MatchResult(variant=variant.value, hands=hands, opponent_name=opponent.name,
                       human_total=total, human_per_hand=per_hand, hand_results=results)


# --- Auto challenger policies (non-interactive: CI, `make play`, tests) --------

def make_policy_human(variant: GameVariant, iterations: int = 2000,
                      method: str = "cfr", seed: int = 0) -> HumanFn:
    """A challenger that itself plays the CFR Nash strategy. Nash-vs-Nash nets ~0,
    the canonical "the equilibrium is unbeatable" demonstration."""
    from ..solver.nash import nash_probs_by_key

    probs = nash_probs_by_key(variant, iterations, method=method)
    rng = random.Random(seed)

    def _fn(state: State, os_legal: dict[str, int]) -> str:
        dist = probs.get(state.info_state_key, {})
        weights = [max(0.0, float(dist.get(str(i), 0.0))) for i in os_legal.values()]
        if sum(weights) <= 0.0:
            weights = [1.0] * len(os_legal)
        os_id = rng.choices(list(os_legal.values()), weights=weights, k=1)[0]
        return next(v for v, i in os_legal.items() if i == os_id)
    return _fn


def make_scripted_human(actions: list[str]) -> HumanFn:
    """A challenger that plays a fixed action sequence (test fixture). Exhausted
    or illegal entries fall through to the driver's safe-legal fallback."""
    it = iter(actions)

    def _fn(state: State, os_legal: dict[str, int]) -> str:
        return next(it, "")
    return _fn


def make_fixed_preference_human(order: list[str]) -> HumanFn:
    """A challenger that always takes the first legal action in ``order`` — e.g.
    ``["raise", "bet", "call", "check", "fold"]`` for a maximally aggressive
    challenger. Deterministic, exploitable, and a clean contrast vs. Nash."""
    def _fn(state: State, os_legal: dict[str, int]) -> str:
        for a in order:
            if a in os_legal:
                return a
        return state.legal_actions[0].value
    return _fn


AGGRESSIVE = ["raise", "bet", "call", "check", "fold"]
PASSIVE = ["check", "call", "fold", "bet", "raise"]
