"""Human-friendly rendering of a decision node for the interactive `play` loop.

The OpenSpiel information-state string carries everything (private card, public
card, pot, betting so far) but is terse; this turns it into a readable prompt so
a person can actually make a decision. Rendering is best-effort and never raises:
anything it cannot parse is simply omitted.
"""

from __future__ import annotations

import re

from ..interface.types import GameVariant, State

_RANKS = ["J", "Q", "K"]  # Kuhn: 0/1/2; Leduc: card // 2 (two of each rank)


def _rank(card: int) -> str:
    return _RANKS[card] if 0 <= card < len(_RANKS) else str(card)


def _describe_kuhn(info_key: str) -> tuple[str, str | None, str]:
    """Return (your_card, board, history) parsed from a Kuhn info string like
    ``'0pb'`` (card digit followed by a p/b action trail)."""
    card = _rank(int(info_key[0])) if info_key and info_key[0].isdigit() else "?"
    trail = info_key[1:]
    moves = {"p": "check/pass", "b": "bet"}
    history = " → ".join(moves.get(c, c) for c in trail) if trail else "(you act first)"
    return card, None, history


def _describe_leduc(info_key: str) -> tuple[str, str | None, str]:
    """Return (your_card, board, history) parsed from a Leduc info string."""
    priv = re.search(r"\[Private: (\d+)\]", info_key)
    card = _rank(int(priv.group(1)) // 2) if priv else "?"
    pub = re.search(r"\[Public: (\d+)\]", info_key)
    board = _rank(int(pub.group(1)) // 2) if pub else None
    pot = re.search(r"\[Pot: (\d+)\]", info_key)
    rnd = re.search(r"\[Round (\d+)\]", info_key)
    bits = []
    if rnd:
        bits.append(f"round {rnd.group(1)}")
    if pot:
        bits.append(f"pot {pot.group(1)}")
    history = ", ".join(bits) if bits else ""
    return card, board, history


def describe(variant: GameVariant, state: State) -> str:
    """A readable multi-line prompt for a human at this decision node."""
    info_key = state.info_state_key or ""
    if variant is GameVariant.KUHN:
        card, board, history = _describe_kuhn(info_key)
    else:
        card, board, history = _describe_leduc(info_key)
    lines = [f"  Your card: {card}"]
    if board:
        lines.append(f"  Board: {board}")
    if history:
        lines.append(f"  Situation: {history}")
    lines.append("  Legal actions: " + ", ".join(a.value for a in state.legal_actions))
    return "\n".join(lines)
