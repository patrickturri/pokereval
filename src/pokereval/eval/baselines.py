"""Naive-baseline exploitability ladder: calibrate the headline metric.

PokerEval's headline number is whole-policy **exploitability vs CFR** — chips/hand
a best-responder extracts, ``0`` = Nash. The Phase-2 write-up quotes a handful of
these (uniform-random ~2.37, the collapsed RLVR policy 1.75, Nash 0), but a reader
has no anchor for what they *mean*: is 1.75 "almost solved" or "barely better than
random"? Exploitability has no natural unit, so a bare number is hard to reason
about.

This module builds that missing scale — a ladder of **naive, solver-free**
fixed-action policies, each defined structurally on a node's *legal actions* and
never consulting the Nash solution:

- ``always_fold``      — *the nit*: fold whenever facing a bet, else check.
- ``calling_station``  — *never folds, never raises*: call/check every decision.
- ``maniac``           — *maximally aggressive*: raise/bet whenever legal.
- ``uniform_random``   — uniform over the legal actions at each node.

These bracket the exploitability axis with policies anyone can picture. Two
solver-derived rows are included as reference anchors so the ladder is
self-contained and every number in it is reproduced live: ``nash_mixed`` (the
equilibrium, ≈ 0) and ``nash_greedy`` (the argmax collapse — the exact policy the
Phase-2 RLVR run collapsed onto, ~1.75 on Leduc).

The payoff is a calibrated verdict: on Leduc the collapsed RLVR policy is *no less*
exploitable than a bot that simply folds every hand, and it is beaten by a naive
calling station — which sharpens, rather than merely asserts, the Phase-2 negative
result. The solver is consulted only to *score* exploitability, exactly as in the
model evals. Credential-free: no model, no API keys.
"""
from __future__ import annotations

from pydantic import BaseModel

from ..interface.types import GameVariant

# Action-preference order for each naive policy. The engine guarantees that every
# decision node exposes either "check" or "call" (you can always stay in the hand
# cheaply), so a preference that lists both keeps every policy total — it always
# finds a legal action to take.
NAIVE_POLICIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "always_fold": (
        "The nit: folds whenever facing a bet, else checks.",
        ("fold", "check", "call", "bet", "raise"),
    ),
    "calling_station": (
        "Never folds, never raises: calls or checks every decision.",
        ("call", "check", "bet", "raise", "fold"),
    ),
    "maniac": (
        "Maximally aggressive: raises or bets whenever legal.",
        ("raise", "bet", "call", "check", "fold"),
    ),
}

# Description shown for the uniform-random policy (handled separately: it is a
# mixed, not a fixed-action, strategy).
UNIFORM_DESCRIPTION = "Uniform over the legal actions at each node."


class LadderRow(BaseModel):
    name: str
    description: str
    exploitability: float
    kind: str  # "naive" (solver-free heuristic) or "reference" (solver-derived anchor)


# --- pure choice selection (no OpenSpiel) ------------------------------------

def choose_by_preference(os_legal: dict[str, int], preference: tuple[str, ...]) -> int:
    """Pick the OpenSpiel action id for the first preferred action that is legal.

    ``os_legal`` maps an ``Action`` value (e.g. ``"call"``) to its OpenSpiel action
    id. Falls back to the first legal action if none of ``preference`` is present
    (should not happen for the built-in policies, which all list ``check``/``call``).
    """
    for action_value in preference:
        if action_value in os_legal:
            return os_legal[action_value]
    return next(iter(os_legal.values()))


def naive_choices(
    os_legal_by_key: dict[str, dict[str, int]], preference: tuple[str, ...]
) -> dict[str, int]:
    """Build a deterministic ``info_key -> os_action_id`` map for a naive policy."""
    return {
        key: choose_by_preference(os_legal, preference)
        for key, os_legal in os_legal_by_key.items()
    }


def uniform_distribution(
    os_legal_by_key: dict[str, dict[str, int]]
) -> dict[str, dict[int, float]]:
    """Uniform mixed strategy over each node's legal actions."""
    out: dict[str, dict[int, float]] = {}
    for key, os_legal in os_legal_by_key.items():
        ids = list(os_legal.values())
        if ids:
            out[key] = {i: 1.0 / len(ids) for i in ids}
    return out


# --- ladder (OpenSpiel-gated) ------------------------------------------------

def evaluate_ladder(variant: str | GameVariant, iterations: int = 2000) -> list[LadderRow]:
    """Measure the exploitability of every ladder policy, sorted ascending.

    Credential-free: naive policies are built from legal actions alone; the two
    reference rows come from the CFR Nash solution. Imports the OpenSpiel-backed
    engine/solver lazily so the pure helpers above stay importable without pyspiel.
    """
    from ..engine.kuhn_leduc import iter_nodes
    from ..solver.nash import (
        nash_probs_by_key,
        exploitability_of_choices,
        exploitability_of_distribution,
    )

    var = GameVariant(variant) if not isinstance(variant, GameVariant) else variant
    os_legal_by_key = {node.info_key: dict(node.os_legal) for node in iter_nodes(var)}

    rows: list[LadderRow] = []
    for name, (desc, preference) in NAIVE_POLICIES.items():
        choices = naive_choices(os_legal_by_key, preference)
        rows.append(LadderRow(
            name=name,
            description=desc,
            exploitability=float(exploitability_of_choices(var, choices)),
            kind="naive",
        ))
    rows.append(LadderRow(
        name="uniform_random",
        description=UNIFORM_DESCRIPTION,
        exploitability=float(
            exploitability_of_distribution(var, uniform_distribution(os_legal_by_key))
        ),
        kind="naive",
    ))

    # Reference anchors from the CFR Nash solution (keyed by stringified os id).
    nash = {
        key: {int(a): float(p) for a, p in dist.items()}
        for key, dist in nash_probs_by_key(var, iterations).items()
    }
    nash_argmax = {k: int(max(d, key=d.get)) for k, d in nash.items() if d}
    rows.append(LadderRow(
        name="nash_greedy",
        description="Collapsed argmax of Nash — the Phase-2 RLVR mode collapse.",
        exploitability=float(exploitability_of_choices(var, nash_argmax)),
        kind="reference",
    ))
    rows.append(LadderRow(
        name="nash_mixed",
        description="The Nash equilibrium mix — the exploitability floor of this eval.",
        exploitability=float(exploitability_of_distribution(var, nash)),
        kind="reference",
    ))

    rows.sort(key=lambda r: r.exploitability)
    return rows


# --- rendering ---------------------------------------------------------------

def render_ladder_markdown(rows: list[LadderRow]) -> str:
    header = "| Policy | Kind | Exploitability ↓ | Description |"
    sep = "|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| `{r.name}` | {r.kind} | {r.exploitability:.4f} | {r.description} |"
        )
    return "\n".join(lines)


def verdict(rows: list[LadderRow]) -> str:
    """A calibrated reading of where the collapsed RLVR policy sits on the ladder."""
    by = {r.name: r for r in rows}
    collapsed = by.get("nash_greedy")
    nash = by.get("nash_mixed")
    parts: list[str] = []
    if collapsed is None or nash is None:
        return "Ladder incomplete: missing reference rows."

    # Naive policies the collapsed RLVR policy is *not* better than.
    worse_or_equal = sorted(
        (r for r in rows
         if r.kind == "naive" and r.exploitability <= collapsed.exploitability + 1e-6),
        key=lambda r: r.exploitability,
    )
    if worse_or_equal:
        names = ", ".join(f"`{r.name}` ({r.exploitability:.2f})" for r in worse_or_equal)
        parts.append(
            f"The collapsed RLVR policy (`nash_greedy`, {collapsed.exploitability:.2f}) is "
            f"no less exploitable than these solver-free heuristics: {names}."
        )
    else:
        parts.append(
            f"The collapsed RLVR policy (`nash_greedy`, {collapsed.exploitability:.2f}) "
            f"beats every naive baseline on this variant."
        )

    parts.append(
        f"The Nash mix (`nash_mixed`, {nash.exploitability:.3f}) is the floor; the gap "
        f"between it and the collapsed policy is the price of throwing away mixing."
    )
    return " ".join(parts)
