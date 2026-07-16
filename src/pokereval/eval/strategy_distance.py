"""Strategy distance to Nash: a strategy-space companion to exploitability.

Exploitability answers "how many chips does a best-responder win against this
policy" — a *consequence* metric, measured in chips, that requires a
best-response traversal of the game tree. It says nothing *directly* about how
far the policy's mixed strategy sits from the equilibrium mix. This module adds
that missing strategy-space view: the per-info-state distance between a policy's
action distribution and the CFR Nash distribution.

Why it matters here. PokerEval's thesis is that a poker equilibrium *mixes*, and
that collapsing onto a single action (the Phase-2 RLVR failure) is what raises
exploitability. ``metric_divergence`` shows the most-cited LLM-poker score,
action-match, is *blind* to that collapse — it keeps rising as the policy
collapses onto its argmax. Strategy distance is the metric that behaves
correctly: it is minimised exactly at the Nash mix and rises as the policy is
sharpened toward its argmax, **rank-tracking exploitability** across a
temperature sweep where action-match does the opposite. So it is (a) the right
cheap proxy for "is this policy learning the equilibrium *mix*?" and (b)
computable in ``O(nodes)`` from the Nash reference alone — no best-response
game-tree traversal, unlike exploitability.

Distance measures (per info state, over legal actions):

- **L1** — ``sum |π(a) − nash(a)|``, range ``[0, 2]``; total variation is L1/2.
  The headline: bounded, symmetric, and directly interpretable as the
  probability mass a policy would have to move to become Nash at that node.
- **Jensen–Shannon divergence** — the symmetrised, always-finite, bounded
  (``≤ log 2`` nats) information-theoretic distance. Reported alongside L1 for
  rigour; unlike KL it stays finite when a collapsed policy zeroes a Nash-support
  action (KL(nash‖π) → ∞ there).

Distances are aggregated as an unweighted mean over decision nodes, reported both
over *all* nodes and over the **mixed** Nash nodes — the ones the equilibrium
actually mixes at (more than one action carries Nash mass), where any policy that
discards mixing is penalised and near-pure nodes don't dilute the signal.

References: L1 / total-variation distance to equilibrium is the standard
convergence measure in regret-minimisation and fictitious-play analysis
(Zinkevich et al., 2007; Heinrich & Silver, 2016).
"""
from __future__ import annotations

import math

from pydantic import BaseModel

from ..interface.types import GameVariant
from .metric_divergence import (
    DEFAULT_TAUS,
    Dist,
    DistByKey,
    _normalize_int_keys,
    _point_mass,
    _uniform_over_support,
    action_match_rate,
    argmax_by_key,
    sharpened,
)

# A Nash action counts as part of a "mix" when its probability clears this
# floor; a node is *mixed* when two or more actions clear it. Matches the
# near-pure pruning threshold used by leak_attribution.
MIX_THRESHOLD = 1e-3


# --- pure-math core (no OpenSpiel) -------------------------------------------

def l1_distance(p: Dist, q: Dist) -> float:
    """L1 distance between two action distributions, ``sum_a |p(a) − q(a)|``.

    Range ``[0, 2]`` for probability distributions; total variation is this / 2.
    Missing actions are treated as zero mass, so distributions over different
    supports compare correctly.
    """
    keys = set(p) | set(q)
    return sum(abs(float(p.get(a, 0.0)) - float(q.get(a, 0.0))) for a in keys)


def js_divergence(p: Dist, q: Dist) -> float:
    """Jensen–Shannon divergence (in nats) between two action distributions.

    Symmetric and always finite (bounded by ``log 2``): ``JS = ½KL(p‖m) +
    ½KL(q‖m)`` with ``m = ½(p+q)``. Terms where a distribution has zero mass
    drop out (``0·log 0 = 0``), so it is well defined even against a collapsed
    (point-mass) policy, unlike a raw KL to/from Nash.
    """
    keys = set(p) | set(q)
    m = {a: 0.5 * (float(p.get(a, 0.0)) + float(q.get(a, 0.0))) for a in keys}

    def _kl(a_dist: Dist) -> float:
        total = 0.0
        for a in keys:
            pa = float(a_dist.get(a, 0.0))
            if pa > 0.0 and m[a] > 0.0:
                total += pa * math.log(pa / m[a])
        return total

    return 0.5 * _kl(p) + 0.5 * _kl(q)


def support_size(dist: Dist, threshold: float = MIX_THRESHOLD) -> int:
    """Number of actions carrying more than ``threshold`` probability mass."""
    return sum(1 for prob in dist.values() if float(prob) > threshold)


def is_mixed(nash_dist: Dist, threshold: float = MIX_THRESHOLD) -> bool:
    """Whether a Nash node genuinely mixes (≥ 2 actions above ``threshold``)."""
    return support_size(nash_dist, threshold) > 1


# --- aggregation --------------------------------------------------------------

class NodeDistance(BaseModel):
    """Per-info-state distance of a policy from Nash at one decision node."""

    key: str
    l1: float
    js: float
    mixed: bool  # whether the Nash strategy mixes here


def node_distances(
    policy_by_key: DistByKey,
    nash_by_key: DistByKey,
    threshold: float = MIX_THRESHOLD,
) -> list[NodeDistance]:
    """Distance of ``policy_by_key`` from ``nash_by_key`` at every Nash node.

    A node absent from the policy is treated as the uniform-over-support policy
    (the ``TabularPolicy`` default the exploitability solver also assumes), so
    the two metrics measure the *same* implied policy.
    """
    rows: list[NodeDistance] = []
    for key, nash in nash_by_key.items():
        legal = list(nash.keys())
        pol = policy_by_key.get(key)
        if not pol:
            pol = {a: 1.0 / len(legal) for a in legal} if legal else {}
        rows.append(
            NodeDistance(
                key=key,
                l1=l1_distance(pol, nash),
                js=js_divergence(pol, nash),
                mixed=is_mixed(nash, threshold),
            )
        )
    return rows


def mean_distances(
    policy_by_key: DistByKey,
    nash_by_key: DistByKey,
    mixed_only: bool = False,
    threshold: float = MIX_THRESHOLD,
) -> tuple[float, float, int]:
    """Mean (L1, JS) distance over nodes, optionally restricted to mixed nodes.

    Returns ``(mean_l1, mean_js, n_nodes)``; ``(0.0, 0.0, 0)`` when no node
    qualifies (e.g. ``mixed_only`` on a game with no mixed Nash nodes).
    """
    rows = node_distances(policy_by_key, nash_by_key, threshold)
    if mixed_only:
        rows = [r for r in rows if r.mixed]
    if not rows:
        return 0.0, 0.0, 0
    return (
        sum(r.l1 for r in rows) / len(rows),
        sum(r.js for r in rows) / len(rows),
        len(rows),
    )


# --- panel -------------------------------------------------------------------

class DistanceRow(BaseModel):
    name: str
    tau: float | None = None
    mean_l1_all: float
    mean_l1_mixed: float
    mean_js_mixed: float
    mixed_exploitability: float
    action_match: float


def evaluate_panel(
    variant: str | GameVariant,
    iterations: int = 2000,
    taus: tuple[float, ...] = DEFAULT_TAUS,
) -> list[DistanceRow]:
    """Score solver-derived policies on strategy distance, exploitability, and
    action-match at once — credential-free (no model, no API keys).

    The panel is the same family ``metric_divergence`` uses (the Nash mix, its
    argmax collapse, uniform-over-support, and a temperature sweep), so the two
    analyses read side by side: this one adds the strategy-space column that
    *tracks* exploitability where action-match fails to. OpenSpiel is imported
    lazily so the pure-math helpers above stay importable without pyspiel.
    """
    from ..solver.nash import (
        exploitability_of_distribution,
        nash_probs_by_key,
    )

    var = GameVariant(variant) if not isinstance(variant, GameVariant) else variant
    nash_int = _normalize_int_keys(nash_probs_by_key(var, iterations))
    nash_argmax = argmax_by_key(nash_int)

    def row(name: str, dist: DistByKey, tau: float | None) -> DistanceRow:
        l1_all, _js_all, _ = mean_distances(dist, nash_int, mixed_only=False)
        l1_mixed, js_mixed, _ = mean_distances(dist, nash_int, mixed_only=True)
        return DistanceRow(
            name=name,
            tau=tau,
            mean_l1_all=l1_all,
            mean_l1_mixed=l1_mixed,
            mean_js_mixed=js_mixed,
            mixed_exploitability=exploitability_of_distribution(var, dist),
            action_match=action_match_rate(dist, nash_argmax),
        )

    rows: list[DistanceRow] = [
        row("nash_mixed", nash_int, None),
        row("nash_greedy", _point_mass(nash_argmax), None),
        row("uniform", _uniform_over_support(nash_int), None),
    ]
    for tau in sorted(taus, reverse=True):
        rows.append(row(f"sharpened τ={tau:g}", sharpened(nash_int, tau), tau))
    return rows


# --- rendering ----------------------------------------------------------------

def render_panel_markdown(rows: list[DistanceRow]) -> str:
    header = (
        "| Policy | τ | L1→Nash (all) | L1→Nash (mixed) ↓ | JS→Nash (mixed) | "
        "Mixed Expl. | Action-Match |"
    )
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        tau = f"{r.tau:g}" if r.tau is not None else "—"
        lines.append(
            f"| {r.name} | {tau} | {r.mean_l1_all:.3f} | {r.mean_l1_mixed:.3f} | "
            f"{r.mean_js_mixed:.3f} | {r.mixed_exploitability:.4f} | "
            f"{r.action_match:.3f} |"
        )
    return "\n".join(lines)


def verdict(rows: list[DistanceRow]) -> str:
    by = {r.name: r for r in rows}
    parts: list[str] = []
    mixed, greedy = by.get("nash_mixed"), by.get("nash_greedy")
    if mixed and greedy:
        parts.append(
            f"The Nash mix is the unique floor: L1→Nash on the mixed nodes is "
            f"{mixed.mean_l1_mixed:.3f} for `nash_mixed` and rises to "
            f"{greedy.mean_l1_mixed:.3f} once the policy collapses onto its argmax "
            f"(`nash_greedy`), whose exploitability is correspondingly worse "
            f"({greedy.mixed_exploitability:.3f} vs {mixed.mixed_exploitability:.3f}) "
            f"even though its action-match is a perfect {greedy.action_match:.2f}."
        )
    # The robust contrast lives on the *collapse* side (τ ≤ 1): as the policy is
    # sharpened toward its argmax, L1 distance and exploitability both climb —
    # while action-match climbs too, i.e. it *rewards* the collapse the other two
    # penalise. (On the flatter τ > 1 side a finite-iteration CFR reference is
    # itself slightly exploitable, so exploitability's exact minimum can sit just
    # off τ=1; L1, measured against that reference, floors exactly at it.)
    collapse = sorted(
        (r for r in rows if r.tau is not None and r.tau <= 1.0),
        key=lambda r: r.tau, reverse=True,
    )
    if len(collapse) >= 3:
        l1s = [r.mean_l1_mixed for r in collapse]
        expl = [r.mixed_exploitability for r in collapse]
        am = [r.action_match for r in collapse]
        both_rise = l1s == sorted(l1s) and expl == sorted(expl)
        am_rises = am == sorted(am)
        hi, lo = collapse[0], collapse[-1]
        parts.append(
            f"Sharpening toward the argmax (τ {hi.tau:g}→{lo.tau:g}) "
            f"{'raises both L1 distance and exploitability' if both_rise else 'moves L1 and exploitability'} "
            f"(L1 {hi.mean_l1_mixed:.2f}→{lo.mean_l1_mixed:.2f}, expl "
            f"{hi.mixed_exploitability:.2f}→{lo.mixed_exploitability:.2f}) — yet "
            f"action-match {'rises' if am_rises else 'moves'} {hi.action_match:.2f}→{lo.action_match:.2f}, "
            f"rewarding the very collapse the other two penalise."
        )
    parts.append(
        "Strategy distance is the strategy-space metric that moves with "
        "exploitability — and it costs an O(nodes) pass, not a best-response solve."
    )
    return " ".join(parts)
