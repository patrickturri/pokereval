"""Data-quality audit for the Phase-2 synthetic-data flywheel.

The RLVR training signal is only as trustworthy as the labels it optimizes
against. Every :class:`~pokereval.synth.types.LabeledSpot` carries a
``nash_action_probs`` distribution that the RL loop consumes as a *verifiable
reward*, and a set of failure-mode ``tags`` that steer which spots the flywheel
generates. If a label is malformed — mass on an action that is not legal at the
state, probabilities that do not sum to one, a ``mixed`` tag that contradicts
the distribution it describes — the reward is silently wrong and the Phase-2
finding rests on sand.

This module is the automated gate. It re-checks, **independently of the solver
that produced the labels**, the invariants the RLVR loop assumes, and reports
coverage statistics (tag counts, mixedness distribution) so the targeted
flywheel's aim can be inspected at a glance. The functions here are pure over
``LabeledSpot``s — no OpenSpiel — so the audit is fast and unit-testable on its
own; the generator's solver dependency lives upstream.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .labeling import MIXED_THRESHOLD, mixedness
from .types import LabeledSpot

# A valid Nash distribution must sum to one; CFR average strategies do so to
# floating-point precision. This tolerance flags anything looser than
# accumulated rounding error, not genuine mis-normalization.
PROB_SUM_TOL = 1e-6
# Probabilities must lie in [0, 1]; the same tolerance guards the endpoints.
PROB_TOL = 1e-9

# Mixedness histogram bucket edges (upper bounds, exclusive). A spot's mixedness
# is 1 - max(prob) in [0, 1); these split "effectively pure" from progressively
# more randomized equilibria.
_HIST_EDGES = (0.1, 0.2, 0.3, 0.4, 0.5)


class SpotIssue(BaseModel):
    """One invariant violation, located to a spot for reproducibility."""

    index: int
    info_state_key: str | None
    kind: str
    detail: str


class SynthAudit(BaseModel):
    """Result of auditing a set of labeled spots.

    ``ok`` (``n_invalid == 0``) is the gate: a green audit certifies that every
    training label is a valid probability distribution over legal actions and
    that its failure-mode tags agree with the distribution. The coverage fields
    describe *what* the flywheel is aiming at.
    """

    variant: str | None = None
    n_spots: int = 0
    n_valid: int = 0
    n_invalid: int = 0
    # Coverage: how many spots carry each failure-mode tag.
    tag_counts: dict[str, int] = Field(default_factory=dict)
    # Mixedness (1 - max prob) distribution across spots.
    mixedness_min: float = 0.0
    mixedness_mean: float = 0.0
    mixedness_max: float = 0.0
    mixedness_histogram: dict[str, int] = Field(default_factory=dict)
    # Tightness of the label invariants — the story numbers ("labels sum to one
    # to within max_prob_sum_error"). 0.0 for an empty set.
    max_prob_sum_error: float = 0.0
    max_out_of_range: float = 0.0
    illegal_action_mass: float = 0.0
    issues: list[SpotIssue] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_invalid == 0


def _histogram_bucket(m: float) -> str:
    lo = 0.0
    for edge in _HIST_EDGES:
        if m < edge:
            return f"[{lo:.1f},{edge:.1f})"
        lo = edge
    return f"[{lo:.1f},1.0)"


def audit_spots(
    spots: list[LabeledSpot],
    variant: str | None = None,
    prob_sum_tol: float = PROB_SUM_TOL,
    prob_tol: float = PROB_TOL,
) -> SynthAudit:
    """Audit a list of labeled spots against the RLVR label invariants.

    Per spot, checks that ``nash_action_probs``:

    1. contains only actions that are **legal** at the spot's state,
    2. has every probability in ``[0, 1]`` (within ``prob_tol``),
    3. **sums to one** (within ``prob_sum_tol``), and
    4. carries tags **consistent** with its distribution (``mixed`` iff
       mixedness ``>= MIXED_THRESHOLD``, exclusive with ``near_deterministic``).

    Aggregates coverage (tag counts, mixedness distribution) and the worst-case
    invariant deviations. Any violation is recorded as a :class:`SpotIssue` and
    marks the spot invalid; a spot may accrue multiple issues but counts once.
    """
    n = len(spots)
    issues: list[SpotIssue] = []
    tag_counts: dict[str, int] = {}
    invalid_indices: set[int] = set()

    mixedness_sum = 0.0
    mix_min = 1.0
    mix_max = 0.0
    histogram: dict[str, int] = {}
    max_sum_err = 0.0
    max_oor = 0.0
    illegal_mass = 0.0

    for i, spot in enumerate(spots):
        key = spot.state.info_state_key
        dist = spot.nash_action_probs
        legal = {a.value for a in spot.state.legal_actions}

        def flag(kind: str, detail: str) -> None:
            issues.append(SpotIssue(index=i, info_state_key=key, kind=kind, detail=detail))
            invalid_indices.add(i)

        # --- tag coverage ---
        for tag in spot.tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

        # --- probability validity ---
        total = 0.0
        for action, prob in dist.items():
            total += prob
            if prob != prob:  # NaN
                flag("nan_probability", f"action {action!r} has NaN probability")
                continue
            if prob < -prob_tol or prob > 1.0 + prob_tol:
                max_oor = max(max_oor, abs(prob - min(max(prob, 0.0), 1.0)))
                flag("prob_out_of_range", f"P({action})={prob:.6g} outside [0,1]")
            if action not in legal:
                if prob > prob_tol:
                    illegal_mass = max(illegal_mass, prob)
                    flag(
                        "illegal_action_mass",
                        f"P({action})={prob:.6g} but {action!r} not in legal "
                        f"{sorted(legal)}",
                    )
                else:
                    flag("illegal_action_key", f"zero-mass action {action!r} not legal")

        if dist:
            sum_err = abs(total - 1.0)
            max_sum_err = max(max_sum_err, sum_err)
            if sum_err > prob_sum_tol:
                flag("prob_sum", f"probabilities sum to {total:.9g} (err {sum_err:.2g})")
        else:
            flag("empty_distribution", "no nash_action_probs")

        # --- tag/distribution consistency ---
        m = mixedness(dist)
        should_be_mixed = m >= MIXED_THRESHOLD
        has_mixed = "mixed" in spot.tags
        has_near_det = "near_deterministic" in spot.tags
        if should_be_mixed and not has_mixed:
            flag("tag_inconsistent", f"mixedness {m:.3g} >= {MIXED_THRESHOLD} but no 'mixed' tag")
        if not should_be_mixed and not has_near_det:
            flag(
                "tag_inconsistent",
                f"mixedness {m:.3g} < {MIXED_THRESHOLD} but no 'near_deterministic' tag",
            )
        if has_mixed and has_near_det:
            flag("tag_inconsistent", "both 'mixed' and 'near_deterministic' tags present")

        # --- mixedness stats (only over well-formed distributions) ---
        if dist:
            mixedness_sum += m
            mix_min = min(mix_min, m)
            mix_max = max(mix_max, m)
            bucket = _histogram_bucket(m)
            histogram[bucket] = histogram.get(bucket, 0) + 1

    n_with_dist = sum(1 for s in spots if s.nash_action_probs)
    n_invalid = len(invalid_indices)
    return SynthAudit(
        variant=variant,
        n_spots=n,
        n_valid=n - n_invalid,
        n_invalid=n_invalid,
        tag_counts=dict(sorted(tag_counts.items())),
        mixedness_min=(mix_min if n_with_dist else 0.0),
        mixedness_mean=(mixedness_sum / n_with_dist if n_with_dist else 0.0),
        mixedness_max=mix_max,
        mixedness_histogram=dict(sorted(histogram.items())),
        max_prob_sum_error=max_sum_err,
        max_out_of_range=max_oor,
        illegal_action_mass=illegal_mass,
        issues=issues,
    )


def render_markdown(audit: SynthAudit) -> str:
    """Human-readable audit summary (used by the CLI's default output)."""
    status = "✅ PASS" if audit.ok else "❌ FAIL"
    lines = [
        f"# Synth data audit — {audit.variant or 'spots'}",
        "",
        f"**{status}** · {audit.n_valid}/{audit.n_spots} spots valid "
        f"({audit.n_invalid} invalid)",
        "",
        "## Label invariants (tightness)",
        "",
        "| Invariant | Worst deviation |",
        "|---|---:|",
        f"| Probabilities sum to 1 | {audit.max_prob_sum_error:.2e} |",
        f"| Probabilities in [0,1] | {audit.max_out_of_range:.2e} |",
        f"| Mass on illegal actions | {audit.illegal_action_mass:.2e} |",
        "",
        "## Coverage",
        "",
        "| Tag | Spots |",
        "|---|---:|",
    ]
    for tag, count in audit.tag_counts.items():
        lines.append(f"| `{tag}` | {count} |")
    lines += [
        "",
        f"Mixedness (1 − max prob): min {audit.mixedness_min:.3f} · "
        f"mean {audit.mixedness_mean:.3f} · max {audit.mixedness_max:.3f}",
        "",
        "| Mixedness bucket | Spots |",
        "|---|---:|",
    ]
    for bucket, count in audit.mixedness_histogram.items():
        lines.append(f"| {bucket} | {count} |")
    if audit.issues:
        lines += ["", "## Issues", ""]
        for issue in audit.issues[:20]:
            lines.append(f"- spot {issue.index} (`{issue.info_state_key}`) — "
                         f"**{issue.kind}**: {issue.detail}")
        if len(audit.issues) > 20:
            lines.append(f"- … and {len(audit.issues) - 20} more")
    return "\n".join(lines)


def build_and_audit(variant, iterations: int = 2000) -> SynthAudit:
    """Build the full labeled-spot set for ``variant`` and audit it.

    Convenience wrapper for the CLI / artifact path — requires OpenSpiel (via the
    generator's solver). Pure-Python callers should use :func:`audit_spots`.
    """
    from ..interface.types import GameVariant
    from .generator import build_labeled_spots

    gv = variant if isinstance(variant, GameVariant) else GameVariant(variant)
    spots = build_labeled_spots(gv, iterations=iterations)
    return audit_spots(spots, variant=gv.value)
