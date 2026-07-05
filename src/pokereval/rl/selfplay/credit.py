"""Credit assignment: measuring how much of a showdown reward is *card luck*.

The Phase-3 design (``docs/specs/2026-06-23-selfplay-design.md``) makes one
non-obvious credit-assignment decision:

    Sample ``G`` complete hands from the *same* dealt cards/board (same chance
    outcomes); the GRPO baseline is the mean learner return **over that group**,
    so the deal's intrinsic card luck cancels and the advantage isolates
    decision quality.

That is a claim about variance, and it can be *measured* offline, with no
account and no solver: play many deals, and for each deal replay ``G`` hands
from the identical cards. The law of total variance then splits the raw
showdown-return variance exactly into two pieces,

    Var(return) = Var(E[return | deal])  +  E[Var(return | deal)]
                  \\_______ card luck ______/   \\____ decision quality ____/
                     (between-deal)                  (within-deal)

The deal-conditioned advantage subtracts the *per-deal* mean, so its variance is
only the within-deal (decision) term — the between-deal card-luck term is
removed from the learning signal. A naive baseline that pools all deals subtracts
the *grand* mean instead, so its advantage carries the full variance, card luck
and all. The ratio of the two is the variance-reduction factor deal-conditioning
buys.

This is the same principle behind duplicate/antithetic scoring in poker
evaluation — AIVAT (Burch, Schmid, Moravčík & Bowling, *AIVAT: A New Variance
Reduction Technique for Agent Evaluation in Imperfect Information Games*, AAAI
2018) and the duplicate matches used to certify Libratus/Pluribus (Brown &
Sandholm, *Science* 2019) — and behind the group-relative baseline in GRPO
(Shao et al., *DeepSeekMath*, 2024): condition out the variance you did not
choose, keep only the variance you did.

Nothing here consults the CFR solver; the game engine alone produces the
returns. The pure decomposition (:func:`variance_decomposition`) needs no
OpenSpiel and is exact for arbitrary group sizes; :func:`measure_credit_assignment`
adds the OpenSpiel rollout that produces the grouped returns.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class CreditAssignmentStats:
    """Variance decomposition of grouped (deal-conditioned) showdown returns.

    All variances are population variances over the sampled returns, so the
    identity ``total_var == between_deal_var + within_deal_var`` holds *exactly*
    (up to floating point) regardless of how many hands each deal contributed.
    """

    n_deals: int
    total_hands: int
    grand_mean: float
    between_deal_var: float  # Var(E[return | deal]) — intrinsic card luck
    within_deal_var: float   # E[Var(return | deal)] — decision quality / play noise
    total_var: float         # Var(return) — what a pooled (naive) baseline sees
    card_luck_fraction: float          # between / total  ∈ [0, 1]
    variance_reduction_factor: float   # total / within  ≥ 1 (∞ if within == 0)


def variance_decomposition(returns_by_deal: Sequence[Sequence[float]]) -> CreditAssignmentStats:
    """Split grouped returns into between-deal (card luck) and within-deal terms.

    ``returns_by_deal[d]`` is the list of learner returns from ``G`` hands played
    on deal ``d`` (identical cards). Groups may be of unequal size; empty groups
    are ignored. Raises ``ValueError`` if no returns are supplied at all.

    Uses the count-weighted population form of the law of total variance, so
    ``between + within == total`` is an algebraic identity here, not an
    approximation — a strong invariant for tests to pin down.
    """
    groups = [list(g) for g in returns_by_deal if len(g) > 0]
    total_hands = sum(len(g) for g in groups)
    if total_hands == 0:
        raise ValueError("variance_decomposition needs at least one return")

    all_returns = [r for g in groups for r in g]
    grand_mean = sum(all_returns) / total_hands

    deal_means = [sum(g) / len(g) for g in groups]

    # between-deal = sum_d n_d (mean_d - grand)^2 / N
    between = sum(
        len(g) * (m - grand_mean) ** 2 for g, m in zip(groups, deal_means)
    ) / total_hands
    # within-deal = sum_d sum_i (r_i - mean_d)^2 / N
    within = sum(
        (r - m) ** 2 for g, m in zip(groups, deal_means) for r in g
    ) / total_hands
    total = sum((r - grand_mean) ** 2 for r in all_returns) / total_hands

    card_luck_fraction = between / total if total > 0 else 0.0
    if within > 0:
        variance_reduction_factor = total / within
    else:
        # Every deal is internally constant: deal-conditioning removes *all*
        # variance (perfect cancellation) when there is any between-deal spread.
        variance_reduction_factor = float("inf") if total > 0 else 1.0

    return CreditAssignmentStats(
        n_deals=len(groups),
        total_hands=total_hands,
        grand_mean=grand_mean,
        between_deal_var=between,
        within_deal_var=within,
        total_var=total,
        card_luck_fraction=card_luck_fraction,
        variance_reduction_factor=variance_reduction_factor,
    )


def measure_credit_assignment(
    variant,
    *,
    n_deals: int = 200,
    hands_per_deal: int = 16,
    temperature: float = 1.0,
    seed: int = 0,
) -> CreditAssignmentStats:
    """Play ``n_deals`` deals × ``hands_per_deal`` replays and decompose the variance.

    The policy is a fresh **uniform** :class:`TabularPolicy` playing against a
    frozen snapshot of itself — the exact learner/opponent setup the self-play
    loop starts from — so the within-deal spread is pure play randomness and the
    between-deal spread is pure card luck. Alternates ``learner_seat`` across
    deals just as the training loop does, so both positions are represented.

    OpenSpiel is required (imported lazily): the returns come from real Leduc
    hands. Deterministic under ``seed``.
    """
    # Deferred OpenSpiel-dependent imports so importing this module never needs
    # pyspiel (mirrors tabular.py's structure).
    from ...interface.types import GameVariant
    from ...engine.kuhn_leduc import load_game
    from .game import sample_deal
    from .rollout import play_group
    from .tabular import TabularPolicy

    variant = GameVariant(variant) if not isinstance(variant, GameVariant) else variant
    game = load_game(variant)
    rng = random.Random(seed)
    learner = TabularPolicy(seed=seed)
    opponent = learner.snapshot()  # frozen copy of the same uniform policy

    def _identity_encode(text: str):  # the decomposition ignores token ids
        return text

    returns_by_deal: list[list[float]] = []
    for d in range(n_deals):
        deal = sample_deal(game, rng)
        learner_seat = d % 2  # alternate positions, as the loop does
        results = play_group(
            game, variant, deal, learner, opponent, learner_seat,
            _identity_encode, temperature, hands_per_deal,
        )
        returns_by_deal.append([hr.learner_return for hr in results])

    return variance_decomposition(returns_by_deal)
