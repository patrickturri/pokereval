"""Head-to-head duplicate-deal evaluation for self-play.

Exploitability vs CFR is the *external* yardstick — how many chips a worst-case
best-responder extracts from a policy (0 = Nash). It is the headline metric in
Phase 2/3 and the correct measure of "how far from unexploitable" a policy is.
But it is **not** what self-play directly optimizes. Self-play maximizes chips
won against the *current opponent* — a frozen snapshot of a former self — so its
native progress signal is a head-to-head one: *does the learner beat its former
self?* This module measures that internal signal, complementing (not replacing)
the exploitability-vs-CFR curve.

Duplicate scoring (seat-swap antithetic variates). A naive head-to-head estimate
is dominated by card luck: over a handful of hands one side is simply dealt
better cards. The poker/bridge fix is a *duplicate* table — replay each deal with
the two policies swapped between seats and the **same** dealt cards, then score a
policy by its net over the pair. The deal's intrinsic luck cancels, so the
estimator isolates decision quality and needs far fewer hands for a given
precision. In particular two *identical* deterministic policies net exactly zero
per deal (each wins one orientation and loses the mirror), so the estimator is
unbiased with near-zero variance for small edges. This is the same
variance-reduction principle behind AIVAT (Burch et al., "AIVAT: A New Variance
Reduction Technique for Agent Evaluation in Imperfect Information Games", AAAI
2018) and the duplicate-match evaluation used to certify Libratus and Pluribus
(Brown & Sandholm, *Science* 2019).

Everything here is credential-free and solver-free: the game engine alone scores
the match. The solver is used only by the *separate* exploitability eval.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from ...interface.types import GameVariant
from .game import sample_deal
from .rollout import play_hand


@dataclass
class Head2HeadResult:
    """Outcome of a duplicate head-to-head match, from policy A's perspective.

    ``chips_per_hand`` is A's mean showdown chips against B, averaged over both
    seat orientations of every deal. Positive ⇒ A beats B; it is exactly
    antisymmetric under swapping A and B (see :func:`duplicate_h2h`), and 0 when
    the two policies play identically.
    """

    chips_per_hand: float
    n_deals: int  # distinct deals sampled; each is played twice (seat-swapped)


def duplicate_h2h(
    game,
    variant: GameVariant,
    sampler_a,
    sampler_b,
    encode: Callable[[str], list[int]],
    *,
    n_deals: int,
    temperature: float,
    rng: random.Random,
) -> Head2HeadResult:
    """Score policy *A* against policy *B* over ``n_deals`` duplicate deals.

    Each deal is played twice with the **same** cards: once with A in seat 0 and
    B in seat 1, once with the seats swapped. A's score is its net chips across
    the pair, so the deal's card luck cancels (antithetic variates). The result
    is A's mean chips per hand — equivalently, half A's mean net per deal.

    Deterministic under a fixed ``rng``; call twice with a re-seeded ``rng`` to
    reproduce the exact same deals (e.g. to check ``duplicate_h2h(A, B) ==
    -duplicate_h2h(B, A)``).
    """
    if n_deals <= 0:
        return Head2HeadResult(chips_per_hand=0.0, n_deals=0)

    net = 0.0
    for _ in range(n_deals):
        deal = sample_deal(game, rng)
        # Orientation 1: A in seat 0, B in seat 1.
        r0 = play_hand(
            game, variant, deal, sampler_a, sampler_b, 0, encode, temperature
        ).learner_return
        # Orientation 2: same deal, A in seat 1, B in seat 0.
        r1 = play_hand(
            game, variant, deal, sampler_a, sampler_b, 1, encode, temperature
        ).learner_return
        net += r0 + r1

    return Head2HeadResult(chips_per_hand=net / (2 * n_deals), n_deals=n_deals)
