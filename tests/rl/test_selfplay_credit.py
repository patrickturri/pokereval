import math

import pytest

from pokereval.interface.types import GameVariant
from pokereval.rl.selfplay.credit import (
    CreditAssignmentStats,
    variance_decomposition,
    measure_credit_assignment,
)


# --- pure decomposition (no OpenSpiel needed) -------------------------------

def test_decomposition_matches_hand_computed_values():
    # Group A [0, 4] (mean 2), Group B [10, 14] (mean 12); grand mean 7.
    # between = (2*25 + 2*25)/4 = 25 ; within = (8 + 8)/4 = 4 ; total = 116/4 = 29.
    stats = variance_decomposition([[0.0, 4.0], [10.0, 14.0]])
    assert stats.n_deals == 2
    assert stats.total_hands == 4
    assert stats.grand_mean == pytest.approx(7.0)
    assert stats.between_deal_var == pytest.approx(25.0)
    assert stats.within_deal_var == pytest.approx(4.0)
    assert stats.total_var == pytest.approx(29.0)
    assert stats.card_luck_fraction == pytest.approx(25.0 / 29.0)
    assert stats.variance_reduction_factor == pytest.approx(29.0 / 4.0)


@pytest.mark.parametrize(
    "groups",
    [
        [[1.0, -2.0, 3.0], [4.0, 4.0], [0.0, -1.0, -1.0, 5.0]],  # unequal sizes
        [[7.0], [7.0], [7.0]],                                    # only between-deal
        [[2.0, -2.0], [2.0, -2.0]],                               # only within-deal
        [[0.3, 0.9, -0.4, 1.1, -2.2]],                            # single deal
    ],
)
def test_total_variance_identity_holds_exactly(groups):
    """between + within == total is an algebraic identity, not an approximation."""
    stats = variance_decomposition(groups)
    assert stats.between_deal_var + stats.within_deal_var == pytest.approx(
        stats.total_var, abs=1e-9
    )
    assert 0.0 <= stats.card_luck_fraction <= 1.0
    assert stats.variance_reduction_factor >= 1.0


def test_pure_card_luck_gives_infinite_reduction():
    # Every deal is internally constant but deals differ: deal-conditioning
    # removes ALL variance, so the reduction factor is infinite.
    stats = variance_decomposition([[5.0, 5.0], [9.0, 9.0]])
    assert stats.within_deal_var == pytest.approx(0.0)
    assert stats.card_luck_fraction == pytest.approx(1.0)
    assert math.isinf(stats.variance_reduction_factor)


def test_no_variance_at_all_is_a_no_op():
    stats = variance_decomposition([[3.0, 3.0, 3.0]])
    assert stats.total_var == pytest.approx(0.0)
    assert stats.card_luck_fraction == 0.0
    assert stats.variance_reduction_factor == 1.0


def test_empty_groups_are_ignored():
    stats = variance_decomposition([[], [1.0, 2.0], []])
    assert stats.n_deals == 1
    assert stats.total_hands == 2


def test_no_returns_raises():
    with pytest.raises(ValueError):
        variance_decomposition([])
    with pytest.raises(ValueError):
        variance_decomposition([[], []])


# --- OpenSpiel-backed measurement -------------------------------------------

@pytest.mark.openspiel
def test_measure_credit_assignment_on_leduc_isolates_card_luck():
    stats = measure_credit_assignment(
        GameVariant.LEDUC, n_deals=60, hands_per_deal=12, seed=0
    )
    assert stats.n_deals == 60
    assert stats.total_hands == 60 * 12
    # Identity survives real, noisy rollout data.
    assert stats.between_deal_var + stats.within_deal_var == pytest.approx(
        stats.total_var, abs=1e-9
    )
    # The design's whole premise: a nontrivial share of showdown variance is the
    # deal (card luck), so deal-conditioning strictly reduces the signal's
    # variance. Loose bounds keep this robust across OpenSpiel versions.
    assert 0.0 < stats.card_luck_fraction < 1.0
    assert stats.variance_reduction_factor > 1.0


@pytest.mark.openspiel
def test_measure_credit_assignment_is_deterministic():
    a = measure_credit_assignment(GameVariant.LEDUC, n_deals=20, hands_per_deal=8, seed=3)
    b = measure_credit_assignment(GameVariant.LEDUC, n_deals=20, hands_per_deal=8, seed=3)
    assert a == b
