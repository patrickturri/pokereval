import random

import pytest

from pokereval.interface.types import GameVariant
from pokereval.engine.kuhn_leduc import load_game
from pokereval.rl.sampler import MockSamplingClient
from pokereval.rl.selfplay.head2head import duplicate_h2h


def _first_legal(prompt: str) -> str:
    line = next(l for l in prompt.splitlines() if l.startswith("Legal actions:"))
    return line.split(":", 1)[1].split(",")[0].strip()


_ENCODE = lambda s: [ord(c) for c in s]  # noqa: E731


@pytest.mark.openspiel
def test_identical_policies_net_exactly_zero():
    # Two identical deterministic policies: under seat-swap duplicate scoring each
    # deal cancels exactly (one orientation's win is the mirror's loss), so the
    # net edge is 0 to floating-point tolerance regardless of the deals sampled.
    game = load_game(GameVariant.LEDUC)
    pol = MockSamplingClient(action_for=_first_legal)
    res = duplicate_h2h(
        game, GameVariant.LEDUC, pol, pol, _ENCODE,
        n_deals=50, temperature=1.0, rng=random.Random(0),
    )
    assert res.n_deals == 50
    assert abs(res.chips_per_hand) < 1e-9


@pytest.mark.openspiel
def test_result_is_antisymmetric_under_swapping_a_and_b():
    # duplicate_h2h(A, B) == -duplicate_h2h(B, A) on the SAME deals: swapping the
    # roles negates every per-deal net. Re-seed the rng so both draws see the
    # identical deal set.
    game = load_game(GameVariant.LEDUC)
    a = MockSamplingClient(fixed_action="fold")   # folds whenever facing a bet
    b = MockSamplingClient(fixed_action="raise")  # bets whenever it legally can
    ab = duplicate_h2h(game, GameVariant.LEDUC, a, b, _ENCODE,
                       n_deals=40, temperature=1.0, rng=random.Random(7))
    ba = duplicate_h2h(game, GameVariant.LEDUC, b, a, _ENCODE,
                       n_deals=40, temperature=1.0, rng=random.Random(7))
    assert abs(ab.chips_per_hand + ba.chips_per_hand) < 1e-9


@pytest.mark.openspiel
def test_folder_loses_to_aggressor_directionally():
    # A policy that folds to every bet must lose chips, net, to one that always
    # raises — in both seat orientations the folder surrenders the pot. The sign
    # is robust; assert it strictly.
    game = load_game(GameVariant.LEDUC)
    folder = MockSamplingClient(fixed_action="fold")
    raiser = MockSamplingClient(fixed_action="raise")
    res = duplicate_h2h(game, GameVariant.LEDUC, folder, raiser, _ENCODE,
                        n_deals=40, temperature=1.0, rng=random.Random(1))
    assert res.chips_per_hand < 0.0


@pytest.mark.openspiel
def test_deterministic_under_fixed_seed():
    game = load_game(GameVariant.LEDUC)
    a = MockSamplingClient(fixed_action="fold")
    b = MockSamplingClient(fixed_action="raise")
    kwargs = dict(n_deals=20, temperature=1.0)
    r1 = duplicate_h2h(game, GameVariant.LEDUC, a, b, _ENCODE, rng=random.Random(3), **kwargs)
    r2 = duplicate_h2h(game, GameVariant.LEDUC, a, b, _ENCODE, rng=random.Random(3), **kwargs)
    assert r1.chips_per_hand == r2.chips_per_hand


@pytest.mark.openspiel
def test_zero_deals_is_a_safe_noop():
    game = load_game(GameVariant.LEDUC)
    pol = MockSamplingClient(action_for=_first_legal)
    res = duplicate_h2h(game, GameVariant.LEDUC, pol, pol, _ENCODE,
                        n_deals=0, temperature=1.0, rng=random.Random(0))
    assert res.n_deals == 0
    assert res.chips_per_hand == 0.0
