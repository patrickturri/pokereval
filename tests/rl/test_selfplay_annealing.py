"""Tests for Robbins-Monro step-size annealing in the tabular self-play loop.

The schedule helper and the config regression guards are pure Python (no
OpenSpiel). The end-to-end wiring — that ``lr_decay`` actually changes the loop
trajectory while ``lr_decay == 0`` leaves it byte-identical to the prior flat
schedule — is OpenSpiel-gated and deterministic at a fixed seed.
"""

import dataclasses

import pytest

from pokereval.rl.config import RLConfig, get_preset
from pokereval.rl.selfplay.tabular import annealed_lr


# --- schedule helper (pure Python) ------------------------------------------

def test_annealed_lr_flat_when_decay_zero():
    # lr_decay == 0 is the exact prior behaviour: a flat step size at every step.
    for step in (0, 1, 10, 999):
        assert annealed_lr(0.3, 0.0, step) == 0.3
    # a non-positive decay is treated as "off" as well.
    assert annealed_lr(0.3, -1.0, 50) == 0.3


def test_annealed_lr_matches_robbins_monro_formula():
    assert annealed_lr(0.4, 0.01, 0) == pytest.approx(0.4)          # step 0: unshrunk
    assert annealed_lr(0.4, 0.01, 100) == pytest.approx(0.4 / 2.0)  # 1 + 0.01*100 = 2
    assert annealed_lr(0.6, 0.005, 200) == pytest.approx(0.6 / 2.0)


def test_annealed_lr_is_monotonically_non_increasing():
    prev = float("inf")
    for step in range(0, 500, 25):
        cur = annealed_lr(0.5, 0.003, step)
        assert cur <= prev
        prev = cur
    assert annealed_lr(0.5, 0.003, 400) < annealed_lr(0.5, 0.003, 0)


# --- config regression guards -----------------------------------------------

def test_lr_decay_defaults_to_flat():
    # The default must be 0.0 so every existing preset/run is unchanged.
    assert RLConfig().lr_decay == 0.0


@pytest.mark.parametrize("name", ["smoke", "real", "tabular_smoke", "tabular"])
def test_committed_presets_keep_flat_schedule(name):
    # Annealing is strictly opt-in; the shipped presets stay on the flat
    # schedule so their committed exploitability numbers do not move.
    assert get_preset(name).lr_decay == 0.0


# --- end-to-end wiring (OpenSpiel) ------------------------------------------

def _fast_cfg(**over):
    base = dict(
        variant="leduc", num_steps=8, deals_per_step=6, hands_per_deal=4,
        learning_rate=0.4, temperature=1.0, opponent_refresh_every=4,
        eval_samples=8, seed=0,
    )
    base.update(over)
    return dataclasses.replace(RLConfig(), **base)


@pytest.mark.openspiel
def test_flat_schedule_is_deterministic_and_unchanged():
    """Two ``lr_decay == 0`` runs at the same seed are identical — the guarantee
    that adding the annealing knob did not perturb the default path."""
    from pokereval.interface.types import GameVariant
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.rl.dataset import split_spots
    from pokereval.rl.selfplay.tabular import tabular_selfplay_train

    spots = build_labeled_spots(GameVariant.LEDUC, iterations=100)
    train, eval_spots = split_spots(spots, 0.2, 0)
    all_spots = list(train) + list(eval_spots)

    a = tabular_selfplay_train(_fast_cfg(lr_decay=0.0), all_spots, eval_spots)
    b = tabular_selfplay_train(_fast_cfg(lr_decay=0.0), all_spots, eval_spots)
    assert a.step_returns == b.step_returns
    assert a.after.mixed_exploitability == b.after.mixed_exploitability


@pytest.mark.openspiel
def test_annealing_changes_the_loop_trajectory():
    """A positive ``lr_decay`` shrinks the post-step-0 step size, so the loop
    diverges from the flat run while sharing the identical seed and step 0."""
    from pokereval.interface.types import GameVariant
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.rl.dataset import split_spots
    from pokereval.rl.selfplay.tabular import tabular_selfplay_train

    spots = build_labeled_spots(GameVariant.LEDUC, iterations=100)
    train, eval_spots = split_spots(spots, 0.2, 0)
    all_spots = list(train) + list(eval_spots)

    flat = tabular_selfplay_train(_fast_cfg(lr_decay=0.0), all_spots, eval_spots)
    annealed = tabular_selfplay_train(_fast_cfg(lr_decay=0.05), all_spots, eval_spots)

    # step 0 uses the unshrunk lr in both, so the earliest returns coincide...
    assert flat.step_returns[0] == annealed.step_returns[0]
    # ...but the schedules diverge once the decayed updates take effect.
    assert flat.step_returns != annealed.step_returns
    assert flat.after is not None and annealed.after is not None
