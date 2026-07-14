"""Tests for the tabular self-play seed-robustness harness.

The aggregation (mean/std, beats-uniform / below-RLVR counts) is pure Python and
runs with no OpenSpiel. The end-to-end sweep — every seed's time-average policy
beats its uniform start — is OpenSpiel-gated and kept small/deterministic.
"""

import dataclasses

import pytest

from pokereval.rl.selfplay.robustness import (
    RLVR_REFERENCE,
    RobustnessReport,
    SeedResult,
    run_seed_sweep,
)


def _row(seed, before, after, gb=2.4, ga=2.3):
    return SeedResult(seed=seed, before_mixed=before, after_mixed=after,
                      before_greedy=gb, after_greedy=ga)


# --- pure-Python aggregation ------------------------------------------------

def test_seed_result_mixed_drop():
    assert _row(0, 2.37, 1.60).mixed_drop == pytest.approx(0.77)


def test_summary_empty_sweep():
    s = RobustnessReport().summary()
    assert s["n_seeds"] == 0
    assert "after_mixed" not in s


def test_summary_aggregates_mean_std_and_counts():
    report = RobustnessReport(seeds=[
        _row(0, 2.37, 1.5),   # beats uniform, below RLVR
        _row(1, 2.37, 1.7),   # beats uniform, below RLVR
        _row(2, 2.37, 1.9),   # beats uniform, ABOVE RLVR (1.9 > 1.75)
        _row(3, 2.37, 2.5),   # worse than uniform
    ])
    s = report.summary()
    assert s["n_seeds"] == 4
    assert s["after_mixed"]["mean"] == pytest.approx((1.5 + 1.7 + 1.9 + 2.5) / 4)
    assert s["after_mixed"]["min"] == pytest.approx(1.5)
    assert s["after_mixed"]["max"] == pytest.approx(2.5)
    assert s["after_mixed"]["std"] > 0.0
    # three of four improved on the uniform start; two of those cleared 1.75
    assert s["n_beat_uniform"] == 3
    assert s["frac_beat_uniform"] == pytest.approx(0.75)
    assert s["n_below_rlvr"] == 2
    assert s["frac_below_rlvr"] == pytest.approx(0.5)
    assert s["rlvr_reference"] == RLVR_REFERENCE


def test_summary_single_seed_has_zero_std():
    s = RobustnessReport(seeds=[_row(0, 2.37, 1.6)]).summary()
    assert s["after_mixed"]["std"] == 0.0
    assert s["after_mixed"]["mean"] == pytest.approx(1.6)


def test_to_dict_roundtrips_rows_and_summary():
    report = RobustnessReport(seeds=[_row(0, 2.37, 1.6), _row(1, 2.37, 1.4)])
    d = report.to_dict()
    assert [r["seed"] for r in d["seeds"]] == [0, 1]
    assert d["seeds"][0]["after_mixed"] == pytest.approx(1.6)
    assert d["summary"]["n_seeds"] == 2


# --- end-to-end sweep (OpenSpiel) -------------------------------------------

@pytest.mark.openspiel
def test_run_seed_sweep_every_seed_beats_uniform():
    from pokereval.interface.types import GameVariant
    from pokereval.synth.generator import build_labeled_spots
    from pokereval.rl.dataset import split_spots
    from pokereval.rl.config import RLConfig

    variant = GameVariant.LEDUC
    spots = build_labeled_spots(variant, iterations=200)
    train, eval_spots = split_spots(spots, 0.2, 0)
    all_spots = list(train) + list(eval_spots)

    cfg = dataclasses.replace(
        RLConfig(), variant="leduc", num_steps=200, deals_per_step=10,
        hands_per_deal=6, learning_rate=0.4, temperature=1.0,
        opponent_refresh_every=10, eval_samples=16,
    )
    seeds = [0, 1, 2]
    report = run_seed_sweep(cfg, all_spots, eval_spots, seeds)

    assert [r.seed for r in report.seeds] == seeds
    summary = report.summary()
    assert summary["n_seeds"] == 3
    # a genuine, low-variance learning result: every seed's time-average policy
    # is clearly less exploitable than its own uniform starting point.
    assert summary["n_beat_uniform"] == 3
    assert summary["after_mixed"]["mean"] < summary["before_mixed"]["mean"] - 0.25
    # the sweep varies only the training seed and the initial policy is uniform
    # regardless of seed, so the deterministic greedy start is identical across
    # seeds (mixed is Monte-Carlo sampled, so it may wobble slightly).
    before_greedy = [r.before_greedy for r in report.seeds]
    assert max(before_greedy) - min(before_greedy) == pytest.approx(0.0, abs=1e-9)
