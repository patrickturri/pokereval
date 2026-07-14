"""Seed-robustness harness for the credential-free tabular self-play result.

The headline offline claim — Leduc mixed-exploitability falls from the uniform
~2.37 toward ~1.6 under the tabular self-play loop — comes from a *single*
stochastic REINFORCE run at one seed. A fair reviewer's first question is "is
that cherry-picked?" This module answers it with zero spend: it re-runs the
*identical* ``tabular_selfplay_train`` loop across N seeds (same data, same
config, only the training randomness varies) and aggregates the before/after
exploitability into a reproducible statistic — mean ± std, min/max, and the
fraction of seeds whose time-average policy beats the uniform baseline and the
collapsed Phase-2 RLVR reference (1.75).

This turns the design spec's deliberately-modest *directional* claim
("self-play reduces exploitability", not "reaches Nash") into something a viewer
can check: a committed ``results/selfplay-robustness.json`` artifact and a
``make selfplay-robustness`` target, both credential-free.

Everything here is pure Python (the aggregation) plus a thin driver that calls
``tabular_selfplay_train``; the OpenSpiel dependency lives entirely inside that
call, so the aggregation is unit-testable on any install.
"""

from __future__ import annotations

import dataclasses
import statistics
from dataclasses import dataclass, field

from ..config import RLConfig

# Collapsed Phase-2 RLVR policy's exploitability (docs/phase2-findings.md). The
# defensible self-play claim is that the time-average lands *below* this.
RLVR_REFERENCE = 1.75


@dataclass
class SeedResult:
    """One self-play run's before/after exploitability at a fixed training seed."""

    seed: int
    before_mixed: float
    after_mixed: float
    before_greedy: float
    after_greedy: float

    @property
    def mixed_drop(self) -> float:
        """Reduction in mixed exploitability (positive = improved)."""
        return self.before_mixed - self.after_mixed


def _stats(values: list[float]) -> dict[str, float]:
    """Mean/std/min/max for a non-empty list (std is 0.0 for a single sample)."""
    return {
        "mean": statistics.fmean(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


@dataclass
class RobustnessReport:
    """Aggregate of a seed sweep over the tabular self-play loop."""

    seeds: list[SeedResult] = field(default_factory=list)
    rlvr_reference: float = RLVR_REFERENCE

    def summary(self) -> dict:
        """Aggregate statistics over the swept seeds.

        Returns a JSON-serialisable dict: per-quantity mean/std/min/max plus
        counts of how many seeds' time-average policy (a) improved on its own
        uniform starting point and (b) landed below the collapsed RLVR
        reference. Empty sweeps yield ``n_seeds == 0`` and no stats blocks.
        """
        n = len(self.seeds)
        out: dict = {"n_seeds": n, "rlvr_reference": self.rlvr_reference}
        if n == 0:
            return out
        after = [s.after_mixed for s in self.seeds]
        before = [s.before_mixed for s in self.seeds]
        out["before_mixed"] = _stats(before)
        out["after_mixed"] = _stats(after)
        out["mixed_drop"] = _stats([s.mixed_drop for s in self.seeds])
        out["n_beat_uniform"] = sum(1 for s in self.seeds if s.after_mixed < s.before_mixed)
        out["n_below_rlvr"] = sum(1 for s in self.seeds if s.after_mixed < self.rlvr_reference)
        out["frac_beat_uniform"] = out["n_beat_uniform"] / n
        out["frac_below_rlvr"] = out["n_below_rlvr"] / n
        return out

    def to_dict(self) -> dict:
        """Full serialisable payload: per-seed rows + the aggregate summary."""
        return {
            "seeds": [dataclasses.asdict(s) for s in self.seeds],
            "summary": self.summary(),
        }


def run_seed_sweep(
    config: RLConfig,
    all_spots,
    eval_spots,
    seeds: list[int],
    logger=None,
) -> RobustnessReport:
    """Run ``tabular_selfplay_train`` once per seed and collect the results.

    Only ``config.seed`` varies across runs (policy initialisation, rollout RNG,
    and the average-policy sampler seed all derive from it); the spots, the split
    and every hyperparameter are held fixed, so the spread reflects training
    stochasticity alone. ``logger``, if given, is called with a small dict after
    each seed for progress reporting.
    """
    # Deferred: pulls in the OpenSpiel-backed evaluator/stepper. Keeping it local
    # means importing this module never requires ``pyspiel``.
    from .tabular import tabular_selfplay_train

    report = RobustnessReport()
    for seed in seeds:
        cfg = dataclasses.replace(config, seed=seed)
        result = tabular_selfplay_train(cfg, all_spots, eval_spots)
        row = SeedResult(
            seed=seed,
            before_mixed=result.before.mixed_exploitability,
            after_mixed=result.after.mixed_exploitability,
            before_greedy=result.before.exploitability,
            after_greedy=result.after.exploitability,
        )
        report.seeds.append(row)
        if logger:
            logger({
                "seed": seed,
                "before_mixed": row.before_mixed,
                "after_mixed": row.after_mixed,
                "mixed_drop": row.mixed_drop,
            })
    return report
