"""Exact-distribution sampler: a policy whose action probabilities are known.

Some policies do not need to be *estimated* — their action distribution is known
in closed form. A CFR/Nash policy, a collapsed argmax policy, or any fixed mixed
strategy is fully specified by ``{prompt: {action_value: probability}}``.

``ExactDistSampler`` wraps such a table and implements *both* the sampling
``SamplingClient`` interface (so it is a drop-in policy for rollouts, the
leaderboard, and Monte-Carlo eval) *and* the ``AnalyticSampler`` interface
(``action_dist``), so the evaluator can read its exact distribution and skip
Monte-Carlo estimation entirely. That removes the upward-biased ``O(1/samples)``
sampling error from the mixed-exploitability metric (see
``docs/exact-exploitability.md``).

The two interfaces are kept consistent at every temperature — ``sample`` draws
from exactly the distribution ``action_dist`` reports — so exact and sampled
evaluation of the *same* ``ExactDistSampler`` agree in expectation and differ
only by the sampling noise the exact path eliminates.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from .sampler import Completion


def _temper(dist: dict[str, float], temperature: float) -> dict[str, float]:
    """Temperature-scale a categorical distribution.

    ``temperature == 1`` returns the distribution unchanged (renormalized);
    ``temperature <= 0`` collapses to a one-hot argmax (greedy; ties → first
    max); larger temperatures flatten toward uniform via ``p_i ** (1/T)``. This
    is the categorical analogue of softmax temperature and is applied identically
    by ``sample`` and ``action_dist`` so the two stay consistent.
    """
    items = [(a, p) for a, p in dist.items() if p > 0.0]
    if not items:
        # No positive mass recorded: fall back to uniform over the given actions.
        keys = list(dist.keys())
        if not keys:
            return {}
        return {a: 1.0 / len(keys) for a in keys}
    if temperature <= 0.0:
        best = max(items, key=lambda kv: kv[1])[0]
        return {a: (1.0 if a == best else 0.0) for a, _ in items}
    powered = [(a, p ** (1.0 / temperature)) for a, p in items]
    total = sum(p for _, p in powered)
    return {a: p / total for a, p in powered}


@dataclass
class ExactDistSampler:
    """A ``SamplingClient`` + ``AnalyticSampler`` over a fixed action table.

    ``dist_by_prompt`` maps a rendered prompt to ``{action_value: probability}``.
    Prompts absent from the table sample/report a parseable ``fold`` no-op (they
    contribute nothing to exploitability, mirroring ``mixed_distribution`` which
    simply omits unseen keys).
    """

    dist_by_prompt: dict[str, dict[str, float]]
    seed: int = 0
    _rng: random.Random = field(default_factory=random.Random, repr=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # --- AnalyticSampler ----------------------------------------------------
    def action_dist(self, prompt: str, temperature: float = 1.0) -> dict[str, float]:
        row = self.dist_by_prompt.get(prompt)
        if not row:
            return {}
        return _temper(row, temperature)

    # --- SamplingClient -----------------------------------------------------
    def sample(self, prompt: str, n: int, temperature: float) -> list[Completion]:
        probs = self.action_dist(prompt, temperature)
        if not probs:
            return [Completion("ACTION: fold", [0], [0.0]) for _ in range(n)]
        actions = list(probs)
        weights = [probs[a] for a in actions]
        out: list[Completion] = []
        for _ in range(n):
            a = self._rng.choices(actions, weights=weights, k=1)[0]
            out.append(Completion(f"ACTION: {a}", [0], [0.0]))
        return out

    def sample_many(
        self, prompts: list[str], n: int, temperature: float
    ) -> list[list[Completion]]:
        return [self.sample(p, n, temperature) for p in prompts]

    # --- constructors -------------------------------------------------------
    @classmethod
    def from_spots(cls, spots, *, key: str = "nash", seed: int = 0) -> "ExactDistSampler":
        """Build from labeled spots.

        ``key="nash"`` uses each spot's ``nash_action_probs`` (the exact CFR/Nash
        mixed policy — the same distribution ``build_labeled_spots`` attaches), so
        ``ExactDistSampler.from_spots(build_labeled_spots(variant))`` is a
        noise-free stand-in for "the solver playing its own strategy."
        ``key="greedy"`` collapses each spot onto its single highest-probability
        action (the deterministic argmax policy — the shape the Phase-2 RLVR
        collapse produced).
        """
        from ..interface.prompts import render_state

        table: dict[str, dict[str, float]] = {}
        for spot in spots:
            probs = dict(spot.nash_action_probs)
            if not probs:
                continue
            if key == "greedy":
                best = max(probs, key=lambda a: probs[a])
                probs = {best: 1.0}
            elif key != "nash":
                raise ValueError(f"key must be 'nash' or 'greedy', got {key!r}")
            table[render_state(spot.state)] = probs
        return cls(table, seed=seed)
