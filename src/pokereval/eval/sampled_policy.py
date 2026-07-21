"""Bridge any ``SamplingClient`` to an attributable info-state policy.

Leak attribution (``eval/leak_attribution.py``) and the exploitability solver both
operate on a policy expressed as ``info_key -> {action_id: prob}``. Until now that
shape was only ever produced by *solver-derived* policies (the collapsed argmax,
the sharpened mix, Nash itself). But the interesting policies in this repo are the
ones a *sampler* produces — the frontier-model leaderboard entries and, above all,
the Phase-3 **self-play average policy**. This module is the missing bridge: it
turns any sampler into the same ``info_key -> {action_id: prob}`` table, so every
policy-space tool (leak attribution, mixed exploitability, strategy distance) can
be pointed at a learned policy with no special-casing.

Two inverse helpers:

- ``sampled_policy`` — estimate a policy's per-node action distribution by sampling
  the sampler at each decision node (reusing the Phase-2 evaluator's
  ``mixed_distribution`` so the estimate is defined exactly as everywhere else),
  then normalise counts to probabilities.
- ``policy_to_sampler`` — the inverse: materialise a ``DistByKey`` policy as a
  prompt-keyed ``FrozenDistSampler``, so a solver policy can be *evaluated through
  the sampler path* (and so the round-trip is testable).

Both are pure plumbing over existing, validated components; the solver is never
consulted here.
"""
from __future__ import annotations

from ..interface.types import GameVariant
from ..interface.prompts import render_state

Dist = dict[int, float]
DistByKey = dict[str, Dist]


def sampled_policy(
    variant: str | GameVariant,
    spots,
    sampler,
    samples: int = 64,
    temperature: float = 1.0,
) -> DistByKey:
    """Estimate ``info_key -> {os_action_id: prob}`` for ``sampler`` over ``spots``.

    Draws ``samples`` completions per decision node (via the Phase-2 evaluator's
    ``mixed_distribution``, so parse failures are dropped exactly as they are in
    exploitability evaluation) and normalises the per-node counts to a
    probability distribution. Nodes for which the sampler produced no parseable
    action are omitted.

    ``temperature <= 0`` with ``samples=1`` yields the greedy (argmax) policy as a
    per-node point mass — the deterministic setting used to round-trip a solver
    policy through the sampler path.
    """
    var = GameVariant(variant) if not isinstance(variant, GameVariant) else variant
    # Deferred import: mixed_distribution pulls in the solver-adjacent evaluator.
    from ..rl.evaluate import mixed_distribution

    counts = mixed_distribution(var, spots, sampler, samples, temperature)
    out: DistByKey = {}
    for key, row in counts.items():
        total = sum(row.values())
        if total > 0:
            out[key] = {int(a): n / total for a, n in row.items()}
    return out


def policy_to_sampler(spots, policy: DistByKey, seed: int = 0):
    """Materialise a ``DistByKey`` policy as a prompt-keyed ``FrozenDistSampler``.

    Inverse of ``sampled_policy``: uses each spot's ``os_legal`` map (action value
    → OpenSpiel id) to translate the policy's integer action ids back into the
    action-value strings the sampler protocol emits, keyed by the rendered prompt.
    A node absent from ``policy`` is left out, so the sampler falls back to uniform
    over its legal actions there (``FrozenDistSampler``'s documented default).

    Enables evaluating any solver policy *through* the sampler interface — and
    makes ``sampled_policy(policy_to_sampler(p)) == p`` a checkable identity for
    point-mass policies.
    """
    # Deferred: FrozenDistSampler lives in the self-play package.
    from ..rl.selfplay.tabular import FrozenDistSampler

    dist: dict[str, dict[str, float]] = {}
    for spot in spots:
        key = spot.state.info_state_key
        if key is None:
            continue
        row = policy.get(key)
        if not row:
            continue
        os_legal = spot.state.meta.get("os_legal", {})  # value -> os id
        id_to_value = {int(v): k for k, v in os_legal.items()}
        prompt = render_state(spot.state)
        translated = {
            id_to_value[int(a)]: float(p)
            for a, p in row.items()
            if int(a) in id_to_value
        }
        if translated:
            dist[prompt] = translated
    return FrozenDistSampler(dist, seed=seed)
