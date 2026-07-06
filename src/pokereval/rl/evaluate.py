from __future__ import annotations
from dataclasses import dataclass
from pokereval.interface.types import GameVariant
from pokereval.interface.prompts import render_state, parse_decision, ParseError
from pokereval.solver.nash import exploitability_of_choices, exploitability_of_distribution
from pokereval.rl.reward import spot_reward
from pokereval.rl.sampler import SamplingClient, supports_analytic


@dataclass
class EvalReport:
    exploitability: float          # greedy (argmax) deterministic policy
    mixed_exploitability: float    # headline: mixed policy from sampled action freqs
    mean_nash_prob: float
    exact_match: float
    n: int
    # True when ``mixed_exploitability`` was computed from the policy's *exact*
    # action distribution (an ``AnalyticSampler``) rather than estimated from a
    # finite sample batch. The analytic value is deterministic and free of the
    # upward Monte-Carlo bias; see ``analytic_distribution``. Defaults to False
    # so existing (sampled) call sites and payloads are unchanged.
    mixed_exact: bool = False


def greedy_choices(variant: GameVariant, spots, sampler: SamplingClient) -> dict[str, int]:
    prompts = [render_state(s.state) for s in spots]
    batches = sampler.sample_many(prompts, n=1, temperature=0.0)
    choices: dict[str, int] = {}
    for spot, comps in zip(spots, batches):
        if not comps:
            continue
        try:
            dec = parse_decision(comps[0].text, spot.state.legal_actions)
        except ParseError:
            continue
        os_id = spot.state.meta.get("os_legal", {}).get(dec.action.value)
        key = spot.state.info_state_key
        if os_id is not None and key is not None:
            choices[key] = int(os_id)
    return choices


def mixed_distribution(variant: GameVariant, spots, sampler: SamplingClient,
                       samples: int, temperature: float) -> dict[str, dict[int, float]]:
    """Estimate each info state's action distribution from sampled completions."""
    prompts = [render_state(s.state) for s in spots]
    batches = sampler.sample_many(prompts, n=samples, temperature=temperature)
    dist_by_key: dict[str, dict[int, float]] = {}
    for spot, comps in zip(spots, batches):
        os_legal = spot.state.meta.get("os_legal", {})
        counts: dict[int, float] = {}
        for c in comps:
            try:
                dec = parse_decision(c.text, spot.state.legal_actions)
            except ParseError:
                continue
            os_id = os_legal.get(dec.action.value)
            if os_id is not None:
                counts[int(os_id)] = counts.get(int(os_id), 0.0) + 1.0
        key = spot.state.info_state_key
        if counts and key is not None:
            dist_by_key[key] = counts
    return dist_by_key


def analytic_distribution(variant: GameVariant, spots, sampler,
                          temperature: float) -> dict[str, dict[int, float]]:
    """Read each info state's *exact* action distribution from *sampler*.

    The analytic counterpart of ``mixed_distribution``: instead of counting a
    finite batch of sampled completions, it asks the (``AnalyticSampler``)
    policy for its closed-form ``{action_value: prob}`` at each node and maps the
    values onto OpenSpiel action ids via the spot's ``os_legal``. Output shape is
    identical to ``mixed_distribution`` so it drops straight into
    ``exploitability_of_distribution`` — but it carries no sampling noise, so the
    resulting exploitability is deterministic and free of the Monte-Carlo bias
    that inflates mixed-node exploitability (see ``docs/exact-exploitability.md``).
    """
    dist_by_key: dict[str, dict[int, float]] = {}
    for spot in spots:
        prompt = render_state(spot.state)
        os_legal = spot.state.meta.get("os_legal", {})
        key = spot.state.info_state_key
        probs = sampler.action_dist(prompt, temperature)
        row: dict[int, float] = {}
        for value, p in probs.items():
            os_id = os_legal.get(value)
            if os_id is not None:
                row[int(os_id)] = row.get(int(os_id), 0.0) + float(p)
        if row and key is not None:
            dist_by_key[key] = row
    return dist_by_key


def mixed_exploitability(variant: GameVariant, all_spots, sampler: SamplingClient,
                         samples: int, temperature: float,
                         exact: bool | None = None) -> float:
    """Whole-policy mixed exploitability vs CFR.

    ``exact`` selects the estimator: ``True`` reads the policy's closed-form
    action distribution (requires an ``AnalyticSampler``), ``False`` estimates it
    from ``samples`` completions per node, and ``None`` (default) auto-detects —
    using the exact path whenever the sampler exposes ``action_dist``.
    """
    use_exact = supports_analytic(sampler) if exact is None else exact
    if use_exact:
        dist = analytic_distribution(variant, all_spots, sampler, temperature)
    else:
        dist = mixed_distribution(variant, all_spots, sampler, samples, temperature)
    return float(exploitability_of_distribution(variant, dist))


def evaluate_policy(variant: GameVariant, all_spots, eval_spots, sampler: SamplingClient,
                    mixed_samples: int = 16, mixed_temperature: float = 1.0) -> EvalReport:
    choices = greedy_choices(variant, all_spots, sampler)
    expl = exploitability_of_choices(variant, choices)
    use_exact = supports_analytic(sampler)
    mixed_expl = mixed_exploitability(
        variant, all_spots, sampler, mixed_samples, mixed_temperature, exact=use_exact
    )

    prompts = [render_state(s.state) for s in eval_spots]
    batches = sampler.sample_many(prompts, n=1, temperature=0.0)
    nash_sum = 0.0
    exact = 0
    for spot, comps in zip(eval_spots, batches):
        r, _ = spot_reward(spot, comps[0].text) if comps else (0.0, None)
        nash_sum += r
        if spot.nash_action_probs and r == max(spot.nash_action_probs.values()):
            exact += 1
    n = len(eval_spots)
    return EvalReport(
        exploitability=float(expl),
        mixed_exploitability=float(mixed_expl),
        mean_nash_prob=nash_sum / n if n else 0.0,
        exact_match=exact / n if n else 0.0,
        n=n,
        mixed_exact=use_exact,
    )
