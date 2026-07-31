"""How many hands do you need to *trust* a head-to-head poker result?

Exploitability answers "how much can a worst-case opponent win against this
policy." It is a property of one policy, computed exactly from the solver. But
the moment you ask the *empirical* question — does agent A actually beat agent B
across a match — you are back in the land of Monte-Carlo noise, and poker is
notorious for it: per-hand results are dominated by which cards were dealt, so a
naive head-to-head win-rate needs an enormous number of hands before its sign,
let alone its magnitude, is statistically real. This is why superhuman-poker
papers report results with variance-reduction estimators rather than raw
win-rates (Libratus/Pluribus used **AIVAT**; see below).

This module makes that rigor concrete and credential-free. Given two
solver-derived policies (Nash mix, the collapsed argmax policy, uniform random)
it plays a head-to-head match and reports, for A's per-hand chip edge over B:

- the point estimate with a 95% confidence interval and a two-sided p-value,
- the **number of hands required** to call the edge significant at a target
  confidence and power, and
- how much of that sample size the standard **duplicate / mirror** trick saves.

**Duplicate (mirror) scoring.** Each dealt hand is played *twice* from the same
cards with the seats swapped, so A holds both players' cards once and B holds
them once. Summing A's two results cancels the deal's intrinsic card luck — the
single largest source of variance — leaving only decision quality. This is the
duplicate-bridge idea (used in duplicate contract bridge and in the AAAI/IJCAI
Annual Computer Poker Competition) and it is the same variance to which the
Phase-3 self-play harness applies its *deal-conditioned* GRPO baseline: both
cancel card luck by fixing the deal and varying only the play.

**Why not AIVAT here.** AIVAT (Burch, Schmid, Moravčík & Bowling, "AIVAT: A New
Variance Reduction Technique for Agent Evaluation in Imperfect Information
Games," AAAI 2018) layers a control variate — the solver's counterfactual values
at chance and action nodes — on top of duplicate scoring for a further large
variance cut. The Phase-3 design spec lists it as out of scope ("deal-
conditioning already cancels the dominant card-luck variance; add only if
empirical variance is still too high"). This tool *measures* the residual
variance after duplicate scoring, so that YAGNI call can be made from numbers
rather than asserted — the empirical hands-saved factor below is exactly the
budget AIVAT would compete against.

Everything here is offline: pyspiel + the CFR solver, no API keys, no Tinker.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ..interface.types import GameVariant
from ..interface.prompts import render_state
from ..engine.kuhn_leduc import load_game
from ..synth.generator import build_labeled_spots
from ..rl.selfplay.game import sample_deal
from ..rl.selfplay.rollout import play_hand
from ..rl.selfplay.tabular import FrozenDistSampler


# --------------------------------------------------------------------------- #
# Statistics (no scipy — the eval path stays dependency-light).
# --------------------------------------------------------------------------- #
def _norm_cdf(x: float) -> float:
    """Standard-normal CDF via the error function."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard-normal CDF (quantile), Acklam's rational approximation.

    Accurate to ~1e-9 on (0, 1) — far tighter than any Monte-Carlo error here.
    Used to turn a target confidence/power into the z-multipliers of the
    sample-size formula.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"_norm_ppf domain is (0, 1); got {p}")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5]) * q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _sample_var(xs: list[float]) -> float:
    """Unbiased (ddof=1) sample variance."""
    n = len(xs)
    if n < 2:
        return 0.0
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (n - 1)


# --------------------------------------------------------------------------- #
# Solver-derived policies as SamplingClients.
# --------------------------------------------------------------------------- #
def _dist_by_prompt(spots, kind: str) -> dict[str, dict[str, float]]:
    """Map each decision node's rendered prompt to an action distribution.

    ``kind``:
      - ``"nash"``      → the solver's mixed Nash probabilities,
      - ``"collapsed"`` → all mass on the first legal action (the deterministic
        policy Phase-2 RLVR collapsed onto, byte-identical to the mock heuristic),
      - ``"uniform"``   → uniform over legal actions (self-play's starting point).

    Keying by the rendered prompt is what makes the result a drop-in
    ``FrozenDistSampler``: the rollout renders the exact same prompt for the same
    info state, so lookups hit; any unseen prompt falls back to uniform.
    """
    dist: dict[str, dict[str, float]] = {}
    for s in spots:
        prompt = render_state(s.state)
        legal = [a.value for a in s.state.legal_actions]
        if kind == "nash":
            dist[prompt] = dict(s.nash_action_probs)
        elif kind == "collapsed":
            dist[prompt] = {legal[0]: 1.0}
        elif kind == "uniform":
            dist[prompt] = {a: 1.0 / len(legal) for a in legal}
        else:  # pragma: no cover - guarded by CLI choices
            raise ValueError(f"unknown policy kind {kind!r}")
    return dist


POLICIES = ("nash", "collapsed", "uniform")


def build_policy(spots, kind: str, seed: int) -> FrozenDistSampler:
    return FrozenDistSampler(_dist_by_prompt(spots, kind), seed=seed)


# --------------------------------------------------------------------------- #
# Head-to-head match with duplicate (seat-swap) scoring.
# --------------------------------------------------------------------------- #
@dataclass
class MatchSamples:
    """Raw per-hand results of a head-to-head match, from policy A's viewpoint.

    ``single_hands`` are individual hand returns (both seatings, treated as
    independent single-hand observations — the *naive* estimator). ``pair_edges``
    are the per-deal duplicate averages ``(seat0 + seat1) / 2`` — the *duplicate*
    estimator, one observation per mirrored pair (= two hands). Both estimate the
    same per-hand chip edge; they differ only in variance.
    """

    single_hands: list[float]
    pair_edges: list[float]

    @property
    def n_deals(self) -> int:
        return len(self.pair_edges)

    @property
    def n_hands(self) -> int:
        return len(self.single_hands)


def play_match(
    variant: GameVariant,
    policy_a: FrozenDistSampler,
    policy_b: FrozenDistSampler,
    n_deals: int,
    *,
    seed: int = 0,
    temperature: float = 1.0,
) -> MatchSamples:
    """Play ``n_deals`` mirrored deals of A vs B and collect A's chip results.

    Each deal is played twice from identical cards with the seats swapped, so the
    deal's card luck cancels within the pair. Returns both the naive (single-hand)
    and duplicate (paired) observation streams.
    """
    game = load_game(variant)
    rng = random.Random(seed)
    _noop = lambda _text: []  # noqa: E731 - rollout records tokens we don't use
    single: list[float] = []
    pairs: list[float] = []
    for _ in range(n_deals):
        deal = sample_deal(game, rng)
        r0 = play_hand(game, variant, deal, policy_a, policy_b, 0, _noop, temperature).learner_return
        r1 = play_hand(game, variant, deal, policy_a, policy_b, 1, _noop, temperature).learner_return
        single.extend((r0, r1))
        pairs.append((r0 + r1) / 2.0)
    return MatchSamples(single_hands=single, pair_edges=pairs)


# --------------------------------------------------------------------------- #
# Significance + sample-size analysis.
# --------------------------------------------------------------------------- #
@dataclass
class EstimatorReport:
    """Significance of A's per-hand edge under one estimator."""

    name: str                 # "naive" or "duplicate"
    edge_per_hand: float      # mean chip advantage of A over B, per hand
    std_per_hand: float       # per-hand standard deviation (sqrt of per-hand var)
    stderr: float             # standard error of the edge estimate
    ci95: tuple[float, float]
    z: float
    p_value: float            # two-sided
    significant: bool         # p_value < alpha
    hands_for_significance: int  # hands needed to detect this edge at (alpha, power)


@dataclass
class MatchSignificanceReport:
    variant: str
    policy_a: str
    policy_b: str
    n_deals: int
    n_hands: int
    alpha: float
    power: float
    naive: EstimatorReport
    duplicate: EstimatorReport
    variance_reduction: float  # per-observation: var(single) / var(pair) ... (informational)
    hands_saved_factor: float  # naive hands / duplicate hands to reach significance


def _obs_for_significance(edge: float, obs_var: float, alpha: float, power: float) -> int:
    """Observations needed to detect a mean ``edge`` at (alpha, power).

    ``n = ((z_{1-α/2} + z_{power}) · σ / |μ|)²`` where σ = sqrt(``obs_var``), the
    variance of one observation of this estimator. Returns a large sentinel when
    the edge is numerically zero (undetectable at any sample size).
    """
    if edge == 0.0 or obs_var == 0.0:
        return 10 ** 12
    z_alpha = _norm_ppf(1.0 - alpha / 2.0)
    z_power = _norm_ppf(power)
    n = ((z_alpha + z_power) ** 2) * obs_var / (edge ** 2)
    return int(math.ceil(n))


def _estimator_report(
    name: str, obs: list[float], hands_per_obs: int, alpha: float, power: float,
) -> EstimatorReport:
    """Build a significance report from a stream of observations.

    ``obs`` are per-hand-scaled observations that both estimate the same per-hand
    edge: single-hand returns (``hands_per_obs=1``) for the naive estimator, or
    per-pair averages ``(seat0+seat1)/2`` (``hands_per_obs=2``) for duplicate. The
    hands needed to reach significance is ``obs_needed · hands_per_obs``, which
    charges duplicate for the two hands each mirrored pair costs — so the two
    estimators are compared on a common *per-hand* budget.
    """
    n = len(obs)
    edge = _mean(obs)
    obs_var = _sample_var(obs)
    stderr = math.sqrt(obs_var / n) if n else float("inf")
    z_alpha = _norm_ppf(1.0 - alpha / 2.0)
    half = z_alpha * stderr
    z = edge / stderr if stderr > 0 else 0.0
    p = 2.0 * (1.0 - _norm_cdf(abs(z)))
    n_hands = _obs_for_significance(edge, obs_var, alpha, power) * hands_per_obs
    # Per-hand-equivalent variance: one observation averages ``hands_per_obs``
    # hands, so a single hand's variance under this estimator is obs_var · that.
    return EstimatorReport(
        name=name,
        edge_per_hand=edge,
        std_per_hand=math.sqrt(obs_var * hands_per_obs),
        stderr=stderr,
        ci95=(edge - half, edge + half),
        z=z,
        p_value=p,
        significant=p < alpha,
        hands_for_significance=n_hands,
    )


def analyze_match(
    samples: MatchSamples,
    *,
    variant: str,
    policy_a: str,
    policy_b: str,
    alpha: float = 0.05,
    power: float = 0.80,
) -> MatchSignificanceReport:
    """Turn raw match samples into naive-vs-duplicate significance reports."""
    var_single = _sample_var(samples.single_hands)   # per-hand variance, no cancellation
    var_pair = _sample_var(samples.pair_edges)        # per-pair-average variance
    # Sample-size to significance: naive spends 1 hand/obs at variance var_single;
    # duplicate spends 2 hands/obs at variance var_pair. Their hand budgets are
    #   naive:     K · var_single / μ²
    #   duplicate: 2 · K · var_pair / μ²
    # so the hands-saved factor is var_single / (2 · var_pair).
    naive = _estimator_report("naive", samples.single_hands, 1, alpha, power)
    duplicate = _estimator_report("duplicate", samples.pair_edges, 2, alpha, power)
    variance_reduction = var_single / var_pair if var_pair > 0 else float("inf")
    hands_saved = var_single / (2.0 * var_pair) if var_pair > 0 else float("inf")
    return MatchSignificanceReport(
        variant=variant,
        policy_a=policy_a,
        policy_b=policy_b,
        n_deals=samples.n_deals,
        n_hands=samples.n_hands,
        alpha=alpha,
        power=power,
        naive=naive,
        duplicate=duplicate,
        variance_reduction=variance_reduction,
        hands_saved_factor=hands_saved,
    )


def run_match_significance(
    variant: GameVariant,
    policy_a: str = "nash",
    policy_b: str = "collapsed",
    *,
    n_deals: int = 4000,
    iterations: int = 2000,
    alpha: float = 0.05,
    power: float = 0.80,
    seed: int = 0,
    temperature: float = 1.0,
) -> MatchSignificanceReport:
    """End-to-end: solve, build both policies, play the match, analyze.

    Default matchup is the Nash mix vs the collapsed (argmax) policy — the same
    two policies the metric-divergence and leak-attribution tools contrast — so
    the result reads as "the solver's edge over the Phase-2 collapse is worth X
    chips/hand, and here is how many hands it takes to prove it."
    """
    spots = build_labeled_spots(variant, iterations)
    a = build_policy(spots, policy_a, seed=seed)
    b = build_policy(spots, policy_b, seed=seed + 1)
    samples = play_match(variant, a, b, n_deals, seed=seed, temperature=temperature)
    return analyze_match(
        samples, variant=variant.value, policy_a=policy_a, policy_b=policy_b,
        alpha=alpha, power=power,
    )


# --------------------------------------------------------------------------- #
# Rendering.
# --------------------------------------------------------------------------- #
def _fmt_hands(n: int) -> str:
    return "> 1e9" if n >= 10 ** 9 else f"{n:,}"


def render_markdown(r: MatchSignificanceReport) -> str:
    conf = int(round((1.0 - r.alpha) * 100))
    pw = int(round(r.power * 100))
    lines = [
        f"# Head-to-head significance — {r.policy_a} vs {r.policy_b} ({r.variant})",
        "",
        f"Match: **{r.n_deals:,} deals** played twice each (seats swapped) = "
        f"**{r.n_hands:,} hands**. Edge is policy-A chips/hand over policy B "
        f"(positive ⇒ **{r.policy_a}** wins).",
        "",
        f"| Estimator | Edge (chips/hand) | 95% CI | p (two-sided) | Hands to detect @ {conf}%/{pw}% power |",
        "|---|---|---|---|---|",
    ]
    for e in (r.naive, r.duplicate):
        ci = f"[{e.ci95[0]:+.3f}, {e.ci95[1]:+.3f}]"
        sig = "✅" if e.significant else "—"
        lines.append(
            f"| {e.name} | {e.edge_per_hand:+.3f} | {ci} | {e.p_value:.2e} {sig} "
            f"| {_fmt_hands(e.hands_for_significance)} |"
        )
    lines += [
        "",
        f"- **Per-hand variance** (naive): {r.naive.std_per_hand ** 2:.3f} — "
        f"raw single-hand results are dominated by which cards fell.",
        f"- **Duplicate (seat-swap) scoring** cancels that card luck: it reaches the "
        f"same {conf}% significance in **{r.hands_saved_factor:.2f}× fewer hands** "
        f"than the naive win-rate.",
        "",
        "The edge itself is a property of the two policies; the *number of hands to "
        "prove it* is a property of the evaluation method. Duplicate scoring is the "
        "cheap first lever (AIVAT is the next one — see the module docstring).",
    ]
    return "\n".join(lines)
