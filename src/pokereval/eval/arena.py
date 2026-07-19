"""Head-to-head arena — the *average-case* companion to exploitability.

Exploitability (the repo's headline metric) is a **worst-case** number: it is the
chips/hand a *tailored best-responder* — a counter-strategy built specifically to
punish your policy — extracts from you. That is the right robustness lens, and it
is exactly why the Phase-2 "collapsed" policy looks so bad: pinning every decision
to one action makes it trivial to exploit *if the opponent targets you*.

But it invites an obvious objection: *does the collapsed policy actually lose money
in practice?* Against a fixed, non-adversarial opponent it might do fine — even
win. This module answers that directly by playing real hands: given two policies it
runs a duplicate (seat-swapped) match and reports mean **chips/hand** for player A,
with a standard error. A ``round_robin`` scores the same credential-free policy
panel ``metric_divergence`` uses (Nash mix, the collapsed Nash-argmax, uniform,
anti-Nash), producing an antisymmetric payoff matrix and a ranking.

The punchline the two lenses tell together:

- **Nash never loses the (seat-averaged) match in expectation.** In a symmetric
  zero-sum game a minimax strategy guarantees expected value ≥ the game value (0)
  against *any* opponent — and it is the only 0-exploitability policy in the panel.
- **The collapsed policy can be a net winner head-to-head** against the weak
  members of the panel, *yet* it is the most exploitable. Average-case winnings and
  worst-case exploitability disagree — a policy can beat the opponents it happens to
  face while remaining catastrophically exploitable by one that targets it. That gap
  is the whole reason PokerEval reports exploitability rather than head-to-head
  win-rate.

Variance reduction: each deal is played twice with the seats swapped and A's two
returns averaged (**duplicate poker** — the pairing used by the Annual Computer
Poker Competition; see Burch et al., *AIVAT: A New Variance Reduction Technique for
Agent Evaluation in Imperfect Information Games*, AAAI 2018). The same cards fall
in both orientations, so the dominant card-luck variance cancels and far fewer
hands are needed to separate two policies.

The policy classes below are pure Python (no OpenSpiel) and operate in
OpenSpiel-action-id space keyed by info-state string, so they are unit-testable on
any install. Only ``play_match`` / ``round_robin`` — which step real hands — need
``pyspiel``, imported lazily.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from pydantic import BaseModel

from ..interface.types import GameVariant

# A Nash table as returned by ``nash_probs_by_key``: info_key -> {str(action_id): prob}.
NashByKey = dict[str, dict[str, float]]


# --- policies (pure; os-action-id space, keyed by info_key) -------------------

@dataclass
class UniformPolicy:
    """Uniform random over the legal actions at each node — the naive baseline."""

    name: str = "uniform"

    def act(self, info_key: str, legal_ids: list[int], rng: random.Random) -> int:
        return rng.choice(legal_ids)


@dataclass
class NashPolicy:
    """Sample the CFR Nash mixed strategy, restricted to the node's legal actions.

    Falls back to uniform at any node the solver did not label (should not happen
    for the full Kuhn/Leduc tree, but keeps the policy total)."""

    nash_by_key: NashByKey
    name: str = "nash"

    def _weights(self, info_key: str, legal_ids: list[int]) -> list[float]:
        dist = self.nash_by_key.get(info_key, {})
        return [max(0.0, float(dist.get(str(a), 0.0))) for a in legal_ids]

    def act(self, info_key: str, legal_ids: list[int], rng: random.Random) -> int:
        weights = self._weights(info_key, legal_ids)
        total = sum(weights)
        if total <= 0.0:
            return rng.choice(legal_ids)
        return rng.choices(legal_ids, weights=weights, k=1)[0]


@dataclass
class GreedyNashPolicy(NashPolicy):
    """The Phase-2 **collapsed** policy: always the Nash-*modal* action.

    Argmax over the node's Nash distribution among its legal actions — identical to
    the ``nash_greedy`` / collapsed policy in ``metric_divergence`` and
    ``leak_attribution`` (each node's legal set *is* its action set, so restricting
    to legal ids does not change the argmax). Ties and unlabeled nodes break toward
    the first legal action for determinism."""

    name: str = "nash_greedy"

    def act(self, info_key: str, legal_ids: list[int], rng: random.Random) -> int:
        weights = self._weights(info_key, legal_ids)
        best = max(range(len(legal_ids)), key=lambda i: weights[i])
        return legal_ids[best]


@dataclass
class AntiNashPolicy(NashPolicy):
    """Always the *least* likely Nash action — a deliberately weak reference."""

    name: str = "anti_nash"

    def act(self, info_key: str, legal_ids: list[int], rng: random.Random) -> int:
        weights = self._weights(info_key, legal_ids)
        worst = min(range(len(legal_ids)), key=lambda i: weights[i])
        return legal_ids[worst]


# --- match engine (OpenSpiel) -------------------------------------------------

@dataclass
class MatchResult:
    """Duplicate-match outcome from player A's perspective (zero-sum: B = −A)."""

    name_a: str
    name_b: str
    mean: float       # mean chips/hand for A, seat-averaged over the swap
    stderr: float     # standard error of that mean across paired deals
    n: int            # number of seat-swapped paired deals

    @property
    def ci95(self) -> float:
        """Half-width of the ~95% confidence interval (1.96·stderr)."""
        return 1.96 * self.stderr

    @property
    def significant(self) -> bool:
        """Whether A's edge is distinguishable from a tie at ~95% confidence."""
        return abs(self.mean) > self.ci95


def _play_one(game, deal, seat_of_a: int, policy_a, policy_b, rng: random.Random) -> float:
    """Play ``deal`` once with A seated at ``seat_of_a``; return A's chips."""
    from ..rl.selfplay.game import play_from_deal

    seat_map = {seat_of_a: policy_a, 1 - seat_of_a: policy_b}

    def choose(os_state) -> int:
        player = os_state.current_player()
        info_key = os_state.information_state_string(player)
        legal_ids = list(os_state.legal_actions())
        return seat_map[player].act(info_key, legal_ids, rng)

    terminal = play_from_deal(game, deal, choose)
    return float(terminal.returns()[seat_of_a])


def play_match(
    game,
    policy_a,
    policy_b,
    n_deals: int,
    rng: random.Random,
    seat_swap: bool = True,
) -> MatchResult:
    """Play ``n_deals`` duplicate hands between two policies; score for A.

    With ``seat_swap`` (the default) each dealt board is played twice — A on seat 0
    then A on seat 1 — and A's two returns averaged into one paired sample, so the
    deal's card luck cancels. Without it, each deal is a single sample with A on
    seat 0 (higher variance; kept for tests and ablations)."""
    from ..rl.selfplay.game import sample_deal

    samples: list[float] = []
    for _ in range(n_deals):
        deal = sample_deal(game, rng)
        a0 = _play_one(game, deal, 0, policy_a, policy_b, rng)
        if seat_swap:
            a1 = _play_one(game, deal, 1, policy_a, policy_b, rng)
            samples.append(0.5 * (a0 + a1))
        else:
            samples.append(a0)

    n = len(samples)
    mean = sum(samples) / n if n else 0.0
    if n > 1:
        var = sum((s - mean) ** 2 for s in samples) / (n - 1)
        stderr = math.sqrt(var / n)
    else:
        stderr = 0.0
    return MatchResult(policy_a.name, policy_b.name, mean, stderr, n)


# --- round-robin panel --------------------------------------------------------

class RoundRobinRow(BaseModel):
    """One policy's tournament summary: mean chips/hand across all opponents."""

    name: str
    mean_vs_field: float          # mean chips/hand averaged over opponents faced
    exploitability: float         # worst-case: chips/hand a best-responder extracts


class RoundRobinResult(BaseModel):
    variant: str
    names: list[str]
    # matrix[i][j] = mean chips/hand for policy i vs policy j (0 on the diagonal);
    # antisymmetric because the game is zero-sum and seats are swapped.
    matrix: list[list[float]]
    stderr: list[list[float]]
    ranking: list[RoundRobinRow]  # sorted best mean_vs_field first


def build_panel(nash_by_key: NashByKey) -> list:
    """The credential-free policy panel, mirroring ``metric_divergence``."""
    return [
        NashPolicy(nash_by_key, name="nash"),
        GreedyNashPolicy(nash_by_key, name="nash_greedy"),
        UniformPolicy(name="uniform"),
        AntiNashPolicy(nash_by_key, name="anti_nash"),
    ]


def round_robin(
    variant: str | GameVariant,
    iterations: int = 2000,
    n_deals: int = 4000,
    seed: int = 0,
) -> RoundRobinResult:
    """Play every policy pair head-to-head and rank them by mean chips/hand.

    Credential-free: the panel is derived entirely from the CFR Nash solution; no
    model is queried. Each unordered pair is played once (the matrix is filled
    antisymmetrically, since a seat-swapped zero-sum match gives B exactly −A), so
    cost is ``C(k,2)`` matches. Exploitability of each policy is reported alongside,
    so the average-case ranking and the worst-case metric sit side by side.
    """
    from ..solver.nash import (
        nash_probs_by_key,
        exploitability_of_choices,
        exploitability_of_distribution,
    )
    from ..engine.kuhn_leduc import load_game

    var = GameVariant(variant) if not isinstance(variant, GameVariant) else variant
    nash_by_key = nash_probs_by_key(var, iterations)
    game = load_game(var)
    policies = build_panel(nash_by_key)
    k = len(policies)

    matrix = [[0.0] * k for _ in range(k)]
    stderr = [[0.0] * k for _ in range(k)]
    # One RNG per match, seeded from the pair, so results are order-independent
    # and reproducible regardless of how many pairs precede this one.
    for i in range(k):
        for j in range(i + 1, k):
            rng = random.Random(f"{seed}-{i}-{j}")
            res = play_match(game, policies[i], policies[j], n_deals, rng)
            matrix[i][j] = res.mean
            matrix[j][i] = -res.mean
            stderr[i][j] = stderr[j][i] = res.stderr

    # Exploitability per policy: greedy policies via choices, mixed via distribution.
    expl: dict[str, float] = {}
    for pol in policies:
        if isinstance(pol, UniformPolicy):
            dist = _uniform_distribution(nash_by_key)
            expl[pol.name] = float(exploitability_of_distribution(var, dist))
        elif isinstance(pol, GreedyNashPolicy):
            expl[pol.name] = float(exploitability_of_choices(var, _argmax_choices(nash_by_key)))
        elif isinstance(pol, AntiNashPolicy):
            expl[pol.name] = float(exploitability_of_choices(var, _argmin_choices(nash_by_key)))
        else:  # NashPolicy
            expl[pol.name] = float(exploitability_of_distribution(var, _int_dist(nash_by_key)))

    names = [p.name for p in policies]
    rows = [
        RoundRobinRow(
            name=names[i],
            mean_vs_field=sum(matrix[i][j] for j in range(k) if j != i) / (k - 1),
            exploitability=expl[names[i]],
        )
        for i in range(k)
    ]
    rows.sort(key=lambda r: r.mean_vs_field, reverse=True)
    return RoundRobinResult(
        variant=var.value, names=names, matrix=matrix, stderr=stderr, ranking=rows,
    )


# --- exploitability helpers (reuse the panel's own policy definitions) --------

def _int_dist(nash_by_key: NashByKey) -> dict[str, dict[int, float]]:
    return {k: {int(a): float(p) for a, p in d.items()} for k, d in nash_by_key.items()}


def _uniform_distribution(nash_by_key: NashByKey) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    for k, d in nash_by_key.items():
        legal = [int(a) for a in d]
        if legal:
            out[k] = {a: 1.0 / len(legal) for a in legal}
    return out


def _argmax_choices(nash_by_key: NashByKey) -> dict[str, int]:
    return {k: int(max(d, key=d.get)) for k, d in nash_by_key.items() if d}


def _argmin_choices(nash_by_key: NashByKey) -> dict[str, int]:
    return {k: int(min(d, key=d.get)) for k, d in nash_by_key.items() if d}


# --- rendering ----------------------------------------------------------------

def render_markdown(result: RoundRobinResult) -> str:
    names = result.names
    lines: list[str] = []
    lines.append(f"### Head-to-head arena — {result.variant} (chips/hand, row vs column)")
    lines.append("")
    lines.append("| vs → | " + " | ".join(names) + " |")
    lines.append("|---" * (len(names) + 1) + "|")
    for i, row_name in enumerate(names):
        cells = []
        for j in range(len(names)):
            cells.append("—" if i == j else f"{result.matrix[i][j]:+.3f}")
        lines.append(f"| **{row_name}** | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("| Rank | Policy | Mean chips/hand vs field ↑ | Exploitability (worst-case) ↓ |")
    lines.append("|---|---|---|---|")
    for rank, r in enumerate(result.ranking, start=1):
        lines.append(
            f"| {rank} | {r.name} | {r.mean_vs_field:+.3f} | {r.exploitability:.4f} |"
        )
    return "\n".join(lines)


def verdict(result: RoundRobinResult) -> str:
    by = {r.name: r for r in result.ranking}
    parts: list[str] = []
    nash = by.get("nash")
    if nash is not None:
        parts.append(
            f"`nash` is the least-exploitable policy in the panel "
            f"({nash.exploitability:.3f}; → 0 as CFR converges) and never loses the "
            f"seat-averaged match in expectation ({nash.mean_vs_field:+.3f} chips/hand "
            f"vs the field) — a minimax strategy guarantees ≥ the game value against "
            f"any opponent."
        )
    greedy = by.get("nash_greedy")
    if greedy is not None and nash is not None:
        rank = next(i for i, r in enumerate(result.ranking, 1) if r.name == "nash_greedy")
        sign = "a net winner" if greedy.mean_vs_field > 0 else "not a net winner"
        top = " — it even tops the average-case ranking" if rank == 1 else ""
        factor = greedy.exploitability / nash.exploitability if nash.exploitability > 0 else float("inf")
        factor_str = f"{factor:.0f}× worse" if math.isfinite(factor) else "vastly worse"
        parts.append(
            f"The collapsed `nash_greedy` policy is {sign} head-to-head "
            f"({greedy.mean_vs_field:+.3f} chips/hand vs the field, rank {rank}){top}, "
            f"yet collapsing the Nash mix onto its argmax multiplies exploitability "
            f"({greedy.exploitability:.3f} vs the mix's {nash.exploitability:.3f} — "
            f"{factor_str}): average-case winnings and worst-case exploitability disagree."
        )
    parts.append(
        "A policy can beat the opponents it happens to face while staying "
        "catastrophically exploitable by one that targets it — which is why "
        "PokerEval reports exploitability, not head-to-head win-rate."
    )
    return " ".join(parts)
