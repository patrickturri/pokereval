"""Matrix-game self-play — a ground-truth testbed for the learning core.

The Leduc self-play loop (``game``/``rollout``/``train``, and its credential-free
``tabular`` variant) is validated *offline against the CFR solver*, but Leduc has
no closed-form Nash to check the **learning dynamics** against directly, and the
gated LLM substrate never actually learns offline. This module isolates the piece
that *does* the learning — the credit-assignment + policy-update core — and drives
it on tiny **symmetric zero-sum matrix games with a closed-form Nash and a
closed-form exploitability**, so the loop's behaviour can be checked against ground
truth in milliseconds, with no OpenSpiel and no account.

It reuses the harness's learning core unchanged:

- ``advantage.group_advantages`` — the deal-conditioned GRPO baseline (here the
  "deal" is the fixed matrix game, so the group baseline cancels the opponent's
  sampling variance and the advantage isolates action quality),
- ``tabular.TabularPolicy`` — the same softmax table + REINFORCE logit update
  (``∇ log π(a) = e_a − π``), keyed off a rendered ``Legal actions:`` line,
- ``tabular._AverageTracker`` — the NFSP-style time-average the poker harness
  reports on.

Only the *game* differs: a one-shot simultaneous move instead of a sequential
Leduc hand, so this file writes its own two-line rollout rather than reusing the
poker-specific ``rollout.play_group``.

What it establishes:

- **Convergence where theory says it must (dominance).** On a dominance-solvable
  game the core drives the policy to the pure Nash action and exploitability to ≈0,
  robustly across seeds — a tuning-insensitive check that the advantage and the
  REINFORCE update are wired correctly.
- **The cyclic-game stall, characterized.** On Rock–Paper–Scissors (mixed Nash,
  a cyclic best-response structure) frozen-snapshot self-play need *not* converge:
  a saturated policy that mirrors its own snapshot opponent **ties every round**,
  so every group return is equal, ``group_advantages`` returns all zeros, and the
  REINFORCE gradient vanishes — a pure-strategy fixed point. This is exactly the
  instability fictitious play's *averaging* is meant to tame (Robinson, 1951;
  Heinrich, Lanctot & Silver, 2015; Heinrich & Silver, 2016, "NFSP"), and it is
  why the harness reports the **time-average** policy rather than the last iterate.
  It is also an honest statement of the offline substrate's limits: the clean
  exploitability *reduction* claim on poker lives in the (gated) live run, not here.

Run ``python -m pokereval.rl.selfplay.matrix`` (or ``make selfplay-matrix``) for a
before/after table over both games.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..advantage import group_advantages
from .tabular import TabularPolicy, _AverageTracker, _action_from_text


@dataclass(frozen=True)
class SymmetricGame:
    """A two-player symmetric zero-sum matrix game.

    ``payoff[(a, b)]`` is the row player's payoff when it plays ``a`` and the
    column player plays ``b``. Symmetric zero-sum means ``payoff[(a, b)] ==
    -payoff[(b, a)]`` (in particular the diagonal is 0), so a single payoff table
    describes both seats and the game's value is 0.
    """

    name: str
    actions: tuple[str, ...]
    payoff: dict[tuple[str, str], float]

    @property
    def prompt(self) -> str:
        """A rendered observation carrying the ``Legal actions:`` line the tabular
        policy keys off — the single bridge from state to action set, identical in
        shape to ``interface.prompts.render_state``'s legal-actions line."""
        return (
            f"State: {self.name}\n"
            f"Legal actions: {', '.join(self.actions)}\n"
            "ACTION: <action>"
        )

    def best_response_value(self, dist: dict[str, float]) -> float:
        """Value of a pure best response to a strategy ``dist`` (missing actions
        treated as probability 0). For a symmetric zero-sum game the Nash value is
        0, so this is non-negative and equals the game's *exploitability*."""
        return max(
            sum(dist.get(o, 0.0) * self.payoff[(a, o)] for o in self.actions)
            for a in self.actions
        )

    def exploitability(self, dist: dict[str, float]) -> float:
        """Chips a best-responder extracts per round from ``dist`` — 0 iff ``dist``
        is a Nash equilibrium. The closed-form ground truth these games exist to
        check the learned policy against."""
        return self.best_response_value(dist)


def rock_paper_scissors() -> SymmetricGame:
    """The canonical cyclic game: unique Nash is the uniform mix (exploitability 0),
    and the best-response structure is a 3-cycle (rock←paper←scissors←rock)."""
    beats = {"rock": "scissors", "paper": "rock", "scissors": "paper"}
    actions = ("rock", "paper", "scissors")
    payoff: dict[tuple[str, str], float] = {}
    for a in actions:
        for b in actions:
            payoff[(a, b)] = 0.0 if a == b else (1.0 if beats[a] == b else -1.0)
    return SymmetricGame("rock-paper-scissors", actions, payoff)


def dominance_game() -> SymmetricGame:
    """A dominance-solvable game: ``high`` weakly dominates ``low`` (strictly when
    the opponent plays ``low``), so the unique Nash is the pure strategy ``high``
    with exploitability 0. REINFORCE handles this without cycling."""
    actions = ("low", "high")
    payoff = {
        ("high", "high"): 0.0,
        ("high", "low"): 1.0,
        ("low", "high"): -1.0,
        ("low", "low"): 0.0,
    }
    return SymmetricGame("dominance", actions, payoff)


@dataclass
class MatrixSelfPlayResult:
    """Outcome of a matrix-game self-play run.

    ``average`` is the NFSP time-average strategy (what the harness reports on);
    ``last_iterate`` is the final policy (high-variance, need not be near Nash).
    Exploitabilities are the closed-form best-response values against each.
    """

    game: str
    average: dict[str, float]
    last_iterate: dict[str, float]
    avg_exploitability: float
    last_exploitability: float
    step_returns: list[float] = field(default_factory=list)


def _normalize(counts: dict[str, float], actions: tuple[str, ...]) -> dict[str, float]:
    total = sum(max(0.0, counts.get(a, 0.0)) for a in actions)
    if total <= 0.0:
        return {a: 1.0 / len(actions) for a in actions}
    return {a: max(0.0, counts.get(a, 0.0)) / total for a in actions}


def matrix_selfplay(
    game: SymmetricGame,
    *,
    num_steps: int = 300,
    group_size: int = 16,
    learning_rate: float = 0.2,
    opponent_refresh_every: int = 5,
    temperature: float = 1.0,
    seed: int = 0,
) -> MatrixSelfPlayResult:
    """Run frozen-snapshot self-play over ``game`` with the harness's learning core.

    One step: sample ``group_size`` simultaneous plays of learner vs a frozen
    snapshot opponent (the group is the deal-conditioned GRPO group — a single
    fixed game, so the baseline cancels the opponent's sampling noise), turn the
    row returns into advantages with ``group_advantages``, and apply one REINFORCE
    update per play. Every ``opponent_refresh_every`` steps the opponent is
    refreshed to the current learner. Exploitability is reported on the
    time-average policy, NFSP-style.
    """
    policy = TabularPolicy(seed=seed)
    average = _AverageTracker()
    opponent = policy.snapshot()
    prompt = game.prompt
    step_returns: list[float] = []

    for step in range(num_steps):
        if step > 0 and step % opponent_refresh_every == 0:
            opponent = policy.snapshot()

        learner_moves = [
            _action_from_text(c.text)
            for c in policy.sample(prompt, group_size, temperature)
        ]
        opp_moves = [
            _action_from_text(c.text)
            for c in opponent.sample(prompt, group_size, temperature)
        ]
        returns = [game.payoff[(learner_moves[i], opp_moves[i])] for i in range(group_size)]
        advs = group_advantages(returns)
        for move, adv in zip(learner_moves, advs):
            policy.update(prompt, move, adv, learning_rate)
        average.observe(policy)
        step_returns.append(sum(returns) / group_size if group_size else 0.0)

    avg = _normalize(average.distribution().get(prompt, {}), game.actions)
    last = policy.action_probs(prompt, temperature=1.0)
    return MatrixSelfPlayResult(
        game=game.name,
        average=avg,
        last_iterate=last,
        avg_exploitability=game.exploitability(avg),
        last_exploitability=game.exploitability(last),
        step_returns=step_returns,
    )


def _format_dist(dist: dict[str, float], actions: tuple[str, ...]) -> str:
    return "  ".join(f"{a}={dist.get(a, 0.0):.3f}" for a in actions)


def run_demo() -> list[MatrixSelfPlayResult]:
    """Run self-play on both games and print a before/after table. Returns the
    results so callers (and tests) can inspect them."""
    results = []
    print("Matrix-game self-play — harness learning core vs closed-form Nash\n")
    for game in (dominance_game(), rock_paper_scissors()):
        res = matrix_selfplay(game, seed=0)
        uniform = {a: 1.0 / len(game.actions) for a in game.actions}
        print(f"[{game.name}]  Nash exploitability = 0")
        print(f"  uniform start : {_format_dist(uniform, game.actions)}"
              f"   exploitability={game.exploitability(uniform):.4f}")
        print(f"  time-average  : {_format_dist(res.average, game.actions)}"
              f"   exploitability={res.avg_exploitability:.4f}")
        print(f"  last-iterate  : {_format_dist(res.last_iterate, game.actions)}"
              f"   exploitability={res.last_exploitability:.4f}\n")
        results.append(res)
    print("dominance: the core converges to the pure Nash (exploitability → 0).")
    print("rock-paper-scissors: frozen-snapshot self-play can stall at a pure")
    print("strategy (mirror ties → zero advantage → zero gradient) — the cyclic-")
    print("game instability NFSP-style averaging is designed to tame.")
    return results


if __name__ == "__main__":  # pragma: no cover - manual/Make entry point
    run_demo()
