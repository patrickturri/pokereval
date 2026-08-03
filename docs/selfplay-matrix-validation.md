# Matrix-game self-play — validating the learning core against ground truth

**TL;DR.** The self-play harness is validated offline *against the CFR solver on
Leduc*, but Leduc has no closed-form Nash to check the **learning dynamics**
against directly, and the mock LLM backend never actually learns offline. This note
adds a tiny, credential-free testbed
([`src/pokereval/rl/selfplay/matrix.py`](../src/pokereval/rl/selfplay/matrix.py))
that runs the *same* credit-assignment + policy-update core on symmetric zero-sum
**matrix games with a closed-form Nash**. It shows the core converges to the exact
equilibrium where theory guarantees it (a dominance-solvable game), and
characterizes — as a *deterministic fixed point* — why the frozen-snapshot loop
stalls on cyclic games (Rock–Paper–Scissors). That stall is exactly the
instability the harness's NFSP-style **time-averaging** is designed to tame.

Run it: `make selfplay-matrix` (instant, no OpenSpiel, no account).

## Why a matrix game

Leduc self-play is checked with the right metric — exploitability vs the CFR
solver — but two things are hard to see through it:

1. **No ground-truth dynamics.** The solver gives a number, not a target *strategy*
   the loop should be walking toward, and Leduc's equilibrium is not closed-form.
2. **The offline substrate doesn't learn.** `FakeBackend` is a fixed heuristic
   (design spec, "Risks"), so the offline LLM path proves *mechanics*, not learning;
   the tabular path learns but only on the same opaque Leduc geometry.

A symmetric zero-sum matrix game removes both problems: its Nash strategy and its
exploitability are closed-form, it needs no OpenSpiel, and a run finishes in
milliseconds — so the learning core can be unit-tested against ground truth.

The testbed reuses the harness's learning core unchanged — `group_advantages` (the
deal-conditioned GRPO baseline; here the "deal" is the fixed game, so the group
baseline cancels the opponent's sampling variance), `TabularPolicy`'s softmax +
REINFORCE update (`∇ log π(a) = e_a − π`), and `_AverageTracker`'s time-average.
Only the *game* differs: one simultaneous move instead of a sequential Leduc hand.

## Result 1 — convergence where theory guarantees it (dominance)

`dominance_game()` is a 2-action symmetric game in which `high` weakly dominates
`low` (strictly when the opponent plays `low`), so the unique Nash is the pure
strategy `high`, exploitability 0. REINFORCE has no cycle to fight here, and the
core converges cleanly and seed-robustly:

| dominance game | `high` mass | exploitability |
|---|---|---|
| uniform start | 0.500 | 0.500 |
| **time-average (self-play)** | **0.998** | **0.002** |
| Nash | 1.000 | 0.000 |

This is a tuning-insensitive check that the advantage computation and the
policy-gradient update are wired correctly: point the core at a game with an
unambiguous answer and it finds it.

## Result 2 — the cyclic-game stall, as a fixed point (RPS)

Rock–Paper–Scissors has a *cyclic* best-response structure (rock ← paper ←
scissors ← rock) and a fully **mixed** unique Nash (uniform, exploitability 0). Here
frozen-snapshot self-play need not converge — and the reason is exact:

> When the policy saturates onto a pure action, its frozen snapshot opponent plays
> the *same* pure action, so **every hand ties**. Every group return is then equal,
> `group_advantages` maps an all-equal group to **all zeros**, and the REINFORCE
> gradient `advantage · (e_a − π)` **vanishes**. A saturated mirror is a fixed
> point: the loop cannot escape a pure strategy, even though a pure strategy is
> maximally exploitable.

Empirically the last iterate collapses to a pure action (exploitability ≈ 1.0) and
even the time-average stays well off uniform. This is not a bug in the metric or
the update — it is the classic reason **single-iterate** self-play is unstable in
games that require mixing, and precisely why fictitious play tracks and reports the
**average** strategy. The three facts that compose the fixed point (mirrored pure
play ties; an all-equal group has zero advantages; a zero-advantage update is a
no-op) are pinned deterministically in
[`tests/rl/test_selfplay_matrix.py`](../tests/rl/test_selfplay_matrix.py).

## How this connects to the poker result

The Phase-2 finding was that a per-decision bandit reward **collapses** the policy
onto a deterministic mode and *raises* exploitability, because a poker equilibrium
requires mixing (see [`phase2-findings.md`](phase2-findings.md)). The matrix
testbed shows the *self-play* fix inherits a dual failure mode — a mixing game can
still trap a naive single-iterate loop at a pure strategy — and isolates the lever
that addresses it: **averaging**. It is an honest scoping statement, too. The clean
exploitability *reduction* on poker is claimed for the (gated) live run and,
offline, for the tabular Leduc result on the **time-average** policy
([`phase3-selfplay-offline.md`](phase3-selfplay-offline.md)); the matrix testbed
explains *why* averaging is load-bearing rather than incidental.

## Background & citations

- **Fictitious play** — Brown, "Iterative Solution of Games by Fictitious Play"
  (1951); Robinson, "An Iterative Method of Solving a Game," *Annals of
  Mathematics* (1951), which proves the *average* of fictitious play converges to
  the value of a zero-sum game even though the *iterates* cycle. RPS is the
  textbook example of that cycling.
- **Fictitious Self-Play / NFSP** — Heinrich, Lanctot & Silver, "Fictitious
  Self-Play in Extensive-Form Games," ICML (2015); Heinrich & Silver, "Deep
  Reinforcement Learning from Self-Play in Imperfect-Information Games"
  ([arXiv:1603.01121](https://arxiv.org/abs/1603.01121), 2016), which pairs a
  best-response learner with a supervised **average-strategy** network — the deep
  analogue of the `_AverageTracker` the harness reports on.
- **Self-play for superhuman poker** — Brown & Sandholm, "Superhuman AI for
  multiplayer poker" (*Pluribus*), *Science* (2019): equilibrium-approximating
  self-play with no human data or per-decision oracle, the formulation Phase 3
  targets.

## Reproduce

```bash
make selfplay-matrix                     # before/after table for both games
python -m pytest tests/rl/test_selfplay_matrix.py -q   # 11 deterministic checks, <1s
```
