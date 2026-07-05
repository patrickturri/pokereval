# Deal-conditioned credit assignment: measuring the card luck we cancel

**TL;DR.** The Phase-3 self-play design conditions each GRPO group on a *single
fixed deal* (replay `G` complete hands from the identical cards) so that the
group-mean baseline cancels the deal's intrinsic card luck and the advantage
isolates decision quality. This note *measures* that effect, credential-free and
solver-free: on Leduc, with a uniform self-play policy, **~25% of raw
showdown-return variance is card luck** (between-deal), and deal-conditioning
cuts the advantage estimator's variance by **~1.33×**. The reduction is exact in
principle (law of total variance) and validated by a test that pins the identity
to floating-point tolerance.

Reproduce:

```bash
python scripts/credit_assignment.py            # print the decomposition
make credit-assignment                          # ...and write docs/assets/credit-assignment.json
```

## The design decision this validates

From [`docs/specs/2026-06-23-selfplay-design.md`](../specs/2026-06-23-selfplay-design.md):

> **Credit assignment = deal-conditioned GRPO baseline.** Sample `G` complete
> hands from the *same* dealt cards/board (same chance outcomes); the baseline is
> the mean learner return over that group, so the deal's intrinsic card luck
> cancels and the advantage isolates decision quality.

Poker return is dominated by *what you were dealt*. A pot won with pocket kings
says little about whether the *decisions* were good. A learning signal that does
not subtract the deal's expected value spends much of its variance rewarding and
punishing card luck the agent never chose — noise that slows RL and, at worst,
biases it toward whatever cards happened to co-occur with a betting pattern.

## The decomposition

Let `R` be the learner's showdown return and `D` the deal (both players' hole
cards + board). The **law of total variance** splits `R` exactly:

```
Var(R) = Var( E[R | D] )      +      E[ Var(R | D) ]
         \___ between-deal ___/       \___ within-deal ___/
             = card luck                 = decision quality / play noise
```

- The **between-deal** term is variance in the *average* outcome across deals —
  pure card luck, since it is what remains after averaging out every decision.
- The **within-deal** term is variance *at a fixed deal* — it can only come from
  the agents' (stochastic) decisions, because the cards are held constant.

A **deal-conditioned** advantage subtracts the per-deal mean (`R − Ê[R|D]`), so
its variance is the within-deal term only — the card-luck term is removed. A
**naive pooled** advantage subtracts the grand mean (`R − Ê[R]`), so it carries
the full `Var(R)`. The variance-reduction factor is therefore
`Var(R) / E[Var(R|D)] = 1 / (1 − card-luck fraction)`.

`src/pokereval/rl/selfplay/credit.py` implements the count-weighted population
form, so `between + within == total` is an algebraic identity (not an
approximation) for arbitrary group sizes — a strong invariant the test suite
checks exactly.

## Measured result (Leduc, uniform self-play, no solver, no account)

`make credit-assignment` plays 400 deals × 16 replays (6,400 hands) with a fresh
uniform tabular policy against a frozen snapshot of itself — the exact
learner/opponent setup the self-play loop starts from — and decomposes the
returns:

| Component of showdown-return variance | Value | Share |
|---|---:|---:|
| Total `Var(R)` (what a pooled baseline sees) | 20.21 | 100% |
| Between-deal (**card luck**, removed by conditioning) | 5.05 | **25.0%** |
| Within-deal (**decision quality**, the signal we keep) | 15.16 | 75.0% |
| **Deal-conditioning variance reduction** | **1.33×** | |

So a pooled baseline would let a quarter of the learning signal be card luck the
agent never chose; deal-conditioning removes it. The magnitude is honest and
directional — the *sample* within/total ratio at a given `G` is exactly the
variance ratio of the two advantage estimators the loop could use, so 1.33× is
the operational benefit at `G = 16`, not an idealized bound. (Smaller groups
report a slightly larger apparent card-luck share because a few-hand deal mean is
itself noisy; larger `G` sharpens the estimate toward the population value.)

This is measured with the **game engine alone** — the CFR solver is never
consulted. It complements the solver-based exploitability curve: exploitability
says *how far from Nash* the learned policy is; this says *why the credit-
assignment scheme that trains it is low-variance in the first place*.

## Where this sits in the literature

- **Group-relative baselines (GRPO).** Removing a per-group mean as the baseline
  is exactly the variance-reduction move in GRPO (Shao et al., *DeepSeekMath:
  Pushing the Limits of Mathematical Reasoning in Open Language Models*, 2024,
  arXiv:2402.03300), which drops the value network and normalizes rewards within
  a sampled group. Conditioning that group on a fixed *deal* is the poker-shaped
  choice of *what* to hold constant so the baseline cancels the right nuisance
  variable.
- **Control variates / AIVAT.** Conditioning out chance to shrink evaluation
  variance is the core idea of **AIVAT** (Burch, Schmid, Moravčík & Bowling,
  *AIVAT: A New Variance Reduction Technique for Agent Evaluation in Imperfect
  Information Games*, AAAI 2018, arXiv:1612.06915), which subtracts a baseline
  for both chance events and actions. Deal-conditioning is a lightweight special
  case: hold the chance events (the deal) fixed across a group so their
  contribution cancels in the mean.
- **Duplicate poker.** Human–AI matches for **Libratus** and **Pluribus** (Brown
  & Sandholm, *Superhuman AI for multiplayer poker*, *Science* 2019) use
  duplicate/mirrored deals so the same cards are played from both sides and card
  luck cancels between the paired results — the same "hold the deal fixed"
  principle applied to evaluation rather than training.
- **Law of total variance.** The exact `between + within` split is textbook
  (e.g. Weiss, *A Course in Probability*, 2005); here it turns the design
  rationale into a checkable number and a unit-test invariant.

## What is *not* claimed

- This measures the **variance** of the credit signal, not a policy improvement.
  The offline positive-learning result (exploitability actually dropping) is the
  separate tabular self-play run
  ([`docs/phase3-selfplay-offline.md`](../phase3-selfplay-offline.md)).
- The uniform policy is a stand-in for "the loop's starting point." The card-luck
  fraction will shift as the policy sharpens (folds cut some hands short), but the
  *direction* — a substantial chunk of return variance is the deal — holds
  wherever showdowns are reached.
