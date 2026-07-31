# How many hands to *trust* a head-to-head result?

Exploitability (PokerEval's headline metric) is a property of **one** policy,
computed exactly from the CFR solver — no sampling, no noise. But the moment you
ask the *empirical* question — does agent A actually beat agent B across a
match? — you are back in Monte-Carlo territory, and poker is notorious for it:
a single hand's result is dominated by *which cards were dealt*, so a raw
head-to-head win-rate needs a punishing number of hands before its sign, let
alone its magnitude, is statistically real. This is why superhuman-poker results
are reported with variance-reduction estimators rather than raw win-rates
(Libratus and Pluribus used **AIVAT**; DeepStack and the Annual Computer Poker
Competition used duplicate/mirror matches).

`match-significance` makes that rigor concrete and **credential-free**. It plays
two solver-derived policies head to head and reports, for A's per-hand chip edge:

- the point estimate with a 95% confidence interval and a two-sided p-value,
- the **number of hands required** to call the edge significant at a target
  confidence and power, and
- how much of that sample size the standard **duplicate (seat-swap)** trick saves.

```bash
make match-significance                       # Nash vs the collapsed Phase-2 policy
make match-significance POLICY_A=nash POLICY_B=uniform   # the high-variance regime
# or directly, with full control:
python -m pokereval.cli match-significance --variant leduc \
    --policy-a nash --policy-b uniform --deals 3000 --iterations 1000
```

## The finding: the sample size is set by the *opponent*, not the edge

All three matchups below pit policies whose per-hand edge is roughly the same
(~0.6–0.8 chips/hand). The number of hands needed to *prove* that edge ranges
over **two orders of magnitude** — driven entirely by how much variance the
opponent's play injects into each pot.

| A vs B (Leduc) | Edge (chips/hand) | Per-hand variance | Hands to detect (naive) | Hands to detect (duplicate) | Duplicate saving |
|---|---|---|---|---|---|
| nash vs collapsed | +0.567 | 0.61 | 15 | 12 | 1.32× |
| uniform vs collapsed | +0.759 | 0.37 | 6 | 6 | 1.13× |
| **nash vs uniform** | +0.608 | **18.7** | **399** | **264** | **1.51×** |

*(95% two-sided significance, 80% power; `--deals 3000 --iterations 1000
--seed 0`. Small integer counts move by ±1 with the seed.)*

The **nash-vs-uniform** row is the cautionary tale: the same ~0.6-chip edge that
took **15** hands to establish against the collapsed policy takes **~400**
against uniform-random, because uniform's indiscriminate raising blows the
per-hand variance up from 0.6 to **18.7**. An evaluator who fixed the hand budget
at "a few hundred hands" would confidently rank Nash over the collapsed policy
and *fail to distinguish it from random* — same edge, 25× the noise. Reporting a
raw win-rate without its sample-size context is how poker evaluations mislead.

## Duplicate (mirror) scoring — the cheap first lever

Each dealt hand is played **twice from identical cards with the seats swapped**,
so across the pair A holds both players' cards once and B holds them once.
Summing A's two results cancels the deal's intrinsic card luck — the single
largest variance source — leaving only decision quality. This is the
duplicate-bridge idea, standard in the Annual Computer Poker Competition, and it
is the *same* variance the Phase-3 self-play harness cancels with its
**deal-conditioned GRPO baseline**: both fix the deal and vary only the play.

Above, duplicate scoring reaches the same significance in **1.1×–1.5× fewer
hands**. The saving is real but modest here — Leduc has a single private card and
small pots, so there is only so much card luck to cancel. In full No-Limit
Hold'em the effect is far larger, which is why the technique is universal there.

The tool reports the **hands-saved factor** directly, so the design decision is
made from numbers. The Phase-3 spec deferred AIVAT as YAGNI —
> "deal-conditioning already cancels the dominant card-luck variance; add only if
> empirical variance is still too high."

This tool *measures* the residual variance after duplicate scoring, which is
exactly the budget AIVAT (a solver-value control variate layered on top of
duplicate scoring — Burch, Schmid, Moravčík & Bowling, AAAI 2018) would compete
against. On Leduc, with duplicate scoring already in hand, the residual is small
enough that the YAGNI call holds — now demonstrably, not by assertion.

## What's computed

- **Policies** (`--policy-a`/`--policy-b`, any of `nash`, `collapsed`,
  `uniform`) are built from the CFR solver and the labeled-spot generator, keyed
  by the *rendered decision prompt* so they are drop-in `SamplingClient`s — the
  exact same interface the self-play rollouts and the Phase-2 evaluator consume.
- **The match** replays each deal from both seats (`selfplay.rollout.play_hand`),
  reusing the Phase-3 hand stepper unchanged.
- **The statistics** are pure Python (normal CDF via `erf`, the quantile via
  Acklam's rational approximation), so the eval path stays dependency-light —
  no scipy.

Sample size uses the standard one-mean power formula
`n = ((z_{1−α/2} + z_power) · σ / |μ|)²`, charged per *hand*: the naive estimator
spends one hand per observation at variance `σ²_single`; duplicate spends two
hands per mirrored pair at variance `σ²_pair`, so its hand budget is
`2 · (z_{1−α/2} + z_power)² · σ²_pair / μ²` and the hands-saved factor is
`σ²_single / (2 · σ²_pair)`.

## References

- Burch, Schmid, Moravčík, Bowling. *AIVAT: A New Variance Reduction Technique
  for Agent Evaluation in Imperfect Information Games.* AAAI 2018.
- Brown, Sandholm. *Superhuman AI for multiplayer poker* (Pluribus). Science 2019
  — reports results with AIVAT-reduced variance.
- Bowling, Burch, Johanson, Tammelin. *Heads-up limit hold'em poker is solved.*
  Science 2015 — duplicate matches in the Annual Computer Poker Competition.
