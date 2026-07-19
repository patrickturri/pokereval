# Head-to-head arena — average-case winnings vs. worst-case exploitability

Exploitability, PokerEval's headline metric, is a **worst-case** number: the
chips/hand a *tailored best-responder* — a counter-strategy built specifically to
punish your policy — extracts from you. That is the right robustness lens, and it
is exactly why the Phase-2 "collapsed" policy looks so bad: pinning every decision
to a single action makes it trivial to exploit **if the opponent targets you**.

It also invites an obvious objection:

> *Does the collapsed policy actually lose money in practice? Against a fixed,
> non-adversarial opponent it might do fine — even win.*

The arena answers this head-on by playing real hands. Given two policies it runs a
duplicate (seat-swapped) match and reports mean **chips/hand**; `round_robin`
scores the same credential-free policy panel `metric-divergence` uses and prints an
antisymmetric payoff matrix, a ranking, and each policy's exploitability alongside.

```bash
make arena VARIANT=kuhn      # fast (~seconds)
make arena VARIANT=leduc     # a few minutes — dominated by the CFR solve, not the match
# or: python -m pokereval.cli arena --variant leduc --deals 4000 --format json
```

Everything is derived from the CFR Nash solution — **no model, no API keys**.

## The finding: the two lenses disagree

**Leduc** (`--iterations 2000 --deals 4000 --seed 0`):

| Rank | Policy | Mean chips/hand vs field ↑ | Exploitability (worst-case) ↓ |
|---|---|---|---|
| 1 | **nash_greedy** (collapsed) | **+0.760** | **1.942** |
| 2 | nash (the mix) | +0.697 | 0.941 |
| 3 | uniform | −0.114 | 2.374 |
| 4 | anti_nash | −1.344 | 4.054 |

Read it twice. By **average-case winnings**, the collapsed `nash_greedy` policy is
the *best* policy in the panel — it out-earns even the Nash mix against this field.
By **worst-case exploitability**, collapsing the mix onto its argmax makes it **2×
more exploitable** than the mix it came from. The policy that wins the most money
against the opponents it happens to face is the one a best-responder punishes
hardest.

**Kuhn** (same settings) tells the same story even more sharply on the exploitability
axis:

| Rank | Policy | Mean chips/hand vs field ↑ | Exploitability (worst-case) ↓ |
|---|---|---|---|
| 1 | nash (the mix) | +0.142 | 0.0005 |
| 2 | **nash_greedy** (collapsed) | **+0.130** | **0.167** |
| 3 | uniform | −0.029 | 0.458 |
| 4 | anti_nash | −0.243 | 1.083 |

`nash_greedy` is a comfortable net winner (+0.130 chips/hand vs the field) — yet
collapsing the mix onto its argmax multiplies exploitability **309×** (0.0005 →
0.167). Head-to-head win-rate would rank it a strong second and hide the leak
entirely.

### Payoff matrix (Leduc, chips/hand, row vs column)

| vs → | nash | nash_greedy | uniform | anti_nash |
|---|---|---|---|---|
| **nash**        | —      | −0.027 | +0.666 | +1.454 |
| **nash_greedy** | +0.027 | —      | +0.706 | +1.546 |
| **uniform**     | −0.666 | −0.706 | —      | +1.032 |
| **anti_nash**   | −1.454 | −1.546 | −1.032 | —      |

The matrix is antisymmetric (`M[i][j] = −M[j][i]`) because the seat-swapped match is
exactly zero-sum. Note that Nash's row is `≥ 0` everywhere within noise: a minimax
strategy guarantees expected value ≥ the game value (0, by symmetry) against *any*
opponent, so **Nash never loses the seat-averaged match in expectation**. It is also
the only policy whose exploitability goes to 0 as CFR converges. But it is *not* the
maximal exploiter of weak opponents — `nash_greedy` beats uniform and anti-Nash by
more, which is exactly how it climbs to rank 1 on Leduc.

## Why this matters

This is the same lesson as the Phase-2 negative result, viewed from the opposite
side. Phase 2 showed that optimizing a **per-decision** reward (match the solver's
action) collapses the policy and *raises* exploitability. The arena shows why that
collapse can hide in plain sight: **the collapsed policy is not a bad poker player
in the average case** — it can be the best earner against a fixed field. A benchmark
that scores head-to-head win-rate (or the closely-related action-match, see
[`metric-divergence.md`](metric-divergence.md)) would reward it. Only a worst-case
metric — exploitability, a best-responder built to punish *this* policy — exposes
the fragility. That is the entire reason PokerEval treats exploitability, not
win-rate, as the headline.

## Method notes

- **Duplicate / seat-swap variance reduction.** Each deal is played twice with the
  seats swapped and the learner's two returns averaged into one paired sample. The
  same cards fall in both orientations, so the dominant card-luck variance cancels —
  the pairing used by the Annual Computer Poker Competition, and the simplest case
  of the AIVAT estimator (Burch, Schmid, Moravčík, Kan & Bowling, *AIVAT: A New
  Variance Reduction Technique for Agent Evaluation in Imperfect Information Games*,
  AAAI 2018, [arXiv:1612.06915](https://arxiv.org/abs/1612.06915)). At 4000 paired
  deals the panel's edges are all significant at 95%.
- **Zero-sum matrix.** Each unordered pair is played once; the reverse cell is its
  negation, since the seat-swapped duplicate match gives player B exactly −A.
- **Cost.** Runtime is dominated by the CFR solve (Leduc ≈ 3 min at 2000 iterations,
  shared with `metric-divergence` and `leak-attribution`); the 48k hands themselves
  take a fraction of a second, so `--deals` is effectively free. Pass `--iterations`
  lower for a quicker (looser) Nash, or wire in CFR+ (see
  [`solver-cfr-plus.md`](solver-cfr-plus.md)) for the same exploitability in ~5×
  fewer iterations.

## Reproduce

```bash
python -m pokereval.cli arena --variant leduc --iterations 2000 --deals 4000 --seed 0
python -m pokereval.cli arena --variant kuhn  --iterations 2000 --deals 4000 --seed 0
```

Numbers are deterministic for a fixed `(variant, iterations, deals, seed)`.
