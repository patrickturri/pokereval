# The Kuhn strategy card — the equilibrium, read as poker

Every other metric in PokerEval collapses a policy to one number: exploitability,
the chips per hand a best-responder extracts. That number tells you a policy is
sound; it never tells you *what the policy does*. The **strategy card** renders the
CFR Nash solution of Kuhn poker as a human-readable strategy — hand by hand,
situation by situation — and labels each decision with its poker meaning (bluff,
value bet, bluff-catch, fold).

It is **credential-free and deterministic**: the card is computed straight from the
CFR solver (no model, no API keys, no training), and every frequency it surfaces is
a closed-form quantity from Kuhn's 1950 analysis — the same numbers the solver is
validated against in [`solver-validation.md`](solver-validation.md).

```bash
make strategy-card            # or: python -m pokereval.cli strategy-card --variant kuhn
```

## The card

Kuhn's deck is three cards — Jack (worst), Queen (middle), King (best) — and each
player acts at most twice. That is 12 decision nodes. Here is the whole
equilibrium, next to the **collapsed (argmax) policy** — the pure policy
mode-collapse produces (the Phase-2 RLVR failure):

| Hand | Situation | Nash strategy | Mixes? | Collapse plays | Poker reading |
|---|---|---|---|---|---|
| Jack | open (first to act) | check 80%, bet 20% | 🎲 yes | check | bluff the Jack — bet 20% of the time |
| Jack | facing a check | check 67%, bet 33% | 🎲 yes | check | bluff the Jack — bet 33% of the time |
| Jack | facing a bet | fold 100%, call 0% | — no | fold | fold the Jack (nothing to catch — give up) |
| Jack | checked, now facing a bet | fold 100%, call 0% | — no | fold | fold the Jack (nothing to catch — give up) |
| Queen | open (first to act) | check 100%, bet 0% | — no | check | check the Queen (thin — rarely bet) |
| Queen | facing a check | check 100%, bet 0% | — no | check | check the Queen (thin — rarely bet) |
| Queen | facing a bet | fold 67%, call 33% | 🎲 yes | fold | bluff-catch the Queen — call 33% of the time |
| Queen | checked, now facing a bet | fold 47%, call 53% | 🎲 yes | call | bluff-catch the Queen — call 53% of the time |
| King | open (first to act) | check 41%, bet 59% | 🎲 yes | bet | value-bet the King — bet 59% of the time |
| King | facing a check | check 0%, bet 100% | — no | bet | value-bet the King — bet 100% of the time |
| King | facing a bet | fold 0%, call 100% | — no | call | value-call the King (the nuts — always call) |
| King | checked, now facing a bet | fold 0%, call 100% | — no | call | value-call the King (the nuts — always call) |

## The closed-form frequencies, checked live

The card doesn't just *look* like textbook Kuhn; it reproduces its exact
frequencies. `make strategy-card` extracts and checks them every run:

| Classic Kuhn frequency | Measured | Closed form | ✓ |
|---|---|---|---|
| 3:1 value:bluff (bet King / bet Jack, as opener) | 3.017 | 3.000 | ✅ |
| bluff the Jack facing a check (P2 bets 1/3) | 0.333 | 0.333 | ✅ |
| bluff-catch the Queen facing a bet (call 1/3) | 0.335 | 0.333 | ✅ |
| value-bet the King facing a check (always) | 1.000 | 1.000 | ✅ |
| fold the Jack to a bet (always) | 1.000 | 1.000 | ✅ |

(Values shown are from the default `make strategy-card`, i.e. 2000 CFR iterations;
the last digit tightens toward the closed form as iterations increase — Kuhn's
opener-bluff parameter α lives on a continuum, so 20% is one point of the
equilibrium family, not a unique constant.)

- **3 : 1 value-to-bluff.** As the opener, Nash bets the King three times as often
  as it bets the Jack (0.60 vs 0.20). The Jack bet is a pure bluff; the ratio is
  the frequency that makes an opponent indifferent to calling.
- **1/3 bluff the Jack.** Facing a check, the second player bets the worst hand
  exactly one third of the time — bluffing *because* it can never win a showdown.
- **1/3 bluff-catch.** Facing a bet, the Queen calls exactly one third of the time.
  That is the indifference frequency: call too often and bluffs are punished, call
  too rarely and bluffing becomes free.

## Why it matters: what mode-collapse throws away

Read the `Mixes?` and `Collapse plays` columns together. Nash mixes 5 of the 12
decisions. The argmax collapse plays **all five purely** — and two of them collapse
the wrong way for deception:

- it **never bluffs the Jack** (bet 33% → check), and
- it **never bluff-catches the Queen** facing a bet (call 33% → fold).

Those are exactly the two decisions [`leak-attribution.md`](leak-attribution.md)
finds bleed the most chips, and exactly the mixing a bandit/RLVR objective cannot
represent ([`phase2-findings.md`](phase2-findings.md)). The strategy card is that
same finding made legible: **mode-collapse doesn't misplay the pure spots — it
deletes the bluffing.** Action by action, in plain poker.

## Reproduce

```bash
make strategy-card                                   # markdown card + checks
python -m pokereval.cli strategy-card --format json  # machine-readable, for archival
```

Only Kuhn is annotated: it is the variant with a closed-form equilibrium, so every
number on the card has a name and a proof. Leduc has no closed form; its policies
are summarized by the exploitability metrics instead.

## References

- H. W. Kuhn, "A Simplified Two-Person Poker," *Contributions to the Theory of
  Games*, 1950 — the original three-card analysis and its one-parameter
  equilibrium family.
