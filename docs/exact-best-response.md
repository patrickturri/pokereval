# Independent exact best-response exploitability (a metric cross-check)

Every headline number in PokerEval is **exploitability vs CFR** — chips per hand
a best responder extracts from a policy (0 = Nash). If that one number is wrong,
every claim built on it is wrong. This note documents a second, independent
implementation of it (`src/pokereval/solver/best_response.py`) whose only job is
to keep the primary metric honest.

## Why a second implementation

The standard path (`solver/nash.py`: `exploitability_of_choices` /
`exploitability_of_distribution`) measures a strategy by writing it into an
OpenSpiel `TabularPolicy` and calling OpenSpiel's native best response. That
write step hides a sharp edge: a `TabularPolicy` row has one slot per
`num_distinct_actions()` and is indexed by **global action id**, *not* by
position within `legal_actions()`. In Leduc the actions are `fold=0`, `call=1`,
`raise=2`; at a node where the player is first to act, fold is illegal and
`legal_actions() == [1, 2]`. Writing that row **positionally** —
`for i, a in enumerate(legal): row[i] = ...` — puts call's mass on the fold slot
and raise's mass on the call slot, leaving raise at its stale default. The
policy no longer sums to 1 over legal actions, and the measured exploitability
is inflated.

Kuhn is immune: every Kuhn node has both of its distinct actions legal
(`legal_actions() == [0, 1]`), so position always equals action id.

This is not hypothetical — it is exactly the kind of bug that shifts a headline
result. The independent oracle here takes the policy as a plain query function
`(info_state_string, legal_action_ids) -> {action_id: prob}` and walks the
extensive-form game tree directly. It never builds a `TabularPolicy` and never
calls OpenSpiel's exploitability module, so it **cannot** inherit a write-path
bug from either.

## What it computes, and how it's validated

`best_response.exploitability(game, policy)` returns exact exploitability
(`NashConv / 2`) via the textbook two-pass best response (Johanson et al.,
IJCAI 2011): accumulate each best-response information set's
counterfactual-reach-weighted decision nodes, then evaluate with one committed
action per information set (the imperfect-information constraint — the responder
cannot condition on the opponent's hidden card).

Ground truth for a *well-formed* policy is OpenSpiel's own native best response.
The test suite (`tests/solver/test_best_response.py`) pins the oracle to it to
floating-point exactness (`abs=1e-9`) across a policy panel — Nash, uniform,
first-legal-action, and two seeded deterministic policies — for both games:

| Policy (Leduc) | Independent oracle | OpenSpiel native |
|---|---:|---:|
| Nash (CFR+) | ~0.001 | ~0.001 |
| Uniform random | 2.3736 | 2.3736 |
| First-legal-action (the collapsed policy) | **1.0000** | **1.0000** |

## The corrected headline number

The Phase-2 mode-collapse policy is the deterministic *first-legal-action*
heuristic (the RLVR run collapsed onto it byte-for-byte, and it is also the
`FakeBackend` mock). Measured through this independent path, its true Leduc
greedy exploitability is **exactly 1.00** — not the 1.75 the positional bridge
historically reported. The correction is confirmed here without touching
`solver/nash.py` at all, and it agrees with the production-side fix in PR #33 and
the contract test in PR #36. On Kuhn the oracle and the standard bridge agree to
`1e-9` (the bridge is correct there), which the tests also assert.

## Relationship to Local Best Response

Local Best Response (`eval/lbr.py`) is a deliberately weakened responder that
yields a *lower bound* on exploitability — the right tool when the game or the
policy is too large to solve exactly (a black-box model over No-Limit Hold'em).
This module is the **exact** best response: ground truth on Kuhn/Leduc, where the
tree fits in memory. The two are complementary — LBR certifies "at least this
exploitable" at scale; the exact oracle says precisely how exploitable on the
small games and validates the primary metric.

## Reproduce

```bash
make exact-br          # panel of policies × {kuhn, leduc}, exact exploitability
```

Credential-free: no API keys, no Tinker account (OpenSpiel + CFR only).

## References

- H. W. Kuhn, "A Simplified Two-Person Poker" (1950) — Kuhn's analytic equilibrium.
- Johanson, Waugh, Bowling, Zinkevich, "Accelerating Best Response Calculation in
  Large Extensive Games," IJCAI 2011 — the best-response value algorithm.
- Lisý & Bowling, "Equilibrium Approximation Quality of Current No-Limit Poker
  Bots," IJCAI 2017 — Local Best Response (the approximate, scalable companion).
