# Strategy distance to Nash — the strategy-space companion to exploitability

Exploitability is PokerEval's headline metric: chips per hand a best-responder
extracts from a policy (0 = Nash). It is exactly the right *outcome* measure, but
it has two properties worth complementing:

1. It is a **consequence** number, in chips. It tells you a policy is exploitable,
   not *how far its mixed strategy is from the equilibrium mix*.
2. Computing it requires a **best-response traversal** of the game tree.

`strategy-distance` adds the missing **strategy-space** view: the distance between
a policy's per-info-state action distribution and the CFR Nash distribution,
computed in `O(nodes)` from the Nash reference alone — no best-response solve.

```bash
make strategy-distance VARIANT=kuhn     # ~2s, credential-free
make strategy-distance VARIANT=leduc    # slower (best-response solves in the panel)
# or: python -m pokereval.cli strategy-distance --variant kuhn --iterations 2000 --format json
```

## Why add it

PokerEval's thesis is that a poker equilibrium **mixes**, and that collapsing onto
a single action (the Phase-2 RLVR failure) is what *raises* exploitability.
[`metric-divergence`](metric-divergence.md) shows the most-cited LLM-poker score —
**action-match** — is *blind* to that collapse: it keeps climbing toward a perfect
1.0 as the policy sharpens onto its argmax, exactly the wrong direction.

Strategy distance is the metric that behaves **correctly**: it is minimised at the
Nash mix and rises as the policy collapses, **rank-tracking exploitability** where
action-match inverts. So it is (a) the right cheap proxy for *"is this policy
learning the equilibrium mix?"* and (b) a strategy-space localiser: the same
per-node distances that aggregate into the headline number say *where* the policy
departs from Nash.

## Distance measures

Per info state, over legal actions, against the Nash distribution `nash`:

- **L1** — `sum_a |π(a) − nash(a)|`, range `[0, 2]` (total variation is L1/2). The
  headline: bounded, symmetric, and directly readable as the probability mass a
  policy would have to move to become Nash at that node.
- **Jensen–Shannon divergence** — the symmetrised, always-finite, bounded (`≤ log 2`
  nats) information-theoretic distance. Reported for rigour; unlike KL it stays
  finite when a collapsed policy zeroes a Nash-support action (`KL(nash‖π) → ∞`
  there).

Both are aggregated as an unweighted mean over decision nodes, reported over
*all* nodes and over the **mixed** Nash nodes — the ones the equilibrium actually
mixes at (≥ 2 actions carry Nash mass). The mixed-node view is where a policy that
discards mixing is penalised and near-pure nodes don't dilute the signal.

## Result — a credential-free policy panel (Kuhn, 2000 CFR iterations)

Same policy family as `metric-divergence` (the Nash mix, its argmax collapse,
uniform-over-support, and a temperature sweep `p_i ∝ nash_i**(1/τ)`), scored on
strategy distance, exploitability, and action-match at once:

| Policy | τ | L1→Nash (all) | L1→Nash (mixed) ↓ | JS→Nash (mixed) | Mixed Expl. | Action-Match |
|---|---|---|---|---|---|---|
| nash_mixed | — | 0.000 | 0.000 | 0.000 | 0.0005 | 0.855 |
| nash_greedy | — | 0.291 | 0.498 | 0.101 | 0.1667 | 1.000 |
| uniform | — | 0.709 | 0.502 | 0.072 | 0.4583 | 0.500 |
| sharpened τ=2 | 2 | 0.089 | 0.129 | 0.007 | 0.0465 | 0.810 |
| sharpened τ=1 | 1 | 0.000 | 0.000 | 0.000 | 0.0005 | 0.855 |
| sharpened τ=0.5 | 0.5 | 0.089 | 0.152 | 0.008 | 0.0587 | 0.899 |
| sharpened τ=0.25 | 0.25 | 0.179 | 0.306 | 0.033 | 0.1156 | 0.944 |
| sharpened τ=0.1 | 0.1 | 0.252 | 0.431 | 0.072 | 0.1488 | 0.981 |

Read three things off the table:

- **The Nash mix is the unique floor.** `nash_mixed` (and τ=1, the same policy)
  sit at L1 = 0. Every other policy is strictly further away.
- **L1 and exploitability share that minimum.** Both bottom out at τ=1 and rise as
  the policy is sharpened toward its argmax — `nash_greedy`'s mixed-node L1 of
  0.498 lines up with its exploitability jumping to 0.167.
- **Action-match does not.** It climbs monotonically 0.810 → 0.981 as the policy
  *collapses*, and hits a perfect 1.000 at `nash_greedy` — the most exploitable
  policy in the panel. It is best exactly where the equilibrium is most betrayed.

This is the Phase-2 mode-collapse finding, restated in strategy space: the
collapse that raises exploitability also moves the strategy *away* from Nash, and
the metric that "rewards" the collapse (action-match) is the one that is blind to
mixing. Strategy distance is the strategy-space number that moves the right way.

### Leduc (2000 CFR iterations) — same shape, one honest wrinkle

| Policy | τ | L1→Nash (all) | L1→Nash (mixed) ↓ | JS→Nash (mixed) | Mixed Expl. | Action-Match |
|---|---|---|---|---|---|---|
| nash_mixed | — | 0.000 | 0.000 | 0.000 | 0.9406 | 0.866 |
| nash_greedy | — | 0.268 | 0.340 | 0.068 | 1.9417 | 1.000 |
| uniform | — | 0.853 | 0.793 | 0.142 | 2.3736 | 0.444 |
| sharpened τ=2 | 2 | 0.161 | 0.193 | 0.015 | 0.9064 | 0.785 |
| sharpened τ=1 | 1 | 0.000 | 0.000 | 0.000 | 0.9406 | 0.866 |
| sharpened τ=0.5 | 0.5 | 0.101 | 0.128 | 0.010 | 1.1502 | 0.916 |
| sharpened τ=0.25 | 0.25 | 0.165 | 0.209 | 0.027 | 1.3813 | 0.949 |
| sharpened τ=0.1 | 0.1 | 0.215 | 0.272 | 0.045 | 1.5457 | 0.973 |

The **collapse side (τ ≤ 1)** is airtight: sharpening raises L1 (0.00 → 0.27) and
exploitability (0.94 → 1.55) together, and `nash_greedy` again pairs a perfect
action-match with the worst strategy distance and near-worst exploitability.

The **wrinkle** is on the flatter side: `sharpened τ=2` is marginally *less*
exploitable (0.9064) than the CFR reference itself (0.9406). That is not a bug in
the metric — it is a fact about the reference: 2000 CFR iterations on Leduc leave
a policy that is still ~0.94 exploitable (true Nash is 0), so slightly flattening
it happens to help. L1 is measured *against that reference*, so it floors exactly
at τ=1 by construction, whereas exploitability's exact minimum can sit just off it
until CFR converges further. The two metrics therefore share the minimum on Kuhn
(which CFR solves quickly) and share the collapse-side *direction* everywhere; the
flat-side gap is a CFR-convergence artifact, and it shrinks as iterations grow.

## Scope / honesty

- The panel is **solver-only and deterministic** — no model, no API keys, no
  training. It demonstrates the *metric's* behaviour on policies derived from the
  CFR solution; it is not itself a model result.
- L1/JS are **unweighted** over decision nodes (each mixed node counts once). A
  reach-weighted variant (weight each node by its Nash realisation probability)
  would tie the aggregate even more tightly to exploitability; it is a natural
  follow-up and is deliberately out of scope here to keep the metric a pure,
  best-response-free `O(nodes)` pass.
- Strategy distance is a **proxy**, not a replacement: exploitability remains the
  ground-truth outcome metric and CFR remains the way to *solve* the game. The
  value here is a cheap, localisable, strategy-space companion that agrees with
  exploitability's direction — unlike action-match.

Covered by `tests/eval/test_strategy_distance.py` (the L1/JS math and the panel's
Nash-minimum / collapse-direction claims are asserted deterministically at a fixed
seed). References: L1 / total-variation distance to equilibrium is the standard
convergence measure in regret-minimisation and fictitious-play analysis (Zinkevich
et al., 2007; Heinrich & Silver, 2016).
