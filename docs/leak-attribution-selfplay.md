# Where does self-play still leak? Attributing the Phase-3 policy

**TL;DR.** Two credential-free tools already live in this repo: the Phase-3
**tabular self-play** loop (drives Leduc mixed exploitability from the uniform
~2.37 down to ~1.6 offline) and **exploitability leak attribution** (localizes
*which* decisions a policy bleeds chips on). This note connects them. Leak
attribution used to accept only *solver-derived* policies (the collapsed argmax, a
sharpened mix, Nash itself). A small bridge — `eval/sampled_policy.py` — now turns
**any sampler** into an attributable info-state policy, so attribution can be
pointed at the *learned* self-play average. The payoff: the single "still ~1.66
exploitable" number becomes a **short, ranked, targetable list** of the decisions
the learned policy hasn't gotten right yet. Run it with `make
leak-attribution-selfplay`. No model, no API keys, no Tinker.

## The missing bridge: sampler → policy

Every policy-space tool in the repo (leak attribution, mixed exploitability,
strategy distance) speaks one shape: `info_key -> {action_id: prob}`. Solver
policies are born in that shape; a *sampler* — a frontier model, or the self-play
average — is not. `eval/sampled_policy.py` closes the gap with two inverse
helpers:

- **`sampled_policy(variant, spots, sampler, samples, temperature)`** estimates a
  sampler's per-node action distribution by drawing `samples` completions at each
  decision node (reusing the Phase-2 evaluator's `mixed_distribution`, so parse
  failures are dropped exactly as they are in exploitability evaluation) and
  normalizing the counts.
- **`policy_to_sampler(spots, policy)`** is the inverse: it materializes a
  `DistByKey` policy as a prompt-keyed `FrozenDistSampler`, so a solver policy can
  be evaluated *through* the sampler interface. The two compose to the identity on
  point-mass policies — a checkable invariant the tests assert directly.

The bridge is pure plumbing over validated components. The solver is consulted
only inside attribution, at eval time, exactly as everywhere else in PokerEval —
and the tabular self-play average it attributes is trained with **no oracle** and
no account (`rl/selfplay/tabular.py`, exposed here via
`tabular_selfplay_average_sampler`).

## Result: the self-play average's residual leaks (Leduc)

`make leak-attribution-selfplay` trains the tabular self-play average
(`--selfplay-preset tabular`, seed 0) and attributes its exploitability across
Leduc's decision nodes. The bridged policy's mixed exploitability comes out at
**1.66** — matching the Phase-3 offline result (~1.6, see
[`phase3-selfplay-offline.md`](phase3-selfplay-offline.md)), a reassuring
end-to-end cross-check that the sampler→policy bridge is faithful. Attribution
then decomposes the gap to the CFR reference (`--iterations 1000`):

**Policy exploitability:** 1.6596 (CFR reference 0.8313; gap +0.8283 chips/hand; 594 mixed decision nodes ranked)

Action ids are OpenSpiel's (`1` = check/call, `2` = bet/raise, `0` = fold):

| Rank | Info state (Leduc) | Legal | Marginal leak ↓ | Policy → Nash |
|---:|---|---:|---:|---|
| 1 | `…[Private: 0][Round 1][Player: 0]…` | 2 | +0.2203 | {1:0.02, 2:0.98} → {1:0.92, 2:0.08} |
| 2 | `…[Private: 0][Round 1][Player: 0]…` | 3 | +0.1352 | {0:0.17, 1:0.27, 2:0.56} → {0:0.95, 1:0.03, 2:0.02} |
| 3 | `…[Private: 3][Round 1][Player: 0]…` | 2 | +0.0560 | {2:1.00} → {1:0.25, 2:0.75} |
| 4 | `…[Private: 0][Round 2][Player: 0]…` | 2 | +0.0352 | {1:0.30, 2:0.70} → {1:0.87, 2:0.13} |
| 5 | `…[Private: 0][Round 1][Player: 1]…` | 2 | +0.0292 | {1:0.47, 2:0.53} → {1:0.71, 2:0.29} |

**Repairing the top 3 nodes to Nash closes 34% of the gap**; repairing all 934
deviating nodes recovers the reference exactly (0.8313). So most of the self-play
average's residual exploitability lives in a *handful* of decisions — for example
node #1, where the learner bets a weak private card 98% of the time (`2:0.98`)
while the equilibrium mostly checks it (`1:0.92`). That is a concrete, legible
to-do list for the policy, extracted with no oracle in the loop and no training
spend.

### Concentrated (learned) vs. diffuse (collapsed) leak profiles

Attributed the same way, the **oracle-argmax collapse** — `POLICY=collapsed`,
which plays the *solver's* single best action at every node — has a very
different leak shape: its worst node leaks only **+0.05**, and its top 3 close
just **18%** of the gap because its leak is *spread thin* across the many mixed
nodes it flattened to a point mass (this is the Phase-2 mode collapse, localized).
The oracle-informed collapse is a strong baseline, so the comparison is about
*shape*, not a winner: **partial self-play concentrates its error into a few
genuine strategic mistakes** the method pinpoints, whereas **mode collapse smears
small mixing sacrifices everywhere**. Concentrated error is the more actionable
kind — you can read the top of the list and know exactly what to fix.

> **On the reference.** Vanilla CFR converges slowly on Leduc, so the reference
> policy at 1000 iterations is itself ~0.83 exploitable, not 0 — attribution
> decomposes the gap to *that* reference (and full repair lands on it exactly).
> The decomposition is exact w.r.t. the reference regardless of its tightness; use
> a larger `--iterations` for a tighter one. On Kuhn the reference converges to ~0
> and full repair recovers true Nash — see [`leak-attribution.md`](leak-attribution.md).

## Reproduce

```bash
make leak-attribution-selfplay                       # Leduc, tabular preset (minutes: CFR solves + best-response pass)
make leak-attribution-selfplay VARIANT=kuhn SELFPLAY_PRESET=tabular_smoke   # fast
# or directly, with JSON for archival:
python -m pokereval.cli leak-attribution --variant leduc --policy selfplay \
    --selfplay-preset tabular --format json
```

Everything runs offline with **no API keys and no Tinker account**. The bridge and
the end-to-end path are covered by `tests/eval/test_sampled_policy.py`: the
point-mass round-trip identity, that a faithfully-sampled Nash mix attributes to
~zero leak, and that the trained self-play average is a valid, attributable policy
whose full repair lands exactly on the CFR reference.

## Honesty / scope

- This localizes the *tabular* self-play average on the small games; it makes no
  claim about an LLM policy (that run stays gated behind `--live`). The
  contribution is the **method**: attribution — and every other policy-space tool
  — now works on any learned/sampled policy, not just solver-derived ones.
- Marginal leaks are a one-at-a-time decomposition and need not sum to the total
  (best response is non-linear); the **cumulative** curve is the honest accounting
  and lands exactly on the reference once every deviating node is repaired. See
  [`leak-attribution.md`](leak-attribution.md) for the full method and caveats.
