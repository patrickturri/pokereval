# Auditing the synthetic-data flywheel: a label-quality gate

**TL;DR.** The Phase-2 finding — that single-step RLVR against a per-decision Nash
oracle *raises* exploitability — is only as trustworthy as the **labels** the reward
optimizes against. Each synthetic spot ships a `nash_action_probs` distribution used
as a *verifiable reward* and a set of failure-mode `tags` that steer generation. If a
label put mass on an illegal action, failed to normalize, or carried a tag that
contradicted its own distribution, the reward would be silently wrong. `make
synth-audit` is the automated gate: it re-checks those invariants **independently of
the solver that produced the labels** and reports coverage, credential-free. The
checked-in result (`docs/assets/synth-audit.json`) is a clean pass on both variants,
with labels normalized to within machine epsilon.

## Why gate the data at all

Every headline number in this repo rests on two things being correct: the CFR solver
(validated against Kuhn's closed-form equilibrium — see
[`solver-validation.md`](solver-validation.md)) and the **data pipeline that turns the
solver's output into training labels**. The solver can be exactly right and the flywheel
still ship a broken dataset — an inverted action map, a normalization bug, a tag rule
drifting out of sync with the distribution it names. Those are exactly the failures a
solver-validation test cannot catch, because they live *downstream* of the solver. So the
audit deliberately re-derives its checks from the label alone, not from the solver.

## The invariants (what the RLVR loop assumes)

For every spot's `nash_action_probs` distribution `d` at a state with legal actions `L`:

1. **Support ⊆ legal.** Every action carrying mass is in `L`. (A reward that pays out on
   an illegal action teaches the model to play it.)
2. **Valid probabilities.** Every `d[a] ∈ [0, 1]`, none `NaN`.
3. **Normalized.** `Σ d ≈ 1` — a genuine probability distribution, not un-normalized
   counts.
4. **Tag consistency.** `mixed ∈ tags` iff mixedness `1 − max(d) ≥ 0.1`, mutually
   exclusive with `near_deterministic`. The tag that routes a spot into the "mixed"
   training set must actually describe a mixed equilibrium.

The check is a pure function over `LabeledSpot`s (`pokereval.synth.audit.audit_spots`) —
no OpenSpiel — so it is fast, unit-tested in isolation, and could gate any externally
supplied label file, not just this generator's.

## Result (`make synth-audit`, credential-free)

Committed to [`docs/assets/synth-audit.json`](assets/synth-audit.json) (2000 CFR
iterations):

| Variant | Decision nodes | Valid | Labels sum to 1 (worst error) | Illegal-action mass |
|---|---:|---:|---:|---:|
| Kuhn  | 12  | 12/12 ✅ | 1.1e-16 | 0.0 |
| Leduc | 936 | 936/936 ✅ | 2.2e-16 | 0.0 |

The labels are exact equilibria: they normalize to within one floating-point ulp, and no
spot places any mass on an action the game does not allow.

## Coverage: what the flywheel is aiming at

The same pass characterizes the dataset the "mixed" failure-mode targeting relies on:

| Variant | `mixed` | `near_deterministic` | `facing_bet` | Mean mixedness |
|---|---:|---:|---:|---:|
| Kuhn  | 5   | 7   | 6   | 0.145 |
| Leduc | 366 | 570 | 624 | 0.134 |

Roughly **39% of Leduc's decision nodes are genuinely mixed** equilibria (mixedness
≥ 0.1) — the spots where Phase 1 predicts frontier models collapse to a pure action, and
exactly the population the flywheel over-samples. The mixedness histogram in the artifact
shows the tail: a handful of Leduc nodes mix almost 50/50 (mixedness up to 0.5), the
hardest randomization for a bandit-framed learner to represent. This is the same
mode-collapse story the Phase-2 result and [`leak-attribution.md`](leak-attribution.md)
tell, quantified here as a property of the *data* rather than the model.

## Reproduce

```bash
make synth-audit VARIANT=leduc        # human-readable audit (markdown)
make synth-audit VARIANT=kuhn
python -m pokereval.cli synth-audit --variant leduc --format json   # machine-readable
```

`synth-audit` exits non-zero on any invalid label, so it drops straight into a CI or data
pipeline as a gate. The pure-Python invariant checks and the committed-artifact guard run in
the offline test suite; the end-to-end generator audit runs under the OpenSpiel marker.
