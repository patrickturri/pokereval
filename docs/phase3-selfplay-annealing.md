# Phase 3 — Annealing the self-play step size (credential-free)

[`docs/phase3-selfplay-offline.md`](phase3-selfplay-offline.md) showed the
tabular self-play loop drives Leduc mixed-exploitability from the uniform-random
~2.37 down to ~1.6 — below the collapsed Phase-2 RLVR policy's 1.75 — with no
solver oracle at training time. This note improves that result with a single,
theory-motivated change, still fully offline and credential-free.

## The problem: a flat step size makes the time-average drift

The loop is fictitious-self-play-flavored: the learner best-responds (by
REINFORCE) to a frozen snapshot of itself, and exploitability is reported on the
**time-average** policy, which is what fictitious play converges on. But
REINFORCE with a *fixed* step size is not a contraction — the single-iterate
policy does not settle; it keeps taking finite steps and oscillates around the
best-response cycle indefinitely. A uniform time-average over an iterate whose
variance never shrinks therefore keeps absorbing late, wide swings, and its
quality is **non-monotonic in training length**: it improves early, then drifts
back up as the accumulating oscillation pollutes the mean.

This is the classic setting for **stochastic approximation** (Robbins & Monro,
*A Stochastic Approximation Method*, Ann. Math. Statist., 1951). Convergence of
the averaged iterate wants a **diminishing** step size satisfying
`Σ aₜ = ∞` and `Σ aₜ² < ∞` — enough total motion to reach the solution, but
shrinking variance so the tail settles rather than wanders.

## The change: Robbins–Monro annealing

A one-line schedule on the existing loop — the per-step learning rate becomes

```
lrₜ = lr / (1 + lr_decay · t)
```

exposed as `RLConfig.lr_decay` (default `0.0` — a flat schedule, the exact prior
behaviour) and as `rl-selfplay --tabular --lr-decay`. Nothing else about the loop
changes: same chips-at-showdown reward, same deal-conditioned GRPO advantage,
same frozen-snapshot opponent, same time-average eval.

## Result

Leduc, `--preset real --tabular --iterations 1000`, seed 0 (`make
selfplay-tabular-annealed`, ~30 s on CPU, credential-free):

| Policy (Leduc, mixed-exploitability lens) | Exploitability vs CFR |
|---|---|
| Uniform random (the loop's starting point) | 2.25 |
| Tabular self-play, flat step size (`lr_decay=0`) | 1.61 |
| **Tabular self-play, annealed (`lr_decay=0.003`)** | **1.37** ⬇ |
| (for reference) collapsed Phase-2 RLVR policy | 1.75 |
| (for reference) Nash equilibrium | 0.0 |

Annealing cuts a further **~0.23** off the exploitability of the time-average
policy (1.61 → 1.37), deepening the margin below the collapsed RLVR policy's
1.75, at zero extra cost and with the default path byte-for-byte unchanged.

## Honesty / scope

- Still a **tabular** result on Leduc. It sharpens the self-play *loop*; it makes
  no claim about an LLM policy. The LLM run stays gated behind `--live`.
- Still **not** Nash. Annealing damps the averaging drift and lowers
  exploitability; it does not turn REINFORCE self-play into an equilibrium
  solver. CFR remains the way to *solve* the game — the defensible claim is
  directional, and now simply further in the right direction.
- `lr_decay=0.003` was chosen on seed 0 at the committed config; it is exposed as
  a knob rather than baked into the shipped preset precisely so the prior
  headline number (1.61) still stands unchanged for anyone who reproduces it.

## Reproduce

```bash
make selfplay-tabular            # flat schedule, ~1.61  (unchanged baseline)
make selfplay-tabular-annealed   # annealed schedule, ~1.37
# or directly:
python -m pokereval.cli rl-selfplay --variant leduc --preset real --tabular \
    --lr-decay 0.003 --iterations 1000
```

Covered offline by `tests/rl/test_selfplay_annealing.py`: the schedule helper,
the config regression guards (every shipped preset stays flat), and the
end-to-end wiring (a flat run is deterministic and unchanged; a positive decay
provably alters the trajectory) — no API keys, no Tinker account.
