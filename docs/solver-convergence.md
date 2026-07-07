# Solver convergence — CFR and CFR+ descend to Nash

[`solver-validation.md`](solver-validation.md) proves the solver lands on the
*right* answer: at 8000 iterations its Kuhn strategy matches the closed-form
equilibrium to ~0.001. That pins the **destination**. This note measures the
**journey** — exploitability as a function of iteration count — and turns two
otherwise-asserted claims into measured curves, credential-free and offline:

1. **CFR converges to Nash.** Vanilla CFR's average policy has exploitability
   bounded by `O(1/√T)` (Zinkevich et al., NeurIPS 2007), so it must decay
   toward the Nash floor of 0. The measured curve confirms it on both variants.
2. **CFR+ is materially faster.** [`nash.py`](../src/pokereval/solver/nash.py)
   claims CFR+ (Tammelin, 2014) reaches a given exploitability in "~5× fewer
   iterations." Here it is measured: **8× on Kuhn, 4× on Leduc** — bracketing
   the claim.

## The curves

![CFR vs CFR+ convergence on Kuhn](assets/cfr-convergence-kuhn.svg)
![CFR vs CFR+ convergence on Leduc](assets/cfr-convergence-leduc.svg)

Both axes are logarithmic. An `O(1/√T)` decay is a straight line of slope −½ on
a log-log plot; CFR (blue) tracks that envelope, while CFR+ (vermilion) descends
faster and lower.

### Measured exploitability vs. iterations

| iters | Kuhn CFR | Kuhn CFR+ | Leduc CFR | Leduc CFR+ |
|---:|---:|---:|---:|---:|
| 1   | 0.4583 | 0.4583 | 2.3736 | 2.3736 |
| 8   | 0.0905 | 0.0278 | 1.0448 | 0.8598 |
| 16  | 0.0505 | 0.0094 | 0.5981 | 0.2762 |
| 32  | 0.0240 | 0.0043 | 0.2926 | 0.0716 |
| 64  | 0.0144 | 0.0020 | 0.1554 | 0.0228 |
| 128 | 0.0065 | 0.0008 | 0.0769 | 0.0100 |
| 256 | 0.0039 | 0.0004 | 0.0441 | 0.0031 |
| 512 | 0.0018 | 0.0002 | 0.0203 | 0.0009 |

*(Deterministic; regenerate with `make cfr-convergence`. Committed to
[`docs/assets/cfr-convergence.json`](assets/cfr-convergence.json).)*

### Iterations to a target accuracy — the CFR+ speedup

| Variant | Target exploitability | CFR | CFR+ | **CFR+ speedup** |
|---|---:|---:|---:|---:|
| Kuhn  | ≤ 0.005 | 256 | 32 | **8.0×** |
| Leduc | ≤ 0.05  | 256 | 64 | **4.0×** |

CFR+ reaches Kuhn's near-Nash 0.005 in 32 iterations where vanilla CFR needs
256, and hits Leduc's 0.05 in 64 vs. 256. The measured 4–8× brackets the "~5×"
figure quoted in the solver docstring, and — because both methods return an
interchangeable averaged `TabularPolicy` — CFR+ is a free drop-in wherever a
Nash policy is consumed (eval, synth labels, the demo).

## Why this matters for the rest of the repo

The headline metric everywhere in PokerEval is **exploitability vs. CFR**. That
comparison is only as trustworthy as the CFR reference is *converged*: a solver
stopped too early is itself exploitable, and every downstream "distance to Nash"
number inherits that error as a floor. These curves quantify the reference's own
residual — at the 2000-iteration default the eval uses, Leduc CFR sits at
< 0.005 exploitability, two to three orders of magnitude below the policies it
measures (the collapsed RLVR policy's 1.75, the uniform baseline's 2.37). The
reference is effectively Nash on the scale that matters.

## Reproduce

```bash
make cfr-convergence      # ~15s, CPU, no API keys → JSON + two SVGs
python -m pytest tests/solver/test_cfr_convergence.py -q
```

[`tests/solver/test_cfr_convergence.py`](../tests/solver/test_cfr_convergence.py)
checks the pure-Python pieces (target lookup, speedup arithmetic, schedule
validation, SVG well-formedness) without OpenSpiel, then — behind the OpenSpiel
marker — asserts CFR exploitability decays toward zero (Kuhn below 0.01 by 256
iters) and CFR+ reaches the same accuracy in strictly fewer iterations on both
variants.

## References

- M. Zinkevich, M. Johanson, M. Bowling, C. Piccione, "Regret Minimization in
  Games with Incomplete Information," *NeurIPS*, 2007 — CFR and its `O(1/√T)`
  average-policy exploitability bound.
- O. Tammelin, "Solving Large Imperfect Information Games Using CFR+," *arXiv:
  1407.5042*, 2014 — regret-matching⁺ and linear averaging; the empirically
  faster method plotted here.
- M. Bowling, N. Burch, M. Johanson, O. Tammelin, "Heads-up limit hold'em poker
  is solved," *Science*, 2015 — CFR+ at the scale of a real poker game.
- H. W. Kuhn, "A Simplified Two-Person Poker," *Contributions to the Theory of
  Games*, 1950 — the closed-form equilibrium whose exploitability floor is 0.
