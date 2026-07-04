# Head-to-Head Duplicate Evaluation for Self-Play

Self-play reports one headline number — **exploitability vs CFR**, the chips a
worst-case best-responder extracts (0 = Nash). That is the right measure of *how
far from unexploitable* a policy is, and it is the metric the Phase 2/3 tables
use. But it is an **external yardstick**: it is not the objective self-play
actually optimizes. Self-play maximizes chips won against the *current opponent*
— a frozen snapshot of a former self. Its native progress signal is therefore a
head-to-head one:

> **Does the learner beat its former self?**

`src/pokereval/rl/selfplay/head2head.py` measures exactly that, and
`selfplay_train` records it as a curve (`h2h_curve`) at the same cadence as the
exploitability curve. The two are complementary: exploitability says whether the
policy is approaching Nash; the head-to-head says whether *training is making
progress at all* against the opponents it faces. A healthy self-play run improves
on both axes; a run that beats its former self while exploitability stalls is the
diagnostic signature of chasing a moving target rather than converging.

## Why duplicate (seat-swap) scoring

A naive head-to-head estimate over a handful of hands is swamped by **card luck**:
one side is simply dealt better cards. The poker/bridge fix is a *duplicate table*
— replay each deal with the two policies **swapped between seats** and the *same*
dealt cards, then score a policy by its net over the pair. The deal's intrinsic
luck cancels (antithetic variates), so the estimator isolates decision quality
and needs far fewer hands for a given precision.

The cancellation is **exact** for deterministic play: two identical policies net
precisely zero per deal — each wins one seat orientation and loses the mirror —
so the estimator is unbiased with near-zero variance for small edges. This is the
same variance-reduction principle behind **AIVAT** (Burch et al., *"AIVAT: A New
Variance Reduction Technique for Agent Evaluation in Imperfect Information
Games,"* AAAI 2018) and the duplicate-match evaluation used to certify Libratus
and Pluribus against human professionals (Brown & Sandholm, *Science* 2019).

```python
# for each deal d (same cards both times):
#   r0 = play_hand(d, A@seat0, B@seat1) -> A's chips
#   r1 = play_hand(d, A@seat1, B@seat0) -> A's chips   (seats swapped)
#   net += r0 + r1
# A's edge = net / (2 * n_deals)   chips/hand,  > 0  <=>  A beats B
```

Everything here is **credential-free and solver-free**: the game engine alone
scores the match. The CFR solver is consulted only by the *separate*
exploitability eval, never here.

## What it shows offline vs. live

Offline the mock `FakeBackend` is a fixed heuristic, so the learner and its step-0
snapshot are the *same* policy and every head-to-head nets exactly zero — the
offline path proves the wiring (cadence, duplicate cancellation, JSON payload),
not a learning result, exactly as with the exploitability curve. This exact-zero
invariant is what the tests assert, which makes it a strong correctness check: any
seat-handling or scoring bug would break the cancellation and show up immediately.

On a funded `--live` run, `h2h_curve` becomes the self-play "did I beat my former
self?" trajectory with no extra work, rendered alongside the exploitability-vs-CFR
curve — one funded run then answers both *"is the learner improving against its
opponents?"* and *"is it becoming less exploitable?"* at once.

## Reproduce

The head-to-head curve rides along in the standard self-play JSON payload:

```bash
make selfplay-smoke        # offline, no API keys → payload includes "h2h_curve"
# each point: {"step": <0-indexed step>, "chips_per_hand": <learner edge vs base>}
```

Correctness invariants (all offline, no account):

```bash
python -m pytest tests/rl/test_selfplay_head2head.py -q
```

- identical policies net **exactly zero** (duplicate cancellation),
- `h2h(A, B) == -h2h(B, A)` on the same deals (antisymmetry),
- a fold-to-every-bet policy **loses** to an always-raise policy (direction),
- deterministic under a fixed seed.
