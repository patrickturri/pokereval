# PokerEval — Design Rationale & Literature Map

This document explains *why* PokerEval is built the way it is, and grounds each
design decision in the imperfect-information-games literature. It is the bridge
between the phase findings (what happened) and the code (how): read it to
understand where this project sits relative to the field, and which of its
choices are load-bearing versus incidental.

Every claim about a prior result below is cited; see [References](#references).
Nothing here depends on API keys or a Tinker account — it documents the offline,
credential-free core (OpenSpiel + CFR solver + mock backend).

## The one-paragraph thesis

Poker is the canonical **imperfect-information** benchmark: unlike chess or Go,
optimal play requires *randomization* — bluffing and calling at calibrated
frequencies — so a single deterministic "best move" per state does not exist
(Kuhn, 1950; Zinkevich et al., 2007). PokerEval asks whether frontier LLMs can
reason in such a game, and whether RL can make them *less exploitable* rather than
merely more confident. Phase 2 found a clean negative result — per-decision RLVR
against a Nash oracle collapses the policy onto a deterministic mode and *raises*
exploitability — and Phase 3 pursues the principled fix the literature prescribes:
**self-play over full hands, with mixing emerging from game outcomes** (Heinrich &
Silver, 2016; Brown & Sandholm, 2019).

## Component-by-component: design ↔ literature

### 1. The evaluation metric — exploitability, not action-match

**Decision.** The headline metric is whole-policy **exploitability** (chips/hand a
best-responder extracts; 0 = Nash), reported alongside per-decision action-match,
not instead of it.

**Why, from the literature.** Exploitability (a.k.a. distance-to-Nash, or NashConv)
is the standard rigorous measure of solution quality in two-player zero-sum
imperfect-information games — it is how "heads-up limit hold'em is solved" was
even *stated*: Cepheus is within 0.000986 big blinds/hand of un-exploitable
(Bowling et al., 2015). Action-match — "did the model pick the solver's single
best action?" — is the metric of the most-cited LLM poker benchmark, PokerBench
(Zhuang et al., 2025), but it is *blind to mixing*: a policy that always plays the
modal action scores a perfect action-match while being maximally exploitable at
every node the equilibrium randomizes. PokerEval's `metric-divergence` panel makes
this concrete with zero training spend (sharpening a Nash policy toward its argmax
drives action-match 0.87 → 1.00 *while* exploitability worsens 0.94 → 1.94). This
is not a criticism of PokerBench so much as a demonstration of *why one number is
not enough*: the two metrics can move in opposite directions, and only
exploitability tracks the property poker actually rewards.

**Where it lives.** `src/pokereval/rl/evaluate.py` reports both a *greedy* (argmax →
deterministic) and a *mixed* (sampled action-frequency) exploitability. The mixed
lens is the correct one for a mixing game; the greedy number is kept only to expose
the collapse.

### 2. The solver — CFR (and CFR+) as ground truth

**Decision.** Nash strategies and per-info-state action probabilities come from
**Counterfactual Regret Minimization** (via OpenSpiel), with an opt-in **CFR+**
variant for faster convergence.

**Why, from the literature.** CFR is the algorithm that made large
imperfect-information games tractable: it decomposes overall regret into
per-information-set *counterfactual* regret, minimizes each independently, and
converges to a Nash equilibrium in self-play (Zinkevich et al., 2007). CFR+
replaces regret-matching with regret-matching⁺ (non-negative regret flooring) and
uses linear averaging, converging an order of magnitude faster in practice; it is
the algorithm behind the solution of heads-up limit hold'em (Tammelin, 2014;
Bowling et al., 2015). PokerEval uses vanilla CFR as the default (simplest correct
baseline) and offers CFR+ as an opt-in when convergence speed matters
([`docs/solver-cfr-plus.md`](solver-cfr-plus.md)).

**Load-bearing detail.** *Every* number in this project rests on the solver being
correct, so it is validated against Kuhn poker's **closed-form** Nash equilibrium
(Kuhn, 1950): CFR reproduces the analytic 3:1 bluff-to-value ratio and the 1/3
indifference-calling frequency to ~0.001 at every information state
([`docs/solver-validation.md`](solver-validation.md)). A benchmark whose oracle is
unverified measures nothing; this closes that gap.

### 3. The RL method — GRPO-style group-relative advantages

**Decision.** Both the Phase-2 bandit and the Phase-3 self-play loop use
**group-relative** advantages (a group of samples, baseline = group mean, advantage
= standardized reward) rather than a learned value/critic network.

**Why, from the literature.** This is Group Relative Policy Optimization (GRPO),
introduced in DeepSeekMath (Shao et al., 2024): it drops PPO's critic entirely and
estimates the advantage from the *group* of sampled completions for the same
prompt, using their mean and standard deviation as the baseline. For short-horizon,
verifiable-reward tasks (a poker decision, a math answer) this is both cheaper and
lower-variance than fitting a critic. PokerEval reuses one `group_advantages`
normalizer across both phases (`src/pokereval/rl/advantage.py`), which is what lets
the self-play loop drop into the Phase-2 machinery unchanged.

**The Phase-3 twist — deal-conditioned groups.** In self-play the group is not "G
samples of one decision" but "**G full hands replayed from the *same* dealt
cards**." Conditioning the GRPO baseline on a fixed deal cancels the hand's
intrinsic card luck, so the advantage isolates *decision quality* rather than who
got dealt the pair. This is a variance-reduction move in the spirit of duplicate/
seat-swap scoring used throughout computer poker (Burch et al., 2018), applied at
the credit-assignment layer instead of the evaluation layer.

### 4. The Phase-2 negative result — why a bandit *must* collapse

**Decision.** Report the negative result prominently rather than bury it.

**Why it happens, precisely.** A single-step (bandit) framing optimizes each
decision *in isolation*, so its optimum is the per-state argmax — a deterministic
policy. But a Leduc/Kuhn equilibrium *requires mixing* (Kuhn, 1950). The two are
incompatible: no per-decision reward can be maximized by a mixed strategy unless
the model is exactly indifferent, which gradient methods do not preserve. PokerEval
demonstrates this holds for **two** reward designs from opposite ends — naive
Nash-probability (pure exploitation) *and* an entropy-regularized KL-to-Nash reward
whose theoretical optimum *is* the mixed equilibrium — and both collapse to the
identical deterministic policy. That the entropy-regularized reward also collapses
is the tell that the problem is **structural (the framing), not the reward**. This
is the same lesson NFSP encodes: naive RL best-response dynamics in
imperfect-information games *diverge* or cycle; you need an averaging/self-play
scheme to converge (Heinrich & Silver, 2016).

### 5. The Phase-3 fix — fictitious self-play with a frozen opponent

**Decision.** Self-play over full hands; reward = chips at showdown; opponent =
a **frozen snapshot** of the learner, refreshed every K steps; evaluate the
**time-average** policy.

**Why, from the literature.** This is Fictitious Self-Play / NFSP structure
(Heinrich & Silver, 2016; building on Brown, 1951's fictitious play): a learner
best-responds to a *frozen* average of past strategies, and it is the **average**
policy — not the latest best-response iterate — that converges toward Nash.
PokerEval's tabular result evaluates the time-average precisely for this reason:
the single-iterate policy is high-variance and need not improve monotonically,
exactly the instability NFSP's averaging is designed to tame. The "reward = chips at
showdown, no oracle" formulation, with the agent improving by playing copies of
itself, is how Pluribus reached superhuman six-player no-limit hold'em (Brown &
Sandholm, 2019) — the existence proof that outcome-driven self-play produces the
mixing that per-decision optimization cannot.

**The offline proof.** Because the mock backend cannot learn, the credential-free
result swaps the LLM for a small tabular softmax policy driven by the *identical*
loop, and shows Leduc exploitability falls from the uniform ~2.37 toward ~1.6 —
below the collapsed RLVR policy's 1.75 — *without ever consulting the solver during
training* ([`docs/phase3-selfplay-offline.md`](phase3-selfplay-offline.md)). This
isolates the claim that is actually defensible offline: the *formulation* reduces
exploitability, independent of the LLM substrate. The LLM training run itself
remains gated behind `--live` on a funded account.

## Scope & honesty (what the offline core does *not* claim)

- **Not "reaches Nash."** Self-play here drives exploitability *down*, not to 0.
  CFR remains the way to *solve* these games; the self-play claim is directional
  ("exploitability drops across refreshes"), matching the design spec and the
  NFSP framing (an *approximate* Nash).
- **Not an LLM learning result offline.** The mock backend is a fixed heuristic;
  offline runs prove the loop's *mechanics* (data shapes, refresh cadence, eval
  wiring), and the *reward-design* claim is carried by the tabular substrate. The
  LLM exploitability-reduction question needs the gated `--live` run.
- **Two-player zero-sum is where the guarantees live.** CFR's Nash convergence and
  exploitability's "0 = unbeatable" interpretation are theorems for 2p0s games.
  Pluribus's six-player result famously has *no* such guarantee yet works
  empirically (Brown & Sandholm, 2019) — a caveat worth stating if this ever
  extends past heads-up.

## Roadmap — cited directions

Concrete next steps, each with a literature anchor. Several are already in flight
as focused PRs; this section gives them a shared research home rather than
duplicating their implementation.

1. **Local Best Response (LBR) as a scalable exploitability lower bound.** Full
   best-response exploitability is exact on Kuhn/Leduc but does not scale to larger
   games. LBR gives a cheap, *lower-bound* exploitability by having a simple
   best-responder play against the policy directly (Lisý & Bowling, 2017) — it
   caught agents that looked strong under other metrics. Useful the moment a variant
   outgrows exhaustive best-response.
2. **AIVAT for low-variance agent evaluation.** When comparing two policies by
   head-to-head chips (rather than solver-exploitability), the dominant variance is
   card luck. AIVAT is a provably unbiased control-variate estimator that cut the
   standard deviation of a real man-machine match by 85% (≈44× fewer hands for the
   same conclusion) (Burch et al., 2018). This is the evaluation-time analogue of
   the deal-conditioning already used at training time.
3. **CFR/CFR+ convergence validation.** Empirically show exploitability descending
   to ~0 as CFR/CFR+ iterations grow, with CFR+ descending faster — turning the
   "the solver is correct" claim into a *curve*, not a single point (Tammelin, 2014;
   Bowling et al., 2015).
4. **Exact (analytic) mixed exploitability.** The mixed-exploitability metric is a
   Monte-Carlo estimate from sampled completions and so carries sampling bias;
   computing it analytically from the action distribution removes that noise floor
   and sharpens every before/after comparison.
5. **Beyond bandit-vs-self-play: the missing middle.** NFSP itself pairs an RL
   best-response network with a *supervised* average-strategy network (Heinrich &
   Silver, 2016). A faithful LLM analogue — distilling the running average of the
   learner's own play back into the policy — is the natural bridge between the
   collapsed bandit and full self-play, and the clearest path to *representing*
   mixing in an LLM rather than only rewarding it.

## References

- Brown, G. W. (1951). *Iterative solution of games by fictitious play.* Activity
  Analysis of Production and Allocation.
- Brown, N., & Sandholm, T. (2019). *Superhuman AI for multiplayer poker.* Science,
  365(6456), 885–890. https://doi.org/10.1126/science.aay2400
- Bowling, M., Burch, N., Johanson, M., & Tammelin, O. (2015). *Heads-up limit
  hold'em poker is solved.* Science, 347(6218), 145–149.
  https://doi.org/10.1126/science.1259433
- Burch, N., Schmid, M., Moravčík, M., Morrill, D., & Bowling, M. (2018). *AIVAT: A
  new variance reduction technique for agent evaluation in imperfect information
  games.* AAAI. https://arxiv.org/abs/1612.06915
- Heinrich, J., & Silver, D. (2016). *Deep reinforcement learning from self-play in
  imperfect-information games.* arXiv:1603.01121. https://arxiv.org/abs/1603.01121
- Kuhn, H. W. (1950). *A simplified two-person poker.* Contributions to the Theory
  of Games, Vol. 1, 97–103.
- Lisý, V., & Bowling, M. (2017). *Equilibrium approximation quality of current
  no-limit poker bots (Local Best Response).* arXiv:1612.07547.
  https://arxiv.org/abs/1612.07547
- Shao, Z., et al. (2024). *DeepSeekMath: Pushing the limits of mathematical
  reasoning in open language models* (introduces GRPO). arXiv:2402.03300.
  https://arxiv.org/abs/2402.03300
- Tammelin, O. (2014). *Solving large imperfect information games using CFR+.*
  arXiv:1407.5042. https://arxiv.org/abs/1407.5042
- Zhuang, R., et al. (2025). *PokerBench: Training large language models to become
  professional poker players.* AAAI. https://arxiv.org/abs/2501.08328
- Zinkevich, M., Johanson, M., Bowling, M., & Piccione, C. (2007). *Regret
  minimization in games with incomplete information* (introduces CFR). NeurIPS 20.
  https://papers.nips.cc/paper/3306-regret-minimization-in-games-with-incomplete-information
</content>
