"""Credential-free reproduction harness for PokerEval's headline claims.

Every number in the README's headline finding and its two "methodology"
call-outs (*action-match vs. exploitability*, *leak attribution*) is computed
from the CFR solver — no model, no API keys, no Tinker account. That makes them
all **live-reproducible**, but a reader still has to take the prose on faith and
re-derive each figure by hand from a different sub-command.

This module closes that loop: it recomputes each quoted number from the solver
and checks it against the value the README asserts, within a tolerance. One
command (``make reproduce`` → ``scripts/reproduce.py``) then answers the question
a skeptical portfolio reviewer actually asks — *are these numbers real, and do
they still hold?* — with a PASS/FAIL table and a non-zero exit on any drift.

The claims deliberately rest on **exact, deterministic** quantities:
``exploitability_of_distribution`` / ``exploitability_of_choices`` compute an
analytic best response against a *given* strategy — there is no Monte-Carlo
sampling here (that lives only in the LLM/tabular policy-sampling path), so the
figures are reproducible run-to-run and this harness doubles as a regression
guard on the solver and the two methodology panels.

Claims are grouped by variant. Kuhn is fast (a tiny tree, tight CFR convergence)
and carries the solver-validation and leak-attribution claims; Leduc is larger
and carries the "action-match up, exploitability worse" divergence claims that
mirror the live Phase-2 finding.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClaimResult:
    """One README assertion, recomputed and checked against its quoted value.

    ``actual`` is computed live from the solver; ``expected`` is the number the
    README prints; the claim holds when they agree within ``tol``.
    """

    key: str          # stable identifier for the claim
    claim: str        # the assertion, in the README's own terms
    quantity: str     # short label of what was measured
    actual: float
    expected: float
    tol: float

    @property
    def ok(self) -> bool:
        return abs(self.actual - self.expected) <= self.tol

    @property
    def status(self) -> str:
        return "PASS" if self.ok else "FAIL"


def _panel_by_name(variant: str, iterations: int) -> dict:
    """Run the action-match-vs-exploitability panel, keyed by policy name."""
    from .metric_divergence import evaluate_panel

    return {r.name: r for r in evaluate_panel(variant, iterations=iterations)}


def reproduce_kuhn(iterations: int = 2000) -> list[ClaimResult]:
    """Recompute the Kuhn claims: solver validation + the leak-attribution story."""
    from .leak_attribution import attribute_leaks
    from .metric_divergence import _normalize_int_keys, _point_mass, argmax_by_key
    from ..solver.nash import nash_probs_by_key

    panel = _panel_by_name("kuhn", iterations)
    nash_mixed, nash_greedy = panel["nash_mixed"], panel["nash_greedy"]

    results: list[ClaimResult] = [
        ClaimResult(
            "kuhn-nash-unexploitable",
            "The solved Kuhn Nash mix is (near) unexploitable — the solver is correct",
            "nash_mixed exploitability",
            nash_mixed.mixed_exploitability, 0.0, 0.01,
        ),
        ClaimResult(
            "kuhn-perfect-match",
            "Argmax-collapsing the Nash policy earns a perfect action-match (1.00)",
            "nash_greedy action-match",
            nash_greedy.action_match, 1.0, 0.005,
        ),
        ClaimResult(
            "kuhn-perfect-match-still-exploitable",
            "...yet that perfect-scoring policy is 0.167 exploitable (a leaky PokerBench win)",
            "nash_greedy exploitability",
            nash_greedy.mixed_exploitability, 0.1667, 0.01,
        ),
    ]

    # Leak attribution over the collapsed (argmax) Kuhn policy — an independent
    # code path that must land on the same 0.167 baseline, then decompose it.
    nash = _normalize_int_keys(nash_probs_by_key("kuhn", iterations))
    collapsed = _point_mass(argmax_by_key(nash))
    report = attribute_leaks(
        "kuhn", collapsed, nash=nash, iterations=iterations, cumulative_top=8
    )
    baseline = report.baseline_exploitability
    nash_floor = report.nash_exploitability
    gap = baseline - nash_floor

    def _expl_after(n: int) -> float:
        """Exploitability after repairing the ranked top-``n`` leaking nodes."""
        after = baseline
        for count, expl in report.cumulative:
            if count <= n:
                after = expl
        return after

    closed_top3 = (baseline - _expl_after(3)) / gap if gap else 0.0
    full_repair = report.cumulative[-1][1] if report.cumulative else baseline

    results += [
        ClaimResult(
            "kuhn-leak-baseline",
            "Leak attribution rebuilds the same 0.167 exploitability from the solver",
            "leak-attribution baseline exploitability",
            baseline, 0.1667, 0.01,
        ),
        ClaimResult(
            "kuhn-leak-top3",
            "Repairing the top-3 leaking nodes closes ~77% of the exploitability gap",
            "fraction of the gap closed by the top-3 repairs",
            closed_top3, 0.77, 0.06,
        ),
        ClaimResult(
            "kuhn-leak-full",
            "Repairing every deviating node recovers Nash exactly",
            "exploitability after full repair (vs. Nash floor)",
            full_repair, nash_floor, 1e-4,
        ),
    ]
    return results


def reproduce_leduc(iterations: int = 2000) -> list[ClaimResult]:
    """Recompute the Leduc divergence claims that mirror the live Phase-2 finding."""
    panel = _panel_by_name("leduc", iterations)
    nash_mixed, nash_greedy, uniform = (
        panel["nash_mixed"], panel["nash_greedy"], panel["uniform"],
    )
    ratio = (
        nash_greedy.mixed_exploitability / nash_mixed.mixed_exploitability
        if nash_mixed.mixed_exploitability else 0.0
    )
    return [
        ClaimResult(
            "leduc-match-nash-mix",
            "The Nash mix action-matches ~0.87 (it does not always pick the modal action)",
            "nash_mixed action-match",
            nash_mixed.action_match, 0.866, 0.02,
        ),
        ClaimResult(
            "leduc-match-collapse",
            "Sharpening onto the argmax drives action-match up to a perfect 1.00",
            "nash_greedy action-match",
            nash_greedy.action_match, 1.0, 0.005,
        ),
        ClaimResult(
            "leduc-expl-nash-mix",
            "The Nash mix's exploitability is ~0.94 chips/hand",
            "nash_mixed exploitability",
            nash_mixed.mixed_exploitability, 0.9406, 0.03,
        ),
        ClaimResult(
            "leduc-expl-collapse",
            "...while the collapse *worsens* exploitability to ~1.94 (the two metrics diverge)",
            "nash_greedy exploitability",
            nash_greedy.mixed_exploitability, 1.9417, 0.03,
        ),
        ClaimResult(
            "leduc-collapse-2x",
            "The perfect-action-match collapsed policy is ~2x as exploitable as the Nash mix",
            "nash_greedy / nash_mixed exploitability ratio",
            ratio, 2.0, 0.2,
        ),
        ClaimResult(
            "leduc-uniform-baseline",
            "Uniform-random Leduc (self-play's starting point) is ~2.37 exploitable",
            "uniform exploitability",
            uniform.mixed_exploitability, 2.3736, 0.05,
        ),
    ]


def reproduce_all(scope: str = "all", iterations: int = 2000) -> list[ClaimResult]:
    """Recompute the claims for ``scope`` in {``kuhn``, ``leduc``, ``all``}."""
    results: list[ClaimResult] = []
    if scope in ("kuhn", "all"):
        results += reproduce_kuhn(iterations)
    if scope in ("leduc", "all"):
        results += reproduce_leduc(iterations)
    if not results:
        raise ValueError(f"unknown scope {scope!r} (expected: kuhn, leduc, all)")
    return results


def render_report(results: list[ClaimResult]) -> str:
    """Render the checked claims as a plain-text PASS/FAIL report."""
    lines = ["PokerEval — reproducing the headline claims (credential-free)\n"]
    for r in results:
        lines.append(f"[{r.status}] {r.claim}")
        lines.append(
            f"        {r.quantity}: actual={r.actual:.4f} "
            f"expected={r.expected:.4f} (±{r.tol:g})"
        )
    n_pass = sum(1 for r in results if r.ok)
    lines.append("")
    lines.append(f"{n_pass}/{len(results)} claims reproduced.")
    return "\n".join(lines)
