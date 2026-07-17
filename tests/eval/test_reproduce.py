"""Tests for the credential-free headline-claims reproduction harness.

The ``ClaimResult`` pass/fail logic and the report renderer are pure-Python and
tested without OpenSpiel. The end-to-end check runs the **Kuhn** scope (the
smallest game — fast, tight CFR convergence) and asserts every quoted number
reproduces; the Leduc scope is exercised by ``make reproduce`` / the script but
kept out of the unit suite because its best-response pass is slow.
"""
from __future__ import annotations

import pytest

from pokereval.eval.reproduce import (
    ClaimResult,
    render_report,
    reproduce_all,
    reproduce_kuhn,
)

# --- pure-Python: ClaimResult / rendering (no OpenSpiel) ---------------------


def test_claim_ok_within_tolerance():
    r = ClaimResult("k", "claim", "q", actual=1.02, expected=1.0, tol=0.05)
    assert r.ok
    assert r.status == "PASS"


def test_claim_fails_outside_tolerance():
    r = ClaimResult("k", "claim", "q", actual=1.2, expected=1.0, tol=0.05)
    assert not r.ok
    assert r.status == "FAIL"


def test_claim_boundary_is_inclusive():
    # 1.5 − 1.0 == 0.5 exactly in binary float, so this probes the inclusive
    # boundary without tripping representation error.
    r = ClaimResult("k", "claim", "q", actual=1.5, expected=1.0, tol=0.5)
    assert r.ok  # abs diff == tol counts as reproduced


def test_render_report_flags_failures_and_counts():
    results = [
        ClaimResult("a", "claim a", "qa", 1.0, 1.0, 0.01),
        ClaimResult("b", "claim b", "qb", 2.0, 1.0, 0.01),
    ]
    text = render_report(results)
    assert "[PASS] claim a" in text
    assert "[FAIL] claim b" in text
    assert "1/2 claims reproduced." in text


def test_reproduce_all_rejects_unknown_scope():
    with pytest.raises(ValueError):
        reproduce_all(scope="omaha")


# --- end-to-end: Kuhn claims must all reproduce (needs OpenSpiel) -------------


@pytest.mark.openspiel
def test_kuhn_claims_all_reproduce():
    results = reproduce_kuhn(iterations=2000)
    assert results, "expected a non-empty claim set"
    failed = [r for r in results if not r.ok]
    assert not failed, "claims drifted: " + "; ".join(
        f"{r.key} actual={r.actual:.4f} expected={r.expected:.4f}(±{r.tol:g})"
        for r in failed
    )


@pytest.mark.openspiel
def test_kuhn_solver_validation_and_divergence_present():
    """The Kuhn scope must carry both the solver-validation claim (Nash ≈ 0) and
    the perfect-match-yet-exploitable divergence claim — the two load-bearing
    facts the README's methodology rests on."""
    by_key = {r.key: r for r in reproduce_kuhn(iterations=2000)}
    assert by_key["kuhn-nash-unexploitable"].actual < 0.01
    # A perfect (1.00) action-match that is still measurably exploitable.
    assert by_key["kuhn-perfect-match"].actual == pytest.approx(1.0, abs=0.005)
    assert by_key["kuhn-perfect-match-still-exploitable"].actual > 0.1
