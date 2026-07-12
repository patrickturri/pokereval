"""Unit tests for the synthetic-data audit (pure Python, no OpenSpiel)."""

import math

import pytest

from pokereval.interface.types import Action, GameVariant, State
from pokereval.synth.audit import audit_spots, render_markdown
from pokereval.synth.labeling import classify_distribution
from pokereval.synth.types import LabeledSpot


def _spot(probs, legal=None, tags=None, key="k"):
    """Build a LabeledSpot with a given label; legal defaults to the label's keys."""
    if legal is None:
        legal = list(probs.keys())
    return LabeledSpot(
        state=State(
            variant=GameVariant.LEDUC,
            hero_cards=[key],
            pot=0.0,
            legal_actions=[Action(a) for a in legal],
            info_state_key=key,
        ),
        nash_action_probs=probs,
        tags=(tags if tags is not None else []),
    )


def _tagged(probs, facing_bet=False, **kw):
    """Build a spot whose tags come from the real classifier (self-consistent)."""
    tags = classify_distribution(probs, facing_bet)
    if facing_bet:
        # classify_distribution appends facing_bet; keep it but it is not audited.
        pass
    return _spot(probs, tags=tags, **kw)


def test_empty_input_is_valid_and_zeroed():
    audit = audit_spots([])
    assert audit.ok
    assert audit.n_spots == 0
    assert audit.max_prob_sum_error == 0.0
    assert audit.tag_counts == {}


def test_valid_pure_and_mixed_spots_pass():
    spots = [
        _tagged({"fold": 0.0, "call": 1.0}),          # near_deterministic
        _tagged({"check": 0.5, "bet": 0.5}),          # mixed
        _tagged({"fold": 1 / 3, "call": 2 / 3}),      # mixed
    ]
    audit = audit_spots(spots, variant="leduc")
    assert audit.ok
    assert audit.n_valid == 3
    assert audit.n_invalid == 0
    assert audit.tag_counts["mixed"] == 2
    assert audit.tag_counts["near_deterministic"] == 1
    assert audit.max_prob_sum_error < 1e-9


def test_probabilities_not_summing_to_one_flagged():
    spots = [_tagged({"fold": 0.3, "call": 0.3})]  # sums to 0.6
    audit = audit_spots(spots)
    assert not audit.ok
    assert audit.n_invalid == 1
    kinds = {i.kind for i in audit.issues}
    assert "prob_sum" in kinds
    assert audit.max_prob_sum_error == pytest.approx(0.4)


def test_mass_on_illegal_action_flagged():
    # 'raise' carries mass but is not a legal action at this state.
    spot = _spot({"call": 0.5, "raise": 0.5}, legal=["call", "fold"])
    audit = audit_spots([spot])
    assert not audit.ok
    kinds = {i.kind for i in audit.issues}
    assert "illegal_action_mass" in kinds
    assert audit.illegal_action_mass == pytest.approx(0.5)


def test_out_of_range_probability_flagged():
    spot = _spot({"call": 1.5, "fold": -0.5})
    audit = audit_spots([spot])
    assert not audit.ok
    assert any(i.kind == "prob_out_of_range" for i in audit.issues)


def test_nan_probability_flagged():
    spot = _spot({"call": math.nan, "fold": 1.0})
    audit = audit_spots([spot])
    assert not audit.ok
    assert any(i.kind == "nan_probability" for i in audit.issues)


def test_empty_distribution_flagged():
    spot = _spot({}, legal=["call", "fold"])
    audit = audit_spots([spot])
    assert not audit.ok
    assert any(i.kind == "empty_distribution" for i in audit.issues)


def test_tag_inconsistency_flagged():
    # A genuinely mixed distribution mislabeled as near_deterministic.
    spot = _spot({"check": 0.5, "bet": 0.5}, tags=["near_deterministic"])
    audit = audit_spots([spot])
    assert not audit.ok
    assert any(i.kind == "tag_inconsistent" for i in audit.issues)


def test_both_tags_present_flagged():
    spot = _spot({"check": 0.5, "bet": 0.5}, tags=["mixed", "near_deterministic"])
    audit = audit_spots([spot])
    assert not audit.ok
    assert any("both" in i.detail for i in audit.issues)


def test_mixedness_stats_and_histogram():
    spots = [
        _tagged({"fold": 0.0, "call": 1.0}),      # mixedness 0.0 -> [0.0,0.1)
        _tagged({"check": 0.5, "bet": 0.5}),      # mixedness 0.5 -> [0.5,1.0)
    ]
    audit = audit_spots(spots)
    assert audit.mixedness_min == pytest.approx(0.0)
    assert audit.mixedness_max == pytest.approx(0.5)
    assert audit.mixedness_mean == pytest.approx(0.25)
    assert audit.mixedness_histogram["[0.0,0.1)"] == 1
    assert audit.mixedness_histogram["[0.5,1.0)"] == 1


@pytest.mark.parametrize("minor", [0.02, 0.09, 0.1, 0.11, 0.25, 0.5])
def test_audit_agrees_with_classifier(minor):
    # Whatever the classifier decides for a distribution, the audit must accept —
    # they share one mixedness definition, so a self-consistently tagged spot is
    # always valid, right across the threshold (float boundary included).
    probs = {"call": 1.0 - minor, "fold": minor}
    spot = _tagged(probs)
    assert audit_spots([spot]).ok
    # And the opposite tag is always rejected.
    other = "near_deterministic" if "mixed" in spot.tags else "mixed"
    assert not audit_spots([_spot(probs, tags=[other])]).ok


def test_render_markdown_reports_status():
    passing = audit_spots([_tagged({"check": 0.5, "bet": 0.5})], variant="leduc")
    md = render_markdown(passing)
    assert "✅ PASS" in md
    assert "leduc" in md

    failing = audit_spots([_spot({"fold": 0.3, "call": 0.3})])
    md2 = render_markdown(failing)
    assert "❌ FAIL" in md2
    assert "prob_sum" in md2


def test_invalid_spot_counted_once_despite_multiple_issues():
    # A single spot that both fails the sum check and carries a bad tag.
    spot = _spot({"call": 0.2}, tags=["near_deterministic", "mixed"])
    audit = audit_spots([spot])
    assert audit.n_invalid == 1
    assert len(audit.issues) >= 2


def test_committed_artifact_is_present_and_clean():
    """The checked-in audit artifact records a clean pass for both variants.

    Guards against committing a stale or broken `docs/assets/synth-audit.json`
    (e.g. after a label-generation change) — the shipped data-quality claim must
    stay true. Pure JSON check; no OpenSpiel needed.
    """
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    artifact = json.loads((root / "docs/assets/synth-audit.json").read_text())
    for variant in ("kuhn", "leduc"):
        rec = artifact[variant]
        assert rec["n_spots"] > 0
        assert rec["n_invalid"] == 0
        assert rec["n_valid"] == rec["n_spots"]
        assert rec["issues"] == []
        assert rec["illegal_action_mass"] == 0.0
        assert rec["max_prob_sum_error"] < 1e-6
        assert rec["tag_counts"]["mixed"] > 0


@pytest.mark.openspiel
@pytest.mark.parametrize("variant", ["kuhn", "leduc"])
def test_generated_spots_pass_audit(variant):
    """The real generator's labels satisfy every invariant the RLVR loop assumes."""
    pytest.importorskip("pyspiel")
    from pokereval.synth.audit import build_and_audit

    audit = build_and_audit(variant, iterations=500)
    assert audit.n_spots > 0
    assert audit.ok, [i.model_dump() for i in audit.issues[:5]]
    # Labels are exact equilibria: they sum to one to floating-point precision.
    assert audit.max_prob_sum_error < 1e-6
    assert audit.illegal_action_mass == 0.0
    # Both games contain genuinely mixed decision nodes (the flywheel's target).
    assert audit.tag_counts.get("mixed", 0) > 0
