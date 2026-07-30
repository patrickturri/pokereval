"""Tests for the offline before/after artifact (scripts/demo.py's engine).

`render_before_after` works on plain dicts, so most tests need no OpenSpiel. The
full-build test that runs CFR is `openspiel`-marked.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pokereval.demo.artifact import (
    _fmt_dist,
    render_before_after,
    build_offline_artifact,
    build_payload,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# A minimal, hand-built stand-in for FindingAnalysis.to_dict() / RecordedRun.to_dict().
_ANALYSIS = {
    "variant": "leduc",
    "n_info_states": 288,
    "collapsed_exploitability": 1.75,
    "nash_exploitability": 0.0,
    "spots": [
        {
            "info_key": "[Private: 4][Round 2][Pot: 22][Public: 0]",
            "hero": "K",
            "board": "J",
            "pot": 22,
            "round_num": 2,
            "legal_actions": ["call", "raise", "fold"],
            "nash_probs": {"raise": 0.6, "call": 0.4},
            "collapsed_action": "call",
            "nash_prob_of_collapsed": 0.4,
            "nash_mass_missed": 0.6,
            "mixedness": 0.4,
            "tags": ["mixed"],
        },
        {
            "info_key": "[Private: 2][Round 1][Pot: 2]",
            "hero": "Q",
            "board": "",
            "pot": 2,
            "round_num": 1,
            "legal_actions": ["call", "raise"],
            "nash_probs": {"call": 0.67, "raise": 0.33},
            "collapsed_action": "call",
            "nash_prob_of_collapsed": 0.67,
            "nash_mass_missed": 0.33,
            "mixedness": 0.33,
            "tags": ["mixed"],
        },
    ],
}
_RUN = {
    "model": "Qwen/Qwen3.5-4B",
    "reward_mode": "kl_nash",
    "run_file": "rl-leduc-kl-lr1e4.json",
    "base": {
        "exploitability": 1.0458,
        "mixed_exploitability": 1.4041,
        "mean_nash_prob": 0.3819,
        "exact_match": 0.3904,
        "n": 187,
    },
    "rlvr": {
        "exploitability": 1.75,
        "mixed_exploitability": 1.5569,
        "mean_nash_prob": 0.5745,
        "exact_match": 0.6096,
        "n": 187,
    },
}


def test_fmt_dist_orders_by_probability_descending():
    assert _fmt_dist({"call": 0.4, "raise": 0.6}) == "raise=60%, call=40%"


def test_render_reports_the_worse_exploitability():
    md = render_before_after(_ANALYSIS, _RUN)
    # The headline: greedy exploitability rose from base to RLVR.
    assert "1.046" in md and "1.750" in md
    assert "⬇ worse" in md  # exploitability is flagged as a regression
    assert "⬆" in md  # the proxy metrics improved
    # Live-recomputed collapsed exploitability appears.
    assert "1.750" in md
    assert "288 Leduc info states" in md


def test_render_breaks_down_the_collapsed_decisions():
    md = render_before_after(_ANALYSIS, _RUN, n_spots=6)
    # Both spots and their discarded equilibrium mass are shown.
    assert "board J" in md and "pre-flop" in md
    assert "raise=60%, call=40%" in md
    assert "RLVR commits (after): `call`" in md
    assert "60%" in md  # nash_mass_missed for spot 1


def test_render_respects_n_spots_cap():
    one = render_before_after(_ANALYSIS, _RUN, n_spots=1)
    assert "### Spot 1" in one
    assert "### Spot 2" not in one


def test_render_tolerates_a_run_missing_mixed_exploitability():
    run = {**_RUN, "base": dict(_RUN["base"]), "rlvr": dict(_RUN["rlvr"])}
    del run["base"]["mixed_exploitability"]
    del run["rlvr"]["mixed_exploitability"]
    md = render_before_after(_ANALYSIS, run)
    assert "Mixed exploitability" not in md
    assert "Greedy exploitability" in md  # the present rows still render


def test_payload_encodes_the_metric_divergence():
    """The JSON twin of the write-up: proxy metrics improve, the objective regresses."""
    payload = build_payload(_ANALYSIS, _RUN)
    # Proxy metrics (higher is better) improved base→after.
    assert payload["deltas"]["exact_match"]["improved"] is True
    assert payload["deltas"]["exact_match"]["better"] == "up"
    assert payload["deltas"]["mean_nash_prob"]["improved"] is True
    # Objective (exploitability — lower is better) got worse: it went UP.
    ex = payload["deltas"]["exploitability"]
    assert ex["better"] == "down"
    assert ex["delta"] > 0  # 1.046 → 1.75
    assert ex["improved"] is False
    # The headline block asserts the divergence as checkable data.
    assert payload["headline"]["proxy_improved"] is True
    assert payload["headline"]["objective_regressed"] is True


def test_payload_carries_finding_run_and_spots():
    payload = build_payload(_ANALYSIS, _RUN, n_spots=1)
    assert payload["variant"] == "leduc"
    assert payload["finding"]["collapsed_exploitability"] == 1.75
    assert payload["finding"]["n_info_states"] == 288
    assert payload["recorded_run"]["reward_mode"] == "kl_nash"
    assert payload["recorded_run"]["base"]["exact_match"] == pytest.approx(0.3904)
    # n_spots caps the per-decision breakdown.
    assert len(payload["spots"]) == 1
    assert payload["spots"][0]["collapsed_action"] == "call"


def test_payload_is_json_serialisable():
    # A program consuming the artifact must be able to round-trip it.
    payload = build_payload(_ANALYSIS, _RUN)
    assert json.loads(json.dumps(payload)) == payload


def test_payload_tolerates_missing_metrics():
    run = {**_RUN, "base": dict(_RUN["base"]), "rlvr": dict(_RUN["rlvr"])}
    del run["base"]["mixed_exploitability"]
    del run["rlvr"]["mixed_exploitability"]
    payload = build_payload(_ANALYSIS, run)
    # The dropped metric simply doesn't appear; present ones still do.
    assert "mixed_exploitability" not in payload["deltas"]
    assert "exploitability" in payload["deltas"]
    # The headline still holds off the remaining objective metric.
    assert payload["headline"]["objective_regressed"] is True


def test_payload_unchanged_metric_reports_none_improved():
    run = {**_RUN, "base": dict(_RUN["base"]), "rlvr": dict(_RUN["rlvr"])}
    run["rlvr"]["exact_match"] = run["base"]["exact_match"]  # no change
    payload = build_payload(_ANALYSIS, run)
    assert payload["deltas"]["exact_match"]["delta"] == 0
    assert payload["deltas"]["exact_match"]["improved"] is None
    # An unchanged proxy metric breaks the "every proxy improved" claim.
    assert payload["headline"]["proxy_improved"] is False


@pytest.mark.openspiel
def test_build_offline_artifact_reproduces_the_collapse():
    md = build_offline_artifact(variant="leduc", iterations=300, n_spots=4)
    assert "# PokerEval" in md
    # The collapsed policy's greedy exploitability reproduces the recorded ~1.75.
    assert "collapsed policy's **greedy exploitability**" in md
    assert "### Spot 1" in md


@pytest.mark.openspiel
def test_script_writes_artifact_offline(tmp_path):
    """End-to-end: the script runs offline (no Tinker) and saves Markdown."""
    out = tmp_path / "demo.md"
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "demo.py"),
         "--iterations", "300", "--n-spots", "3", "--out", str(out)],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    text = out.read_text()
    assert "before vs after" in text
    assert "### Spot 1" in text


@pytest.mark.openspiel
def test_script_writes_json_artifact_offline(tmp_path):
    """End-to-end: `--format json` runs offline and saves a valid, structured payload."""
    out = tmp_path / "demo.json"
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "scripts" / "demo.py"),
         "--format", "json", "--iterations", "300", "--n-spots", "3",
         "--out", str(out)],
        capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out.read_text())
    assert payload["variant"] == "leduc"
    assert payload["finding"]["nash_exploitability"] == 0.0
    assert payload["headline"]["objective_regressed"] is True
    assert len(payload["spots"]) <= 3
