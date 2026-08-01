"""CLI-level tests for `pokereval play` (auto / non-interactive modes)."""

import json

import pytest

from pokereval.cli import main


@pytest.mark.openspiel
def test_play_auto_nash_vs_nash_breaks_even(capsys):
    rc = main(["play", "--variant", "kuhn", "--opponent", "nash",
               "--auto", "nash", "--hands", "300", "--iterations", "300",
               "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out.split("\n", 1)[1])  # skip "Solving…" line
    assert payload["opponent"] == "nash" and payload["challenger"] == "nash"
    assert abs(payload["chips_per_hand"]) < 0.15  # ~0: unbeatable equilibrium


@pytest.mark.openspiel
def test_play_auto_aggressive_exploits_uniform(capsys):
    rc = main(["play", "--variant", "kuhn", "--opponent", "uniform",
               "--auto", "aggressive", "--hands", "300", "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["opponent"] == "uniform"
    assert payload["chips_per_hand"] > 0.2  # a bad opponent is exploitable


@pytest.mark.openspiel
def test_play_text_output_reports_exploitability_zero(capsys):
    rc = main(["play", "--variant", "kuhn", "--auto", "aggressive",
               "--hands", "300", "--iterations", "300"])
    assert rc == 0
    out = capsys.readouterr().out
    # An aggressive fixed strategy loses to Nash; the summary must say so and tie
    # it to exploitability 0.
    assert "exploitability 0" in out
