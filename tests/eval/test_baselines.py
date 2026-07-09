"""Naive-baseline exploitability ladder.

The pure-selection tests (choose_by_preference / naive_choices / uniform /
rendering / verdict) carry no OpenSpiel dependency and always run. The ladder and
CLI tests need pyspiel and are gated, like tests/eval/test_metric_divergence.py.
"""
import pytest

from pokereval.eval.baselines import (
    NAIVE_POLICIES,
    LadderRow,
    choose_by_preference,
    naive_choices,
    uniform_distribution,
    render_ladder_markdown,
    verdict,
)


# --- pure selection (no OpenSpiel) -------------------------------------------

def test_choose_by_preference_picks_first_legal():
    os_legal = {"fold": 0, "call": 1, "raise": 2}
    # calling_station preference: never fold, never raise -> call.
    assert choose_by_preference(os_legal, ("call", "check", "bet", "raise", "fold")) == 1
    # maniac preference: aggressive -> raise.
    assert choose_by_preference(os_legal, ("raise", "bet", "call", "check", "fold")) == 2
    # always_fold preference -> fold.
    assert choose_by_preference(os_legal, ("fold", "check", "call", "bet", "raise")) == 0


def test_choose_by_preference_open_node_has_no_fold():
    # An unopened node exposes only check/bet — always_fold must check (can't fold),
    # calling_station must check, maniac must bet.
    os_legal = {"check": 5, "bet": 6}
    assert choose_by_preference(os_legal, NAIVE_POLICIES["always_fold"][1]) == 5
    assert choose_by_preference(os_legal, NAIVE_POLICIES["calling_station"][1]) == 5
    assert choose_by_preference(os_legal, NAIVE_POLICIES["maniac"][1]) == 6


def test_choose_by_preference_falls_back_to_first_legal():
    # None of the preferred actions is present -> first legal id, not a crash.
    os_legal = {"bet": 9}
    assert choose_by_preference(os_legal, ("fold", "call")) == 9


def test_calling_station_never_folds_or_raises():
    pref = NAIVE_POLICIES["calling_station"][1]
    # facing a bet (fold/call/raise legal) -> call, not fold or raise.
    assert choose_by_preference({"fold": 0, "call": 1, "raise": 2}, pref) == 1


def test_maniac_is_aggressive_everywhere():
    pref = NAIVE_POLICIES["maniac"][1]
    assert choose_by_preference({"fold": 0, "call": 1, "raise": 2}, pref) == 2  # raise
    assert choose_by_preference({"check": 3, "bet": 4}, pref) == 4              # bet


def test_naive_choices_maps_every_node():
    os_legal_by_key = {
        "a": {"fold": 0, "call": 1, "raise": 2},
        "b": {"check": 0, "bet": 1},
    }
    choices = naive_choices(os_legal_by_key, NAIVE_POLICIES["maniac"][1])
    assert choices == {"a": 2, "b": 1}


def test_uniform_distribution_is_uniform_over_legal():
    os_legal_by_key = {"a": {"fold": 0, "call": 1, "raise": 2}, "b": {"check": 7, "bet": 8}}
    dist = uniform_distribution(os_legal_by_key)
    assert dist["a"] == {0: 1 / 3, 1: 1 / 3, 2: 1 / 3}
    assert dist["b"] == {7: 0.5, 8: 0.5}


def test_render_ladder_markdown_has_header():
    rows = [LadderRow(name="nash_mixed", description="floor", exploitability=0.0, kind="reference")]
    md = render_ladder_markdown(rows)
    assert "| Policy |" in md
    assert "Exploitability" in md
    assert "`nash_mixed`" in md


def test_verdict_flags_collapsed_no_better_than_naive_baseline():
    # collapsed (1.75) is >= always_fold (1.75) and calling_station (1.05).
    rows = [
        LadderRow(name="nash_mixed", description="floor", exploitability=0.0, kind="reference"),
        LadderRow(name="calling_station", description="", exploitability=1.05, kind="naive"),
        LadderRow(name="always_fold", description="", exploitability=1.75, kind="naive"),
        LadderRow(name="nash_greedy", description="", exploitability=1.75, kind="reference"),
        LadderRow(name="uniform_random", description="", exploitability=2.37, kind="naive"),
        LadderRow(name="maniac", description="", exploitability=4.75, kind="naive"),
    ]
    text = verdict(rows)
    assert "no less exploitable" in text
    assert "calling_station" in text and "always_fold" in text
    # maniac (4.75) and uniform (2.37) are MORE exploitable, so they must not be listed.
    assert "maniac" not in text and "uniform_random" not in text


def test_verdict_reports_beating_all_baselines_when_collapsed_is_best():
    rows = [
        LadderRow(name="nash_mixed", description="", exploitability=0.001, kind="reference"),
        LadderRow(name="nash_greedy", description="", exploitability=0.167, kind="reference"),
        LadderRow(name="calling_station", description="", exploitability=0.333, kind="naive"),
        LadderRow(name="uniform_random", description="", exploitability=0.458, kind="naive"),
    ]
    text = verdict(rows)
    assert "beats every naive baseline" in text


# --- ladder (OpenSpiel-gated) ------------------------------------------------

pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from pokereval.eval.baselines import evaluate_ladder
from pokereval.cli import main


def _by_name(rows):
    return {r.name: r for r in rows}


def test_ladder_has_all_policies_and_is_sorted():
    rows = evaluate_ladder("kuhn", iterations=500)
    by = _by_name(rows)
    for name in ("always_fold", "calling_station", "maniac", "uniform_random",
                 "nash_greedy", "nash_mixed"):
        assert name in by, name
    # Sorted ascending by exploitability.
    xs = [r.exploitability for r in rows]
    assert xs == sorted(xs)


def test_ladder_nash_is_the_floor():
    rows = evaluate_ladder("kuhn", iterations=2000)
    by = _by_name(rows)
    nash = by["nash_mixed"]
    # The Nash mix is (near) zero and no other policy is below it.
    assert nash.exploitability < 0.05
    assert all(r.exploitability >= nash.exploitability - 1e-9 for r in rows)


def test_ladder_always_fold_is_maximally_exploitable_on_kuhn():
    # Folding every hand surrenders the pot each time -> the most exploitable
    # naive policy on Kuhn. (On Kuhn a best-responder extracts the full ante.)
    rows = evaluate_ladder("kuhn", iterations=2000)
    by = _by_name(rows)
    assert by["always_fold"].exploitability == pytest.approx(1.0, abs=1e-6)
    assert by["always_fold"].exploitability >= by["uniform_random"].exploitability


def test_ladder_collapsed_greedy_between_nash_and_uniform_on_kuhn():
    # On Kuhn the argmax collapse still beats the naive baselines (0.167), so it is
    # a genuinely different calibration than Leduc — worth showing both variants.
    rows = evaluate_ladder("kuhn", iterations=2000)
    by = _by_name(rows)
    greedy = by["nash_greedy"].exploitability
    assert by["nash_mixed"].exploitability < greedy < by["uniform_random"].exploitability


def test_ladder_is_deterministic():
    a = {r.name: round(r.exploitability, 6) for r in evaluate_ladder("kuhn", iterations=500)}
    b = {r.name: round(r.exploitability, 6) for r in evaluate_ladder("kuhn", iterations=500)}
    assert a == b


def test_cli_baseline_ladder_markdown(capsys):
    code = main(["baseline-ladder", "--variant", "kuhn", "--iterations", "500"])
    assert code == 0
    out = capsys.readouterr().out
    assert "| Policy |" in out
    assert "always_fold" in out


def test_cli_baseline_ladder_json(capsys):
    import json
    code = main(["baseline-ladder", "--variant", "kuhn",
                 "--iterations", "500", "--format", "json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, list)
    assert {"name", "exploitability", "kind", "description"} <= set(data[0].keys())
