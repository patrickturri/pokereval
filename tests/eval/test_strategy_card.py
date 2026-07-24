"""Kuhn textbook strategy card: the CFR equilibrium, read as poker.

Pure-string tests (parsing, annotation, mix detection) carry no OpenSpiel
dependency and always run. The card/textbook-check tests need pyspiel and are
gated, like tests/eval/test_metric_divergence.py.
"""
import pytest

# --- pure-string units (no OpenSpiel) ----------------------------------------

from pokereval.eval.strategy_card import (
    parse_kuhn_key,
    is_mixed,
    annotate_kuhn,
    CardRow,
    kuhn_textbook_checks,
    render_card_markdown,
    render_textbook_markdown,
    verdict,
)


def test_parse_kuhn_key_hand_and_situation():
    assert parse_kuhn_key("0") == ("Jack", "open (first to act)")
    assert parse_kuhn_key("1p") == ("Queen", "facing a check")
    assert parse_kuhn_key("2b") == ("King", "facing a bet")
    assert parse_kuhn_key("0pb") == ("Jack", "checked, now facing a bet")


def test_parse_kuhn_key_rejects_non_kuhn():
    with pytest.raises(ValueError):
        parse_kuhn_key("")
    with pytest.raises(ValueError):
        parse_kuhn_key("3")          # no such card
    with pytest.raises(ValueError):
        parse_kuhn_key("0bp")        # not a legal Kuhn history


def test_is_mixed_detects_two_supported_actions():
    assert is_mixed({"check": 0.67, "bet": 0.33}) is True
    assert is_mixed({"fold": 1.0, "call": 0.0}) is False
    # residual CFR mass below tolerance is not a mix
    assert is_mixed({"check": 0.999, "bet": 0.001}) is False


def test_annotate_kuhn_names_the_poker_meaning():
    assert "bluff the Jack" in annotate_kuhn("0p", {"check": 0.67, "bet": 0.33})
    assert "value-bet the King" in annotate_kuhn("2p", {"check": 0.0, "bet": 1.0})
    assert "bluff-catch the Queen" in annotate_kuhn("1b", {"fold": 0.67, "call": 0.33})
    assert "fold the Jack" in annotate_kuhn("0b", {"fold": 1.0, "call": 0.0})
    assert "value-call the King" in annotate_kuhn("2b", {"fold": 0.0, "call": 1.0})


def _row(info_key, nash, legal) -> CardRow:
    hand, situation = parse_kuhn_key(info_key)
    return CardRow(
        info_key=info_key, hand=hand, situation=situation, legal=legal,
        nash=nash, collapsed=max(nash, key=nash.get), mixed=is_mixed(nash),
        note=annotate_kuhn(info_key, nash),
    )


def _canonical_rows():
    """A hand-built card matching the closed-form Kuhn equilibrium."""
    third = 1.0 / 3.0
    return [
        _row("0", {"check": 0.8, "bet": 0.2}, ["check", "bet"]),
        _row("0p", {"check": 1 - third, "bet": third}, ["check", "bet"]),
        _row("0b", {"fold": 1.0, "call": 0.0}, ["fold", "call"]),
        _row("1", {"check": 1.0, "bet": 0.0}, ["check", "bet"]),
        _row("1b", {"fold": 1 - third, "call": third}, ["fold", "call"]),
        _row("2", {"check": 0.4, "bet": 0.6}, ["check", "bet"]),
        _row("2p", {"check": 0.0, "bet": 1.0}, ["check", "bet"]),
    ]


def test_textbook_checks_pass_on_canonical_card():
    checks = {c.name: c for c in kuhn_textbook_checks(_canonical_rows())}
    assert all(c.ok for c in checks.values()), {n: c.measured for n, c in checks.items()}
    # spot-check the two famous 1/3 frequencies and the 3:1 ratio
    assert any("3:1" in n and c.ok for n, c in checks.items())
    assert any("bluff-catch the Queen" in n and c.ok for n, c in checks.items())


def test_textbook_checks_flag_a_collapsed_bluff():
    """If the Jack never bluffs facing a check (bet 0), the check fails."""
    rows = _canonical_rows()
    for r in rows:
        if r.info_key == "0p":
            r.nash = {"check": 1.0, "bet": 0.0}
    checks = {c.name: c for c in kuhn_textbook_checks(rows)}
    bluff = next(c for n, c in checks.items() if "bluff the Jack" in n)
    assert bluff.ok is False


def test_render_and_verdict_are_populated():
    rows = _canonical_rows()
    md = render_card_markdown(rows)
    assert "| Hand | Situation |" in md
    assert "Jack" in md and "🎲 yes" in md
    tb = render_textbook_markdown(kuhn_textbook_checks(rows))
    assert "Closed form" in tb
    v = verdict(rows)
    assert "never bluffs the Jack" in v


# --- card build + CLI (OpenSpiel-gated) --------------------------------------

pyspiel = pytest.importorskip("pyspiel")
pytestmark = pytest.mark.openspiel

from pokereval.eval.strategy_card import build_strategy_card
from pokereval.cli import main


def test_build_strategy_card_recovers_closed_form():
    rows = build_strategy_card("kuhn", iterations=4000)
    assert len(rows) == 12  # every Kuhn decision node
    checks = kuhn_textbook_checks(rows)
    # The whole point: the CFR solution reproduces the classic Kuhn frequencies.
    assert all(c.ok for c in checks), [(c.name, c.measured) for c in checks if not c.ok]


def test_build_strategy_card_collapse_kills_the_mixes():
    rows = {r.info_key: r for r in build_strategy_card("kuhn", iterations=4000)}
    # Jack facing a check: Nash mixes (bluffs); the argmax collapse never bluffs.
    assert rows["0p"].mixed and rows["0p"].collapsed == "check"
    # Queen facing a bet: Nash mixes (bluff-catches); the collapse never calls.
    assert rows["1b"].mixed and rows["1b"].collapsed == "fold"
    # Pure decisions survive collapse unchanged.
    assert not rows["2p"].mixed and rows["2p"].collapsed == "bet"
    assert not rows["0b"].mixed and rows["0b"].collapsed == "fold"


def test_build_strategy_card_rejects_non_kuhn():
    with pytest.raises(ValueError):
        build_strategy_card("leduc", iterations=100)


def test_cli_strategy_card_markdown(capsys):
    code = main(["strategy-card", "--variant", "kuhn", "--iterations", "2000"])
    assert code == 0
    out = capsys.readouterr().out
    assert "| Hand | Situation |" in out
    assert "Classic Kuhn frequencies" in out
    assert "✅" in out  # the closed-form checks pass


def test_cli_strategy_card_json(capsys):
    import json
    code = main(["strategy-card", "--variant", "kuhn",
                 "--iterations", "2000", "--format", "json"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["variant"] == "kuhn"
    assert len(data["rows"]) == 12
    assert all(c["ok"] for c in data["textbook_checks"])
