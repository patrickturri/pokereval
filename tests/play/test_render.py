"""Pure-Python tests for the human-friendly node renderer (no OpenSpiel)."""

from pokereval.interface.types import Action, GameVariant, State
from pokereval.play.render import describe


def _state(variant, info_key, legal):
    return State(
        variant=variant,
        hero_cards=[info_key],
        pot=0.0,
        legal_actions=[Action(a) for a in legal],
        info_state_key=info_key,
        meta={},
    )


def test_kuhn_render_shows_card_and_history():
    out = describe(GameVariant.KUHN, _state(GameVariant.KUHN, "0pb", ["fold", "call"]))
    assert "Your card: J" in out          # 0 -> J
    assert "check/pass" in out and "bet" in out
    assert "Legal actions: fold, call" in out


def test_kuhn_render_first_to_act_has_no_history():
    out = describe(GameVariant.KUHN, _state(GameVariant.KUHN, "2", ["check", "bet"]))
    assert "Your card: K" in out          # 2 -> K
    assert "you act first" in out


def test_leduc_render_parses_private_public_and_pot():
    info = ("[Observer: 0][Private: 4][Round 2][Player: 0][Pot: 6]"
            "[Money: 99 95][Public: 2][Round1: 1 1][Round2: 1 2]")
    out = describe(GameVariant.LEDUC, _state(GameVariant.LEDUC, info, ["fold", "call", "raise"]))
    assert "Your card: K" in out          # Private 4 -> 4//2 = 2 -> K
    assert "Board: Q" in out              # Public 2 -> 2//2 = 1 -> Q
    assert "round 2" in out and "pot 6" in out


def test_render_never_raises_on_garbage():
    # Best-effort: unparseable info string still yields a usable prompt.
    out = describe(GameVariant.LEDUC, _state(GameVariant.LEDUC, "???", ["check"]))
    assert "Legal actions: check" in out
