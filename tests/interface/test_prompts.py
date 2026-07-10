import pytest
from pokereval.interface.types import State, GameVariant, Action
from pokereval.interface.prompts import render_state, parse_decision, ParseError

def _state():
    return State(
        variant=GameVariant.LEDUC, hero_cards=["Js"], pot=4.0, to_call=2.0,
        legal_actions=[Action.FOLD, Action.CALL, Action.RAISE],
    )

def test_render_mentions_cards_pot_and_legal_actions():
    text = render_state(_state())
    assert "Js" in text
    assert "4.0" in text or "4" in text
    assert "fold" in text and "call" in text and "raise" in text
    assert "ACTION:" in text

def test_parse_picks_last_action_line_and_reasoning():
    text = "I think about it.\nACTION: raise 4"
    d = parse_decision(text, [Action.FOLD, Action.CALL, Action.RAISE])
    assert d.action is Action.RAISE
    assert d.size == 4.0
    assert d.reasoning == "I think about it."

def test_parse_uses_final_action_when_multiple():
    text = "ACTION: call\n...changed my mind...\nACTION: fold"
    d = parse_decision(text, [Action.FOLD, Action.CALL])
    assert d.action is Action.FOLD

def test_parse_rejects_illegal_action():
    with pytest.raises(ParseError):
        parse_decision("ACTION: raise", [Action.FOLD, Action.CALL])

def test_parse_rejects_missing_action():
    with pytest.raises(ParseError):
        parse_decision("no action here", [Action.FOLD])


# --- robustness to real frontier-model formatting -------------------------
#
# Models routinely wrap the prescribed ``ACTION:`` line in markdown emphasis,
# vary the separator, or append units/currency to the size. These are cosmetic
# — the model *did* communicate a legal action — so the parser must recover the
# intent rather than mis-scoring it as a parse error (a forced fold that
# corrupts every downstream leaderboard/exploitability number). A genuinely
# absent or illegal action must still raise.

_LEGAL3 = [Action.FOLD, Action.CALL, Action.RAISE]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("**ACTION:** call", Action.CALL),          # bolded marker
        ("ACTION: **call**", Action.CALL),          # bolded action word
        ("ACTION: __raise__ 4", Action.RAISE),      # underscore emphasis
        ("ACTION: `call`", Action.CALL),            # inline code
        ("ACTION - call", Action.CALL),             # dash separator
        ("ACTION = fold", Action.FOLD),             # equals separator
        ("ACTION — call", Action.CALL),        # em-dash separator
        ("ACTION:call", Action.CALL),               # no space
        ("action: fold", Action.FOLD),              # lowercase
        ("ACTION: CALL", Action.CALL),              # uppercase action
        ("ACTION: Call.", Action.CALL),             # trailing period
        ("My final decision.\nACTION: **raise** 6", Action.RAISE),
        ("### ACTION: call", Action.CALL),          # markdown heading
        ("> ACTION: fold", Action.FOLD),            # blockquote
    ],
)
def test_parse_tolerates_markdown_and_separators(text, expected):
    assert parse_decision(text, _LEGAL3).action is expected


@pytest.mark.parametrize(
    "text, size",
    [
        ("ACTION: raise 4", 4.0),
        ("ACTION: raise $4", 4.0),          # currency prefix
        ("ACTION: raise 2bb", 2.0),         # unit suffix
        ("ACTION: raise to 6", 6.0),        # 'to' padding
        ("ACTION: raise 2.5", 2.5),         # decimal
        ("ACTION: **bet** $10", 10.0),      # bold + currency
        ("ACTION: call", None),             # no size
        ("ACTION: Call.", None),            # trailing punctuation, no size
    ],
)
def test_parse_extracts_size_through_padding(text, size):
    legal = [Action.FOLD, Action.CALL, Action.RAISE, Action.BET]
    assert parse_decision(text, legal).size == size


def test_size_scan_stops_at_end_of_action_line():
    # A number on a *later* line must not be mistaken for the bet size.
    text = "ACTION: raise 4\nNote: I considered 99 earlier."
    assert parse_decision(text, _LEGAL3).size == 4.0


def test_last_marker_wins_even_with_emphasis():
    text = "**ACTION: call**\non reflection...\n**ACTION: fold**"
    assert parse_decision(text, [Action.FOLD, Action.CALL]).action is Action.FOLD


def test_bare_prose_without_marker_still_parse_errors():
    # No ACTION marker at all is a genuine format-following failure and must
    # remain a parse error, so the parse-error metric keeps its meaning.
    with pytest.raises(ParseError):
        parse_decision("I think I'll just fold this one.", [Action.FOLD])


def test_unknown_verb_after_marker_parse_errors():
    with pytest.raises(ParseError):
        parse_decision("ACTION: yolo", _LEGAL3)


def test_reasoning_precedes_the_final_marker():
    text = "Villain is polarized here, so calling is fine.\nACTION: call"
    d = parse_decision(text, _LEGAL3)
    assert d.action is Action.CALL
    assert "polarized" in d.reasoning
