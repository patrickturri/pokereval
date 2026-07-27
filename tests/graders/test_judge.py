import json

from pokereval.interface.types import State, Decision, Action, GameVariant
from pokereval.models.client import FakeClient
from pokereval.graders.judge import (
    JudgeGrader,
    RUBRIC,
    _coerce_binary,
    _extract_scores,
    _iter_json_objects,
)


def _state():
    return State(variant=GameVariant.HOLDEM, hero_cards=["As", "Ks"],
                 board=["Ah", "7d", "2c"], pot=10.0,
                 legal_actions=[Action.CHECK, Action.BET])


def _judge(response):
    return JudgeGrader(FakeClient("judge", response))


def _all(value):
    return "{" + ", ".join(f'"{c}": {json.dumps(value)}' for c in RUBRIC) + "}"


# --- baseline behaviour (unchanged public contract) ---------------------------

def test_judge_averages_rubric_scores():
    g = _judge(_all(1))
    sc = g.grade(_state(), Decision(action=Action.BET, reasoning="Top pair, bet for value."))
    assert sc.value == 1.0
    assert sc.detail["kind"] == "judge"


def test_judge_partial_credit():
    scores = {c: (1 if i == 0 else 0) for i, c in enumerate(RUBRIC)}
    g = _judge(json.dumps(scores))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 0.25
    assert 0.0 < sc.value < 1.0


def test_judge_handles_unparseable_output():
    g = _judge("I cannot produce JSON")
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.detail["kind"] == "judge_error"
    assert sc.value == 0.0


def test_judge_all_zero_scores_is_not_an_error():
    # A judge that reads the JSON and marks every criterion 0 is a valid grade of
    # 0.0 — distinct from a parse failure, which also reports 0.0.
    g = _judge(_all(0))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 0.0
    assert sc.detail["kind"] == "judge"


# --- prose-wrapped and nested JSON --------------------------------------------

def test_judge_extracts_json_from_prose():
    g = _judge(f"Here is my assessment.\nScores: {_all(1)}\nHope that helps!")
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 1.0
    assert sc.detail["kind"] == "judge"


def test_judge_uses_last_json_object():
    # A model that "thinks out loud" with a draft object, then commits to a final
    # one, should be scored on the final object.
    draft = _all(0)
    final = _all(1)
    g = _judge(f"Draft: {draft}\nOn reflection, final answer: {final}")
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 1.0


def test_judge_unwraps_nested_scores_object():
    payload = json.dumps({"scores": {c: 1 for c in RUBRIC}, "note": "looks good"})
    g = _judge(payload)
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 1.0
    assert sc.detail["kind"] == "judge"


def test_judge_ignores_braces_inside_strings():
    payload = '{"identifies_pot_odds_or_equity": 1, "note": "pot is {big}", ' \
              '"reasons_about_opponent_range": 1, "sound_bet_sizing_logic": 1, ' \
              '"decision_consistent_with_reasoning": 1}'
    g = _judge(payload)
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 1.0


# --- lenient value coercion ---------------------------------------------------

def test_judge_accepts_truthy_words():
    scores = {RUBRIC[0]: "yes", RUBRIC[1]: "no", RUBRIC[2]: "met", RUBRIC[3]: "not met"}
    g = _judge(json.dumps(scores))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 0.5  # two met of four


def test_judge_accepts_booleans():
    scores = {c: True for c in RUBRIC}
    g = _judge(json.dumps(scores))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 1.0


def test_judge_clamps_out_of_range_numbers():
    # A judge that returns inflated / negative scores must not push the aggregate
    # outside [0, 1].
    scores = {RUBRIC[0]: 5, RUBRIC[1]: -3, RUBRIC[2]: 1, RUBRIC[3]: 0}
    g = _judge(json.dumps(scores))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 0.5  # (1 + 0 + 1 + 0) / 4
    assert 0.0 <= sc.value <= 1.0


def test_judge_keeps_fractional_scores():
    scores = {c: 0.5 for c in RUBRIC}
    g = _judge(json.dumps(scores))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 0.5


# --- partial-rubric handling --------------------------------------------------

def test_judge_missing_criteria_count_as_not_met():
    # Only the first two criteria are returned; the rest are treated as 0 and
    # recorded, rather than nuking the whole grade to an error.
    scores = {RUBRIC[0]: 1, RUBRIC[1]: 1}
    g = _judge(json.dumps(scores))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 0.5  # two met over the full four-criterion rubric
    assert sc.detail["kind"] == "judge"
    assert set(sc.detail["missing"]) == {RUBRIC[2], RUBRIC[3]}


def test_judge_garbled_value_counts_as_missing():
    scores = {RUBRIC[0]: 1, RUBRIC[1]: "maybe", RUBRIC[2]: 1, RUBRIC[3]: 1}
    g = _judge(json.dumps(scores))
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.value == 0.75
    assert sc.detail["missing"] == [RUBRIC[1]]


def test_judge_json_without_any_rubric_key_is_error():
    g = _judge('{"foo": 1, "bar": 0}')
    sc = g.grade(_state(), Decision(action=Action.BET))
    assert sc.detail["kind"] == "judge_error"
    assert sc.value == 0.0


# --- unit tests for the helpers -----------------------------------------------

def test_iter_json_objects_returns_balanced_objects():
    objs = _iter_json_objects('noise {"a": 1} more {"b": {"c": 2}} tail')
    assert objs == ['{"a": 1}', '{"b": {"c": 2}}']


def test_iter_json_objects_ignores_unbalanced():
    assert _iter_json_objects("no objects here") == []
    assert _iter_json_objects("{unterminated") == []


def test_extract_scores_prefers_last_valid():
    text = f'{{"{RUBRIC[0]}": 0}} then {{"{RUBRIC[0]}": 1}}'
    found = _extract_scores(text, RUBRIC)
    assert found == {RUBRIC[0]: 1}


def test_coerce_binary_variants():
    assert _coerce_binary(True) == 1.0
    assert _coerce_binary(False) == 0.0
    assert _coerce_binary(1) == 1.0
    assert _coerce_binary(2) == 1.0
    assert _coerce_binary(-4) == 0.0
    assert _coerce_binary(0.5) == 0.5
    assert _coerce_binary("1") == 1.0
    assert _coerce_binary("yes") == 1.0
    assert _coerce_binary("NO") == 0.0
    assert _coerce_binary("not met") == 0.0
    assert _coerce_binary("gibberish") is None
    assert _coerce_binary(None) is None
