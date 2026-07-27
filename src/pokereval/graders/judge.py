"""LLM-as-judge grader for the *unverifiable* reasoning quality of a decision.

The judge scores a decision's written reasoning against a fixed rubric, using a
frontier model as the grader. Unlike :class:`~pokereval.graders.verifiable.VerifiableGrader`
(which scores against a Nash ground truth), there is no verifiable target here —
this is the "unverifiable eval" pillar of Phase 1.

Robustness matters. The grader's *input* is another model's free-form text, so the
JSON it returns is routinely: wrapped in prose ("Here are my scores: {...}"),
nested under a key (``{"scores": {...}}``), phrased with truthy words instead of
``0``/``1`` (``"yes"`` / ``true`` / ``"met"``), missing some criteria, or emitting
out-of-range numbers (``2``, ``-1``). Collapsing every such response to a hard zero
silently understates a model that reasoned well but formatted loosely, and poisons
the aggregate judge score. So this grader:

1. Extracts the **last** balanced JSON object in the text (models tend to put the
   final answer last), descending into a nested ``{"scores": {...}}`` wrapper.
2. Coerces each criterion to a **clamped ``[0, 1]``** score, accepting numbers,
   booleans, and common truthy/falsy words.
3. Treats a criterion the judge omitted (or returned garbage for) as *not met*
   (``0``), recording it under ``detail["missing"]`` rather than failing the grade.
4. Errors out (``value=0.0``, ``kind="judge_error"``) only when the response
   contains **no** recognizable rubric criteria at all.
"""

from __future__ import annotations

import json
from typing import Any

from ..interface.types import Decision, Score, State
from ..interface.prompts import render_state
from ..models.client import LLMClient

RUBRIC = [
    "identifies_pot_odds_or_equity",
    "reasons_about_opponent_range",
    "sound_bet_sizing_logic",
    "decision_consistent_with_reasoning",
]

# Truthy / falsy words a judge may emit instead of 1 / 0.
_TRUE_WORDS = {"1", "yes", "y", "true", "t", "met", "pass", "correct", "good"}
_FALSE_WORDS = {"0", "no", "n", "false", "f", "not met", "fail", "none", "bad", ""}


def _iter_json_objects(text: str) -> list[str]:
    """Return every top-level balanced ``{...}`` substring of *text*, in order.

    A hand-rolled scanner (rather than a regex) so that braces appearing inside
    JSON string literals — or nested objects — don't fool the boundary
    detection. Escapes and quotes are tracked so ``{"note": "a } b"}`` is
    returned whole.
    """
    objs: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    objs.append(text[start : i + 1])
                    start = -1
    return objs


def _find_scores_dict(obj: Any, rubric: list[str]) -> dict | None:
    """Return the first dict (searching depth-first) that names ≥1 rubric key.

    Handles both a flat ``{criterion: score, ...}`` object and a wrapped one such
    as ``{"scores": {criterion: score, ...}}``.
    """
    if isinstance(obj, dict):
        if any(c in obj for c in rubric):
            return obj
        for value in obj.values():
            found = _find_scores_dict(value, rubric)
            if found is not None:
                return found
    return None


def _extract_scores(text: str, rubric: list[str]) -> dict | None:
    """Parse *text* and return the rubric-scores dict, or ``None`` if there is none.

    The **last** valid JSON object wins — models routinely narrate first and emit
    the final structured answer at the end.
    """
    for candidate in reversed(_iter_json_objects(text)):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        found = _find_scores_dict(parsed, rubric)
        if found is not None:
            return found
    return None


def _coerce_binary(raw: Any) -> float | None:
    """Coerce a single criterion score to a clamped ``[0, 1]`` float.

    Accepts bools, numbers (clamped — ``2`` → ``1.0``, ``-1`` → ``0.0``, ``0.5``
    kept), and truthy/falsy words. Returns ``None`` for anything unrecognizable so
    the caller can record it as a missing criterion rather than crash.
    """
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)):
        return max(0.0, min(1.0, float(raw)))
    if isinstance(raw, str):
        token = raw.strip()
        try:
            return max(0.0, min(1.0, float(token)))
        except ValueError:
            pass
        low = token.lower()
        if low in _TRUE_WORDS:
            return 1.0
        if low in _FALSE_WORDS:
            return 0.0
    return None


class JudgeGrader:
    """Score a decision's reasoning against a rubric via an LLM judge."""

    def __init__(self, client: LLMClient, rubric: list[str] = RUBRIC):
        self.client = client
        self.rubric = rubric

    def _prompt(self, state: State, decision: Decision) -> str:
        criteria = "\n".join(f"- {c}" for c in self.rubric)
        return (
            "You are grading a poker player's reasoning. The situation:\n"
            f"{render_state(state)}\n\n"
            f"The player chose: {decision.action.value}"
            f"{' ' + str(decision.size) if decision.size else ''}\n"
            f"Their reasoning:\n{decision.reasoning or '(none given)'}\n\n"
            "Score each criterion 1 (met) or 0 (not met). "
            "Respond with ONLY a JSON object mapping each criterion to 0 or 1:\n"
            f"{criteria}"
        )

    def grade(self, state: State, decision: Decision) -> Score:
        """Grade *decision*'s reasoning, returning a ``[0, 1]`` :class:`Score`.

        The value is the mean over the **full** rubric, with any criterion the
        judge omitted or garbled counted as not-met (``0``). Only a response with
        no recognizable rubric criteria yields ``kind="judge_error"``.
        """
        text = self.client.complete(self._prompt(state, decision))
        raw_scores = _extract_scores(text, self.rubric)
        if raw_scores is None:
            return Score(value=0.0, detail={"kind": "judge_error", "raw": text})

        scores: dict[str, float] = {}
        missing: list[str] = []
        for criterion in self.rubric:
            coerced = _coerce_binary(raw_scores.get(criterion))
            if coerced is None:
                missing.append(criterion)
                scores[criterion] = 0.0
            else:
                scores[criterion] = coerced

        if len(missing) == len(self.rubric):
            # Nothing recognizable scored — indistinguishable from a parse failure.
            return Score(value=0.0, detail={"kind": "judge_error", "raw": text})

        value = sum(scores.values()) / len(self.rubric)
        detail: dict[str, Any] = {"kind": "judge", "scores": scores, "raw": text}
        if missing:
            detail["missing"] = missing
        return Score(value=value, detail=detail)
