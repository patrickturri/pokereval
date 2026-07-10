import re
from .types import State, Decision, Action


class ParseError(ValueError):
    pass


def render_state(state: State) -> str:
    lines = [
        f"You are playing {state.variant.value} poker.",
        f"Your cards: {' '.join(state.hero_cards)}",
    ]
    if state.board:
        lines.append(f"Board: {' '.join(state.board)}")
    lines.append(f"Pot: {state.pot}")
    if state.to_call:
        lines.append(f"To call: {state.to_call}")
    if state.position:
        lines.append(f"Position: {state.position}")
    if state.history:
        lines.append(f"Action history: {state.history}")
    lines.append("Legal actions: " + ", ".join(a.value for a in state.legal_actions))
    lines.append(
        "Think step by step, then end with a final line exactly:\n"
        "ACTION: <action> [size]\n"
        "where <action> is one of the legal actions and [size] is a number "
        "(only for bet/raise)."
    )
    return "\n".join(lines)


# Characters models sprinkle around the ``ACTION`` marker and the action word:
# markdown emphasis (``*_``), inline-code backticks, and straight/smart quotes.
_EMPHASIS = r"[\s*_`\"'‘’“”]*"
# Separators seen between the marker and the action word: colon, dash (ascii,
# en-dash, em-dash), or equals. Optional — some models write ``ACTION call``.
_SEP = r"[:\-=–—]?"

# Locate the prescribed ``ACTION`` marker and the action word that follows it,
# tolerant of surrounding markdown emphasis and separator style. ``\b`` anchors
# on a word boundary so tokens like "reaction" don't spuriously match. The
# marker itself is still required: prose with no ``ACTION`` line remains a parse
# error, so the parse-error metric keeps measuring genuine format failures
# rather than cosmetic formatting.
_ACTION_MARKER_RE = re.compile(
    r"\baction" + _EMPHASIS + _SEP + _EMPHASIS + r"([a-zA-Z]+)",
    re.IGNORECASE,
)
# First number anywhere on the remainder of the marker's line — recovers the
# bet/raise size through padding like a ``$`` prefix, a ``bb`` suffix, or a
# ``to`` before the amount, without reaching onto later lines.
_SIZE_RE = re.compile(r"[0-9]*\.?[0-9]+")


def parse_decision(text: str, legal: list[Action]) -> Decision:
    matches = list(_ACTION_MARKER_RE.finditer(text))
    if not matches:
        raise ParseError(f"No ACTION line found in: {text!r}")
    m = matches[-1]
    raw = m.group(1).lower()
    try:
        action = Action(raw)
    except ValueError as exc:
        raise ParseError(f"Unknown action {raw!r}") from exc
    if action not in legal:
        raise ParseError(f"Illegal action {action.value} (legal: {[a.value for a in legal]})")
    # Only sizing actions carry an amount; scanning fold/check/call lines would
    # attach a spurious size to incidental numbers (e.g. "check (pot is 4)").
    size = None
    if action in (Action.BET, Action.RAISE):
        line_end = text.find("\n", m.end())
        tail = text[m.end() : line_end if line_end != -1 else len(text)]
        num = _SIZE_RE.search(tail)
        size = float(num.group()) if num else None
    reasoning = text[: m.start()].strip()
    return Decision(action=action, size=size, reasoning=reasoning)
