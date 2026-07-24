"""Kuhn "textbook strategy card": the CFR equilibrium, read as poker.

Everywhere else in PokerEval a policy is summarized by one aggregate number —
exploitability, chips/hand a best-responder extracts. That number says a policy is
sound; it does not say *what the policy does*. This module renders the CFR Nash
solution of Kuhn poker as a human-readable strategy — hand by hand, situation by
situation — and annotates each decision with its poker meaning (bluff, value bet,
bluff-catch, fold), so the equilibrium becomes legible rather than abstract.

It is fully **credential-free and deterministic**: the card is computed from the
CFR solver (no model, no API keys, no training), and the classic Kuhn frequencies
it surfaces are the same closed-form quantities the solver is validated against
(Kuhn, 1950):

- **3 : 1 value-to-bluff** — as the opener, Nash bets the King (value) three times
  as often as it bets the Jack (a bluff).
- **1/3 bluff the Jack** — facing a check, the second player bets the Jack (the
  worst hand) exactly one third of the time.
- **1/3 bluff-catch** — facing a bet, the Queen (the middle hand) calls exactly one
  third of the time, the indifference frequency that makes bluffing break even.

The card also shows the **collapsed (argmax) policy** beside the mix — the policy
mode-collapse produces (the Phase-2 RLVR failure, reproduced from the solver in
``metric_divergence`` and localized in ``leak_attribution``). Reading the two side
by side makes the collapse concrete: it keeps the *pure* decisions (always value-
bet the King, always fold the Jack) and throws away exactly the *mixed* ones (the
Jack bluff and the Queen bluff-catch) — the two decisions that require calibrated
frequencies, the two decisions that make poker poker.

Pure-string helpers (parsing/annotation) import no OpenSpiel and are unit-testable
anywhere; the solver is imported lazily inside :func:`build_strategy_card`.
"""
from __future__ import annotations

from pydantic import BaseModel

from ..interface.types import GameVariant

# Kuhn's three-card deck, weakest to strongest.
KUHN_CARDS: dict[str, str] = {"0": "Jack", "1": "Queen", "2": "King"}
_CARD_RANK: dict[str, int] = {"0": 0, "1": 1, "2": 2}

# Betting-history suffix (the info_key is ``<card><history>``) -> situation.
_KUHN_SITUATIONS: dict[str, str] = {
    "": "open (first to act)",
    "p": "facing a check",
    "b": "facing a bet",
    "pb": "checked, now facing a bet",
}

# A node is "mixed" if a second action carries at least this much probability;
# otherwise the equilibrium plays it essentially pure. 2% is comfortably above CFR
# residue on pure nodes (~1e-3 here) and below any genuine Kuhn mix (>= 1/3).
MIX_TOL: float = 0.02


# --- pure-string parsing / annotation (no OpenSpiel) -------------------------

def parse_kuhn_key(info_key: str) -> tuple[str, str]:
    """Split a Kuhn info-state key ``<card><history>`` into (hand, situation).

    Raises ``ValueError`` on a key whose first character is not a Kuhn card or
    whose betting-history suffix is not one of the four legal Kuhn histories.
    """
    if not info_key or info_key[0] not in KUHN_CARDS:
        raise ValueError(f"not a Kuhn info key: {info_key!r}")
    card, history = info_key[0], info_key[1:]
    if history not in _KUHN_SITUATIONS:
        raise ValueError(f"unexpected Kuhn betting history: {history!r}")
    return KUHN_CARDS[card], _KUHN_SITUATIONS[history]


def is_mixed(nash: dict[str, float], tol: float = MIX_TOL) -> bool:
    """True if at least two actions carry >= ``tol`` probability (the node mixes)."""
    return sum(1 for p in nash.values() if p >= tol) >= 2


def annotate_kuhn(info_key: str, nash: dict[str, float]) -> str:
    """Plain-English poker reading of a Kuhn decision node.

    Names the *aggressive* action's meaning (bet = bluff/value; call = bluff-catch/
    value-call), qualified by whether Nash plays it mixed or pure. ``nash`` maps
    action value ("bet"/"call"/...) to probability.
    """
    card = info_key[0]
    facing_bet = info_key.endswith("b")
    if facing_bet:  # legal actions are {fold, call}
        call = nash.get("call", 0.0)
        if card == "2":
            return "value-call the King (the nuts — always call)"
        if card == "1":
            return f"bluff-catch the Queen — call {call:.0%} of the time"
        return "fold the Jack (nothing to catch — give up)"
    # not facing a bet: legal actions are {check, bet}
    bet = nash.get("bet", 0.0)
    if card == "0":
        return f"bluff the Jack — bet {bet:.0%} of the time"
    if card == "2":
        return f"value-bet the King — bet {bet:.0%} of the time"
    return "check the Queen (thin — rarely bet)"


# --- card rows ---------------------------------------------------------------

class CardRow(BaseModel):
    """One decision node of the strategy card."""

    info_key: str
    hand: str
    situation: str
    legal: list[str]
    nash: dict[str, float]      # action value -> Nash probability
    collapsed: str             # the argmax (mode-collapsed) action
    mixed: bool                # does Nash mix this decision?
    note: str                  # plain-English poker reading


def _argmax(nash: dict[str, float]) -> str:
    return max(nash, key=nash.get)


# --- textbook (closed-form) checks -------------------------------------------

class TextbookCheck(BaseModel):
    """A named classic-Kuhn frequency, measured against its closed-form value."""

    name: str
    measured: float
    expected: float
    tol: float
    ok: bool


def _freq(rows: dict[str, CardRow], key: str, action: str) -> float:
    return rows[key].nash.get(action, 0.0)


def kuhn_textbook_checks(rows: list[CardRow]) -> list[TextbookCheck]:
    """Extract the classic Kuhn frequencies from the card and check closed form.

    The one-parameter Kuhn equilibrium fixes several frequencies exactly; these are
    the same numbers the CFR solver is validated against in ``solver-validation``.
    """
    by = {r.info_key: r for r in rows}
    checks: list[TextbookCheck] = []

    def add(name: str, measured: float, expected: float, tol: float) -> None:
        checks.append(TextbookCheck(
            name=name, measured=measured, expected=expected, tol=tol,
            ok=abs(measured - expected) <= tol,
        ))

    third = 1.0 / 3.0
    # 3:1 value-to-bluff — opener bets the King 3x as often as the Jack bluff.
    jack_open, king_open = _freq(by, "0", "bet"), _freq(by, "2", "bet")
    ratio = king_open / jack_open if jack_open > 0 else float("inf")
    add("3:1 value:bluff (bet King / bet Jack, as opener)", ratio, 3.0, 0.4)
    # 1/3 bluff the Jack facing a check (second player).
    add("bluff the Jack facing a check (P2 bets 1/3)", _freq(by, "0p", "bet"), third, 0.05)
    # 1/3 bluff-catch with the Queen facing a bet.
    add("bluff-catch the Queen facing a bet (call 1/3)", _freq(by, "1b", "call"), third, 0.05)
    # Pure decisions the collapse keeps.
    add("value-bet the King facing a check (always)", _freq(by, "2p", "bet"), 1.0, 0.02)
    add("fold the Jack to a bet (always)", _freq(by, "0b", "fold"), 1.0, 0.02)
    return checks


# --- build (OpenSpiel-backed) ------------------------------------------------

def build_strategy_card(
    variant: str | GameVariant = GameVariant.KUHN,
    iterations: int = 6000,
    method: str = "cfr",
) -> list[CardRow]:
    """Solve Nash and render it as an ordered, annotated Kuhn strategy card.

    Credential-free: the whole card comes from the CFR solution. Rows are ordered
    weakest-to-strongest hand, then by betting situation, so the table reads like a
    strategy sheet. Only Kuhn is supported (it is the variant with a closed-form
    equilibrium); other variants raise ``ValueError``.
    """
    var = GameVariant(variant) if not isinstance(variant, GameVariant) else variant
    if var is not GameVariant.KUHN:
        raise ValueError(
            f"strategy_card annotates Kuhn only (closed-form equilibrium); got {var.value!r}"
        )

    from ..engine.kuhn_leduc import iter_nodes
    from ..solver.nash import nash_probs_by_key

    # Per node: the legal action-value order, and os action id (str) -> value.
    id_to_val: dict[str, dict[str, str]] = {}
    legal_by_key: dict[str, list[str]] = {}
    for n in iter_nodes(var):
        id_to_val[n.info_key] = {str(int(i)): v for v, i in n.os_legal.items()}
        legal_by_key[n.info_key] = list(n.os_legal.keys())
    nash_raw = nash_probs_by_key(var, iterations, method=method)

    rows: list[CardRow] = []
    for info_key, dist in nash_raw.items():
        legal = legal_by_key[info_key]
        nash = {id_to_val[info_key][a]: float(p) for a, p in dist.items()}
        # keep a stable action order matching `legal`
        nash = {v: nash.get(v, 0.0) for v in legal}
        hand, situation = parse_kuhn_key(info_key)
        rows.append(CardRow(
            info_key=info_key,
            hand=hand,
            situation=situation,
            legal=legal,
            nash=nash,
            collapsed=_argmax(nash),
            mixed=is_mixed(nash),
            note=annotate_kuhn(info_key, nash),
        ))

    def sort_key(r: CardRow) -> tuple[int, int]:
        hist = r.info_key[1:]
        return (_CARD_RANK[r.info_key[0]], {"": 0, "p": 1, "b": 2, "pb": 3}[hist])

    rows.sort(key=sort_key)
    return rows


# --- rendering ---------------------------------------------------------------

def render_card_markdown(rows: list[CardRow]) -> str:
    header = "| Hand | Situation | Nash strategy | Mixes? | Collapse plays | Poker reading |"
    sep = "|---|---|---|---|---|---|"
    lines = [header, sep]
    for r in rows:
        mix = "🎲 yes" if r.mixed else "— no"
        strat = ", ".join(f"{a} {r.nash[a]:.0%}" for a in r.legal)
        lines.append(
            f"| {r.hand} | {r.situation} | {strat} | {mix} | {r.collapsed} | {r.note} |"
        )
    return "\n".join(lines)


def render_textbook_markdown(checks: list[TextbookCheck]) -> str:
    header = "| Classic Kuhn frequency | Measured | Closed form | ✓ |"
    sep = "|---|---|---|---|"
    lines = [header, sep]
    for c in checks:
        mark = "✅" if c.ok else "❌"
        lines.append(f"| {c.name} | {c.measured:.3f} | {c.expected:.3f} | {mark} |")
    return "\n".join(lines)


def verdict(rows: list[CardRow]) -> str:
    """One-paragraph summary: the collapse turns every mix pure, killing deception."""
    mixed = [r for r in rows if r.mixed]
    # Deception the collapse abandons: it never bluffs the Jack (bet -> check) and
    # never bluff-catches the Queen facing a first bet (call -> fold).
    return (
        f"Nash mixes {len(mixed)} of {len(rows)} Kuhn decisions; the mode-collapsed "
        "(argmax) policy plays all of them purely, destroying the calibrated "
        "frequencies that make bluffing and bluff-catching break even. Two collapse "
        "the wrong way for deception: it never bluffs the Jack (bet 33% → check) "
        "and never bluff-catches the Queen facing a bet (call 33% → fold) — "
        "exactly the two decisions leak-attribution finds bleed the most chips. "
        "Action-by-action, this is the Phase-2 mode-collapse finding."
    )
