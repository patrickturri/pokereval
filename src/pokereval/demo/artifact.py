"""Credential-free before/after artifact for the Phase-2 finding.

`scripts/demo.py` uses this to emit a shareable write-up — the headline result
reconstructed from the CFR solver and the recorded Tinker run, with no API keys
and no Tinker account — in two shapes:

- **Markdown** (`render_before_after`) — the human-readable narrative.
- **JSON** (`build_payload`) — the same finding as a machine-readable payload,
  so the result is *consumable*: diffed in CI, embedded in the README, or fed to
  the web front-end, rather than only read as prose. It encodes the thesis as
  structured, checkable data — per-metric deltas tagged with which direction is
  *better*, and a `headline` block asserting the proxy improved while the true
  objective regressed.

Both reuse the demo package's offline reconstruction:

- `demo.policies.build_analysis` — rebuilds the collapsed RLVR policy directly
  from the solver and recomputes its greedy exploitability *live* (reproducing
  the recorded 1.75), plus the per-node Nash mix the collapse discards.
- `demo.data.load_recorded_run` — the real base-vs-RLVR EvalReports from the
  decisive live run (with documented fallback constants).

The shaping halves (`render_before_after`, `build_payload`) operate on plain
dicts, so they are importable and unit-testable without OpenSpiel; only the
`build_offline_*` entry points touch the solver.
"""
from __future__ import annotations

# Per-metric "better" direction: for the proxy metrics higher is better, for the
# objective (exploitability — chips a best-responder extracts) lower is better.
# `build_payload` reads this to decide whether each base→after change is an
# improvement, so the "proxy up / objective down" thesis is derived, not asserted.
_BETTER_DIRECTION = {
    "exact_match": "up",
    "mean_nash_prob": "up",
    "exploitability": "down",
    "mixed_exploitability": "down",
}
_PROXY_METRICS = ("exact_match", "mean_nash_prob")
_OBJECTIVE_METRICS = ("exploitability", "mixed_exploitability")


def _fmt_dist(dist: dict[str, float]) -> str:
    """Render an action distribution as ``raise=60%, call=40%`` (most-likely first)."""
    return ", ".join(
        f"{a}={p:.0%}" for a, p in sorted(dist.items(), key=lambda kv: -kv[1])
    )


def _spot_headline(spot: dict) -> str:
    """One-line description of a decision node: ``hero K, board J, round 2, pot 22``."""
    parts = [f"hero {spot.get('hero') or '?'}"]
    board = spot.get("board")
    parts.append(f"board {board}" if board else "pre-flop")
    parts.append(f"round {spot.get('round_num', 1)}")
    parts.append(f"pot {spot.get('pot', 0)}")
    return ", ".join(parts)


def render_before_after(analysis: dict, run: dict, n_spots: int = 6) -> str:
    """Render the before/after finding as Markdown.

    ``analysis`` is a ``FindingAnalysis.to_dict()`` and ``run`` a
    ``RecordedRun.to_dict()``; both are plain dicts so this function needs no
    solver/OpenSpiel imports. ``n_spots`` caps the per-decision breakdown.
    """
    base, rlvr = run["base"], run["rlvr"]

    def _row(label: str, key: str, fmt: str, arrow: str) -> str:
        b, a = base.get(key), rlvr.get(key)
        if b is None or a is None:
            return ""
        return f"| {label} | {b:{fmt}} | **{a:{fmt}}** {arrow} |\n"

    lines: list[str] = []
    lines.append("# PokerEval — the Phase-2 finding, before vs after")
    lines.append("")
    lines.append(
        "Reconstructed offline from the CFR solver and the recorded Tinker run — "
        "**no API keys, no Tinker account**. The collapsed policy is rebuilt from "
        "the solver and its exploitability recomputed live below."
    )
    lines.append("")
    lines.append("## Aggregate — RLVR improved the proxy but *worsened* the true objective")
    lines.append("")
    lines.append("| Metric (held-out Leduc) | Base | After RLVR |")
    lines.append("|---|---|---|")
    table = (
        _row("Exact-match with Nash action", "exact_match", ".1%", "⬆")
        + _row("Mean Nash-probability mass", "mean_nash_prob", ".3f", "⬆")
        + _row("Greedy exploitability (vs solver)", "exploitability", ".3f", "⬇ worse")
        + _row("Mixed exploitability (vs solver)", "mixed_exploitability", ".3f", "⬇ worse")
    )
    lines.append(table.rstrip("\n"))
    lines.append("")
    lines.append(
        f"Model: `{run.get('model', '?')}` · reward: `{run.get('reward_mode', '?')}` · "
        f"source: `{run.get('run_file', '?')}`"
    )
    lines.append("")
    lines.append(
        f"Live re-computation of the collapsed policy's **greedy exploitability**: "
        f"**{analysis['collapsed_exploitability']:.3f}** "
        f"(Nash equilibrium: {analysis['nash_exploitability']:.1f}), "
        f"across {analysis['n_info_states']} Leduc info states."
    )
    lines.append("")
    lines.append(
        "The proxy (exact-match, Nash-prob) went **up** while exploitability got "
        "**worse**: single-step RLVR collapsed the policy onto a deterministic mode, "
        "discarding the mixing Leduc's equilibrium requires."
    )
    lines.append("")
    lines.append("## Where it collapsed — decision by decision")
    lines.append("")
    lines.append(
        "Each spot below is a genuinely *mixed* Leduc node (the solver randomizes). "
        "**Before** is the Nash mix the equilibrium plays; **after** is the single "
        "action the collapsed RLVR policy commits to — and the equilibrium mass that "
        "commitment throws away."
    )
    lines.append("")

    spots = analysis.get("spots", [])[:n_spots]
    for i, spot in enumerate(spots, 1):
        lines.append(f"### Spot {i} — {_spot_headline(spot)}")
        lines.append(f"- legal: `{', '.join(spot['legal_actions'])}`")
        lines.append(f"- Nash mix (before): `{_fmt_dist(spot['nash_probs'])}`")
        lines.append(
            f"- RLVR commits (after): `{spot['collapsed_action']}` "
            f"— discards **{spot['nash_mass_missed']:.0%}** of the equilibrium mass"
        )
        lines.append("")

    return "\n".join(lines).rstrip("\n") + "\n"


def _metric_delta(base: dict, after: dict, key: str) -> dict | None:
    """Structured base→after change for one metric, or ``None`` if either side is
    missing. ``improved`` is derived from `_BETTER_DIRECTION`, so lower
    exploitability and higher exact-match both read as improvements."""
    b, a = base.get(key), after.get(key)
    if b is None or a is None:
        return None
    delta = a - b
    better = _BETTER_DIRECTION.get(key, "up")
    if delta == 0:
        improved = None  # unchanged
    else:
        improved = (delta > 0) if better == "up" else (delta < 0)
    return {
        "base": b,
        "after": a,
        "delta": delta,
        "better": better,  # which direction counts as an improvement
        "improved": improved,
    }


def build_payload(analysis: dict, run: dict, n_spots: int = 6) -> dict:
    """Assemble the before/after finding as a machine-readable JSON payload.

    ``analysis`` is a ``FindingAnalysis.to_dict()`` and ``run`` a
    ``RecordedRun.to_dict()`` — both plain dicts, so this needs no
    solver/OpenSpiel imports and is unit-testable in isolation. The returned dict
    is JSON-serialisable and stable enough to diff in CI.

    The ``headline`` block turns the repo's central claim into checkable data:
    ``proxy_improved`` is true iff every present proxy metric (exact-match,
    Nash-prob) improved, and ``objective_regressed`` is true iff any present
    objective metric (greedy/mixed exploitability) got *worse* — the
    metric-divergence at the heart of the Phase-2 result.
    """
    base, after = run.get("base", {}), run.get("rlvr", {})
    deltas = {
        key: d
        for key in _BETTER_DIRECTION
        if (d := _metric_delta(base, after, key)) is not None
    }

    proxy = [deltas[k] for k in _PROXY_METRICS if k in deltas]
    objective = [deltas[k] for k in _OBJECTIVE_METRICS if k in deltas]
    proxy_improved = bool(proxy) and all(d["improved"] for d in proxy)
    objective_regressed = bool(objective) and any(d["improved"] is False for d in objective)

    return {
        "variant": analysis.get("variant"),
        "finding": {
            "collapsed_exploitability": analysis.get("collapsed_exploitability"),
            "nash_exploitability": analysis.get("nash_exploitability"),
            "n_info_states": analysis.get("n_info_states"),
        },
        "recorded_run": {
            "model": run.get("model"),
            "reward_mode": run.get("reward_mode"),
            "run_file": run.get("run_file"),
            "base": base,
            "after": after,
        },
        "deltas": deltas,
        "headline": {
            "proxy_improved": proxy_improved,
            "objective_regressed": objective_regressed,
            # The one-liner the whole project turns on, stated so it can be read
            # (and diffed) without re-deriving it from the numbers.
            "claim": (
                "Single-step RLVR raised per-decision agreement with the solver "
                "while making the whole policy more exploitable — the proxy "
                "improved but the true objective regressed."
            ),
        },
        "spots": analysis.get("spots", [])[:n_spots],
    }


def build_offline_artifact(
    variant: str = "leduc",
    iterations: int = 2000,
    max_spots: int = 48,
    n_spots: int = 6,
    run_path=None,
) -> str:
    """Build the full before/after Markdown artifact offline (needs OpenSpiel).

    Runs CFR to reconstruct the collapsed policy and its live exploitability, loads
    the recorded run metrics, and renders the two together. Credential-free.
    """
    analysis, run = _build_offline_dicts(variant, iterations, max_spots, run_path)
    return render_before_after(analysis, run, n_spots=n_spots)


def build_offline_payload(
    variant: str = "leduc",
    iterations: int = 2000,
    max_spots: int = 48,
    n_spots: int = 6,
    run_path=None,
) -> dict:
    """Build the before/after finding as a JSON payload offline (needs OpenSpiel).

    The machine-readable twin of `build_offline_artifact`: same reconstruction,
    same credential-free path, shaped for programs instead of readers.
    """
    analysis, run = _build_offline_dicts(variant, iterations, max_spots, run_path)
    return build_payload(analysis, run, n_spots=n_spots)


def _build_offline_dicts(variant, iterations, max_spots, run_path):
    """Shared offline reconstruction: CFR-rebuild the collapsed policy and load
    the recorded run, returning both as plain dicts. The single OpenSpiel-touching
    step behind both offline entry points."""
    from ..interface.types import GameVariant
    from .policies import build_analysis
    from .data import load_recorded_run

    analysis = build_analysis(
        GameVariant(variant), iterations=iterations, max_spots=max_spots
    )
    run = load_recorded_run(run_path)
    return analysis.to_dict(), run.to_dict()
