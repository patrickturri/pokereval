"""Independent exact best-response exploitability — a metric cross-check.

Credential-free (no API keys, no Tinker account; OpenSpiel + CFR only). Measures
a panel of policies with the independent oracle in
``pokereval.solver.best_response`` — a second implementation of exploitability
that never builds an OpenSpiel ``TabularPolicy`` and never calls its
exploitability module, so it cannot inherit the standard bridge's action-indexing
subtlety (see ``docs/exact-best-response.md``).

    python scripts/exact_best_response.py            # kuhn + leduc
    python scripts/exact_best_response.py --variant leduc
    python scripts/exact_best_response.py --out docs/assets/exact-best-response.json
"""

import argparse
import json

from pokereval.interface.types import GameVariant
from pokereval.engine.kuhn_leduc import load_game
from pokereval.solver.nash import solve_nash
from pokereval.solver import best_response as br


def _uniform(info_state, legal):
    return {a: 1.0 / len(legal) for a in legal}


def _first_legal(info_state, legal):
    chosen = min(legal)
    return {a: (1.0 if a == chosen else 0.0) for a in legal}


def _nash_policy(nash):
    def fn(info_state, legal):
        row = nash.policy_for_key(info_state)
        return {a: float(row[a]) for a in legal}
    return fn


def measure(variant: GameVariant) -> dict:
    game = load_game(variant)
    nash = solve_nash(game, 600, method="cfr+")
    panel = {
        "nash": _nash_policy(nash),
        "uniform_random": _uniform,
        "first_legal_action (collapsed)": _first_legal,
    }
    return {name: br.exploitability(game, pol) for name, pol in panel.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["kuhn", "leduc", "both"], default="both")
    ap.add_argument("--out", help="optional JSON path for the measured table")
    args = ap.parse_args()

    variants = (
        [GameVariant.KUHN, GameVariant.LEDUC]
        if args.variant == "both"
        else [GameVariant(args.variant)]
    )

    results = {}
    for variant in variants:
        table = measure(variant)
        results[variant.value] = table
        print(f"\n{variant.value} — exact exploitability (independent oracle):")
        for name, val in table.items():
            print(f"  {name:34s} {val:.6f}")

    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
