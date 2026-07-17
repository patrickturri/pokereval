"""Reproduce PokerEval's headline numbers from the CFR solver — credential-free.

Every figure in the README's headline finding and its two methodology call-outs
is recomputed live and checked against the value the README asserts. No API keys,
no Tinker account: just the solver.

    python scripts/reproduce.py                 # all claims (Kuhn + Leduc)
    python scripts/reproduce.py --scope kuhn    # fast Kuhn-only subset
    python scripts/reproduce.py --format json    # machine-readable results

Exits non-zero if any claim fails to reproduce within tolerance, so it doubles
as a regression guard (wire it into CI or run it before trusting the README).
"""
import argparse
import sys

from pokereval.eval.reproduce import reproduce_all, render_report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope", choices=["kuhn", "leduc", "all"], default="all",
        help="Which variant's claims to check (kuhn is fast; default: all).",
    )
    parser.add_argument(
        "--iterations", type=int, default=2000,
        help="CFR iterations for the solver (default: 2000).",
    )
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args(argv)

    try:
        results = reproduce_all(scope=args.scope, iterations=args.iterations)
    except ImportError as exc:  # pyspiel missing
        print(f"[reproduce] needs OpenSpiel: pip install -e '.[openspiel]' ({exc})")
        return 2

    if args.format == "json":
        import json

        print(json.dumps(
            [
                {
                    "key": r.key, "claim": r.claim, "quantity": r.quantity,
                    "actual": r.actual, "expected": r.expected, "tol": r.tol,
                    "ok": r.ok,
                }
                for r in results
            ],
            indent=2,
        ))
    else:
        print(render_report(results))

    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
