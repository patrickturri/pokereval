"""Measure how much of a Leduc showdown reward is *card luck* vs. *decision quality*.

Credential-free, solver-free, no Tinker account. This quantifies the Phase-3
design's central credit-assignment decision — the deal-conditioned GRPO baseline
(group = G hands replayed from the *same* cards) — by decomposing the variance of
showdown returns via the law of total variance:

    Var(return) = between-deal (card luck)  +  within-deal (decision quality)

The deal-conditioned advantage subtracts the per-deal mean, so it carries only
the within-deal term; a naive pooled baseline carries the full variance. The
ratio is the variance reduction deal-conditioning buys. See
``docs/design/deal-conditioned-credit.md``.

Usage:
    python scripts/credit_assignment.py                       # print the table
    python scripts/credit_assignment.py --out docs/assets/credit-assignment.json
    python scripts/credit_assignment.py --n-deals 400 --hands 16 --variant leduc
"""
import argparse
import dataclasses
import json

from pokereval.interface.types import GameVariant
from pokereval.rl.selfplay.credit import measure_credit_assignment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="leduc", choices=["kuhn", "leduc"])
    ap.add_argument("--n-deals", type=int, default=400, help="distinct deals sampled")
    ap.add_argument("--hands", type=int, default=16, help="replays per deal (group size G)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the stats as JSON to this path")
    args = ap.parse_args()

    stats = measure_credit_assignment(
        GameVariant(args.variant),
        n_deals=args.n_deals,
        hands_per_deal=args.hands,
        temperature=args.temperature,
        seed=args.seed,
    )

    print(f"Credit assignment — {args.variant} (uniform self-play, no solver, no account)")
    print(f"  deals={stats.n_deals}  hands/deal={args.hands}  total hands={stats.total_hands}")
    print(f"  total return variance ...................... {stats.total_var:8.4f}")
    print(f"    between-deal (card luck) ................. {stats.between_deal_var:8.4f}"
          f"   ({stats.card_luck_fraction:5.1%})")
    print(f"    within-deal  (decision quality) ......... {stats.within_deal_var:8.4f}"
          f"   ({1 - stats.card_luck_fraction:5.1%})")
    print(f"  deal-conditioning variance reduction ...... {stats.variance_reduction_factor:8.2f}x")
    print()
    print("  → A pooled baseline lets ~{:.0%} of the learning signal be card luck the".format(
        stats.card_luck_fraction))
    print("    agent never chose. Deal-conditioning subtracts the per-deal mean and")
    print("    removes it, isolating decision quality (law of total variance).")

    if args.out:
        payload = dict(dataclasses.asdict(stats))
        payload["variant"] = args.variant
        payload["hands_per_deal"] = args.hands
        payload["seed"] = args.seed
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"\n[wrote {args.out}]")


if __name__ == "__main__":
    main()
