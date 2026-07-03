"""Render the tabular self-play exploitability curve as a committed SVG artifact.

Credential-free (no API keys, no Tinker): runs the offline tabular self-play loop
(``rl.selfplay.tabular``), which records the mixed exploitability of the
time-average policy every ``eval_every`` steps, then draws that descent to a
standalone SVG via ``rl.selfplay.curve`` (no matplotlib dependency).

    python scripts/selfplay_curve.py                       # default config → SVG + JSON
    python scripts/selfplay_curve.py --steps 300 --deals 12 --hands 8

The result is the Phase-3 money shot: exploitability *descending* over self-play
iterations — the inverse of the Phase-2 RLVR collapse. Regenerates from a clean
clone with nothing beyond `.[all]`.
"""

import argparse
import dataclasses
import json

from pokereval.interface.types import GameVariant
from pokereval.synth.generator import build_labeled_spots
from pokereval.rl.dataset import split_spots
from pokereval.rl.config import RLConfig
from pokereval.rl.selfplay.tabular import tabular_selfplay_train
from pokereval.rl.selfplay.curve import render_curve_svg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="leduc")
    ap.add_argument("--iterations", type=int, default=1000, help="CFR iters for eval labels")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--deals", type=int, default=12)
    ap.add_argument("--hands", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--refresh-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--eval-samples", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--svg-out", default="docs/assets/selfplay-exploitability-curve.svg")
    ap.add_argument("--json-out", default="docs/assets/selfplay-exploitability-curve.json")
    args = ap.parse_args()

    variant = GameVariant(args.variant)
    print(f"[1/3] building CFR-labeled eval spots ({args.iterations} iters)…", flush=True)
    spots = build_labeled_spots(variant, args.iterations)
    train, eval_spots = split_spots(spots, 0.2, args.seed)
    all_spots = list(train) + list(eval_spots)

    cfg = dataclasses.replace(
        RLConfig(), variant=args.variant, num_steps=args.steps,
        deals_per_step=args.deals, hands_per_deal=args.hands, learning_rate=args.lr,
        opponent_refresh_every=args.refresh_every, eval_every=args.eval_every,
        eval_samples=args.eval_samples, temperature=1.0, seed=args.seed,
    )

    print(f"[2/3] running tabular self-play ({args.steps} steps)…", flush=True)
    result = tabular_selfplay_train(
        cfg, all_spots, eval_spots,
        logger=lambda d: print(
            f"  step {d['step']:>4}  mean_return={d['mean_return']:+.3f}"
            + (f"  expl={d['mixed_exploitability']:.3f}" if "mixed_exploitability" in d else ""),
            flush=True,
        ),
    )

    steps = [p.step for p in result.eval_curve]
    expl = [p.report.mixed_exploitability for p in result.eval_curve]
    before = result.before.mixed_exploitability
    after = result.after.mixed_exploitability

    print(f"[3/3] writing artifact → {args.svg_out}", flush=True)
    svg = render_curve_svg(steps, expl, before=before)
    with open(args.svg_out, "w") as f:
        f.write(svg)

    payload = {
        "config": dataclasses.asdict(cfg),
        "before_mixed_exploitability": before,
        "after_mixed_exploitability": after,
        "curve": [
            {"step": p.step, "mixed_exploitability": p.report.mixed_exploitability,
             "exploitability": p.report.exploitability}
            for p in result.eval_curve
        ],
    }
    with open(args.json_out, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"done: exploitability {before:.2f} (uniform) → {after:.2f} (self-play) "
        f"over {args.steps} steps",
        flush=True,
    )


if __name__ == "__main__":
    main()
