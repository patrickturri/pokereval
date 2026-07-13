"""Render the tabular self-play convergence curve as a committed SVG artifact.

Credential-free (no API keys, no Tinker): runs the offline tabular self-play
loop with periodic exploitability sampling of the time-average policy, then
writes an SVG line chart plus a Markdown summary. The chart is the design spec's
defensible claim — *exploitability vs CFR drops across refreshes* — made visible
as a trajectory rather than two endpoints.

    python scripts/selfplay_curve.py                       # default: 400 steps, every 20
    python scripts/selfplay_curve.py --steps 800 --every 20 --out docs/assets/curve.svg
    python scripts/selfplay_curve.py --print-md            # also echo the Markdown table

Deterministic at a fixed seed; ~30-60s on CPU depending on --steps.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

from pokereval.interface.types import GameVariant
from pokereval.synth.generator import build_labeled_spots
from pokereval.rl.dataset import split_spots
from pokereval.rl.config import RLConfig
from pokereval.rl.selfplay.tabular import tabular_selfplay_train
from pokereval.rl.selfplay.curve_svg import render_curve_svg

DEFAULT_OUT = Path("docs/assets/selfplay-tabular-curve.svg")


def build_curve(steps: int, every: int, iterations: int, seed: int):
    """Run the tabular loop and return ``(SelfPlayResult, cfg)``."""
    variant = GameVariant.LEDUC
    spots = build_labeled_spots(variant, iterations=iterations)
    train, eval_spots = split_spots(spots, 0.2, seed)
    all_spots = list(train) + list(eval_spots)
    cfg = dataclasses.replace(
        RLConfig(), variant="leduc", num_steps=steps, deals_per_step=16,
        hands_per_deal=10, learning_rate=0.3, temperature=1.0,
        opponent_refresh_every=10, eval_samples=32, eval_curve_every=every, seed=seed,
    )
    result = tabular_selfplay_train(cfg, all_spots, eval_spots)
    return result, cfg


def curve_markdown(result) -> str:
    rows = ["| step | mixed exploitability |", "|---|---|"]
    if result.before is not None:
        rows.append(f"| start (uniform) | {result.before.mixed_exploitability:.3f} |")
    for p in result.eval_curve:
        rows.append(f"| {p.step + 1} | {p.report.mixed_exploitability:.3f} |")
    return "\n".join(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--every", type=int, default=20, help="Curve sample cadence (steps).")
    ap.add_argument("--iterations", type=int, default=1000, help="CFR iterations for eval spots.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--print-md", action="store_true", help="Echo the Markdown table too.")
    args = ap.parse_args()

    result, _cfg = build_curve(args.steps, args.every, args.iterations, args.seed)

    # Prepend the uniform start so the descent is anchored at step 0.
    steps = [0] + [p.step + 1 for p in result.eval_curve]
    expl = [result.before.mixed_exploitability] + [
        p.report.mixed_exploitability for p in result.eval_curve
    ]
    svg = render_curve_svg(steps, expl)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(svg)

    start = result.before.mixed_exploitability
    end = result.after.mixed_exploitability
    print(f"[selfplay-curve] wrote {args.out}")
    print(f"[selfplay-curve] mixed exploitability: {start:.3f} (uniform) -> {end:.3f} (average)")
    print(f"[selfplay-curve] {len(result.eval_curve)} curve points over {args.steps} steps")
    if args.print_md:
        print()
        print(curve_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
