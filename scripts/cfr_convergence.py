"""Measure and plot CFR / CFR+ convergence to Nash (credential-free, offline).

Runs both regret-minimization methods on Kuhn and Leduc, records the
exploitability-vs-iterations curve for each, computes how many fewer iterations
CFR+ needs to reach a target exploitability, and writes:

  docs/assets/cfr-convergence.json                 (all curves + speedups)
  docs/assets/cfr-convergence-kuhn.svg             (log-log curve, Kuhn)
  docs/assets/cfr-convergence-leduc.svg            (log-log curve, Leduc)

Usage:
  python scripts/cfr_convergence.py                # default schedule, both variants
  python scripts/cfr_convergence.py --schedule 1,2,4,8,16,32,64,128,256,512

No API keys, no Tinker account — just OpenSpiel + the CFR solver.
"""

from __future__ import annotations

import argparse
import json
import os

from pokereval.interface.types import GameVariant
from pokereval.solver.convergence import (
    DEFAULT_SCHEDULE,
    convergence_curve,
    iterations_to_target,
    render_convergence_svg,
    speedup_to_target,
)

# Per-variant exploitability targets both methods reach within the default
# schedule, chosen near (but above) each variant's resolvable floor so the
# CFR/CFR+ iteration gap is well-defined.
TARGETS = {GameVariant.KUHN: 0.005, GameVariant.LEDUC: 0.05}

ASSETS = os.path.join(os.path.dirname(__file__), "..", "docs", "assets")


def _curve_json(curve) -> list[dict]:
    return [{"iterations": p.iterations, "exploitability": p.exploitability} for p in curve]


def run(schedule: tuple[int, ...]) -> dict:
    os.makedirs(ASSETS, exist_ok=True)
    payload: dict = {"schedule": list(schedule), "variants": {}}

    for variant in (GameVariant.KUHN, GameVariant.LEDUC):
        cfr = convergence_curve(variant, "cfr", schedule)
        cfrp = convergence_curve(variant, "cfr+", schedule)
        target = TARGETS[variant]
        speedup = speedup_to_target(cfr, cfrp, target)

        payload["variants"][variant.value] = {
            "target": target,
            "cfr": _curve_json(cfr),
            "cfr_plus": _curve_json(cfrp),
            "iters_to_target": {
                "cfr": iterations_to_target(cfr, target),
                "cfr_plus": iterations_to_target(cfrp, target),
            },
            "cfr_plus_speedup": speedup,
        }

        svg = render_convergence_svg(
            {"CFR": cfr, "CFR+": cfrp},
            title=f"CFR vs CFR+ convergence — {variant.value.capitalize()}",
        )
        svg_path = os.path.join(ASSETS, f"cfr-convergence-{variant.value}.svg")
        with open(svg_path, "w") as f:
            f.write(svg)

        floor = cfr[-1].exploitability
        print(f"== {variant.value} (target expl <= {target}) ==")
        print(f"  CFR    reaches target at {iterations_to_target(cfr, target)} iters")
        print(f"  CFR+   reaches target at {iterations_to_target(cfrp, target)} iters")
        print(f"  CFR+ speedup: {speedup:.1f}x" if speedup else "  CFR+ speedup: n/a")
        print(f"  final CFR exploitability @ {schedule[-1]} iters: {floor:.6f}")
        print(f"  wrote {os.path.relpath(svg_path)}")

    json_path = os.path.join(ASSETS, "cfr-convergence.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {os.path.relpath(json_path)}")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--schedule",
        default=",".join(str(x) for x in DEFAULT_SCHEDULE),
        help="comma-separated, strictly-increasing iteration checkpoints",
    )
    args = ap.parse_args()
    schedule = tuple(int(x) for x in args.schedule.split(","))
    run(schedule)


if __name__ == "__main__":
    main()
