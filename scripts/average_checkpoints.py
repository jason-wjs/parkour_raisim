#!/usr/bin/env python
"""Weight-average actor checkpoints ("model soup") into one exportable checkpoint.

The released teacher (S1) is 0.85 * teacher@4200 + 0.15 * teacher_refine@4600:

    scripts/run.sh scripts/average_checkpoints.py --out runs/teacher_soup.pt \\
        runs/teacher/model_4200.pt runs/teacher_refine/model_4600.pt --weights 0.85 0.15

The output keeps only ``{actor, cfg, iteration}`` (cfg from the first input, iteration = weighted mean), which
``scripts/export.py``, ``scripts/benchmark.py`` and ``algo.teacher_path`` accept directly.
"""

import argparse
from pathlib import Path

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="per-checkpoint weights (default: uniform)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    weights = args.weights or [1.0] * len(args.checkpoints)
    if len(weights) != len(args.checkpoints):
        raise SystemExit("--weights must match the number of checkpoints")
    weights = [w / sum(weights) for w in weights]

    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in args.checkpoints]
    actors = [c["actor"] for c in ckpts]
    if any(a.keys() != actors[0].keys() for a in actors):
        raise SystemExit("checkpoints have different actor architectures")
    soup = {k: sum(w * a[k].float() for w, a in zip(weights, actors)).to(actors[0][k].dtype)
            if actors[0][k].is_floating_point() else actors[0][k] for k in actors[0]}
    iteration = round(sum(w * int(c["iteration"]) for w, c in zip(weights, ckpts)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": soup, "cfg": ckpts[0]["cfg"], "iteration": iteration}, args.out)
    print(f"Wrote {args.out} (iteration {iteration}, weights {[round(w, 4) for w in weights]})")


if __name__ == "__main__":
    main()
