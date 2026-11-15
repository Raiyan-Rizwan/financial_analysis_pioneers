"""Selective prediction: only make the most confident calls and report accuracy against coverage.

Confidence is |p - 0.5|. The cutoff for fold k is a quantile of the confidences the same method produced on
folds 1..k-1 (all strictly earlier in time), so nothing about the test fold is used to pick it. Fold 1 has no
history and is skipped. Each selected day is compared with what the best constant guess would have scored on the
same days, so a model can't look good just by picking days when the market happened to rise.

    .venv/bin/python experiments/accuracy/selective.py [--target up] [--methods a b c]
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402

RES = HERE.parents[1] / "results" / "accuracy"
COVERAGES = [0.1, 0.2, 0.3, 0.5, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="up", choices=D.TARGETS)
    ap.add_argument("--methods", nargs="*")
    args = ap.parse_args()
    suffix = "" if args.target == "up" else f"_{args.target}"
    d = D.load(5, args.target)
    fs = D.folds(d["meta"])
    y = d["y"][np.load(RES / f"test_idx{suffix}.npy")]
    sizes = [len(f["test"]) for f in fs]
    bounds = np.cumsum([0] + sizes)
    const = int(y.mean() >= 0.5)
    names = args.methods or sorted(p.stem for p in (RES / f"preds{suffix}").glob("*.npy"))

    print(f"target {args.target}; folds 2-{len(fs)} ({bounds[-1] - bounds[1]} windows); constant guess = {const}\n")
    head = " | ".join(f"top {int(c * 100)}%" for c in COVERAGES)
    print(f"| method | {head} |")
    print("|---|" + "---|" * len(COVERAGES))
    for name in names:
        p = np.load(RES / f"preds{suffix}" / f"{name}.npy")
        conf = np.abs(p - 0.5)
        cells = []
        for cov in COVERAGES:
            sel = []
            for k in range(1, len(fs)):
                a, b = bounds[k], bounds[k + 1]
                cut = -np.inf if cov >= 1 else np.quantile(conf[:a], 1 - cov)
                sel.append(np.arange(a, b)[conf[a:b] >= cut])
            sel = np.concatenate(sel)
            if len(sel) == 0:
                cells.append("—")
                continue
            acc = ((p[sel] >= 0.5) == y[sel]).mean()
            base = (y[sel] == const).mean()
            cells.append(f"{acc:.3f} vs {base:.3f} (n={len(sel)}, {(p[sel] < 0.5).mean():.0%} down)")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\nEach cell: model accuracy on the selected days vs the constant guess on the same days "
          "(n = days selected, % of selected calls that are 'down'/'0').")


if __name__ == "__main__":
    main()
