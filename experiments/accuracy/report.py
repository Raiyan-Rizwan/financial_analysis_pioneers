"""Score every cached method on the pooled walk-forward test set and print markdown tables.

    .venv/bin/python experiments/accuracy/report.py [--ensembles a+b c+d+e]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402

RES = HERE.parents[1] / "results" / "accuracy"
BLOCK = 10  # bootstrap block length in windows; set to 2 x horizon in main()


def block_boot(fn, n_items, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n_items / BLOCK))
    out = []
    for _ in range(n):
        s = rng.integers(0, n_items - BLOCK + 1, nb)
        idx = (s[:, None] + np.arange(BLOCK)).ravel()[:n_items]
        v = fn(idx)
        if v is not None:
            out.append(v)
    return np.percentile(out, [2.5, 97.5])


def score(y, p, folds_mask):
    pred = (p >= 0.5).astype(int)
    up = np.full_like(y, int(y.mean() >= 0.5))  # best constant guess (always-up for direction)
    hit, hit_up = (pred == y).astype(float), (up == y).astype(float)
    auc = roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5
    auc_ci = block_boot(lambda i: roc_auc_score(y[i], p[i]) if len(np.unique(y[i])) == 2 and len(np.unique(p[i])) > 1
                        else 0.5, len(y))
    dacc = hit.mean() - hit_up.mean()
    dacc_ci = block_boot(lambda i: hit[i].mean() - hit_up[i].mean(), len(y))
    wins = sum(hit[m].mean() > hit_up[m].mean() for m in folds_mask)
    fold_auc = [roc_auc_score(y[m], p[m]) for m in folds_mask
                if len(np.unique(y[m])) == 2 and len(np.unique(p[m])) > 1]
    fold_auc = np.mean(fold_auc) if fold_auc else 0.5
    return dict(acc=hit.mean(), dacc=dacc, dacc_lo=dacc_ci[0], dacc_hi=dacc_ci[1],
                bal=balanced_accuracy_score(y, pred), auc=auc, auc_lo=auc_ci[0], auc_hi=auc_ci[1],
                up_share=pred.mean(), wins=wins, fold_auc=fold_auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ensembles", nargs="*", default=[])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--target", default="up", choices=D.TARGETS)
    args = ap.parse_args()
    suffix = ("" if args.horizon == 5 else f"_h{args.horizon}") + ("" if args.target == "up" else f"_{args.target}")
    global BLOCK
    BLOCK = 2 * args.horizon
    d = D.load(args.horizon, args.target)
    fs = D.folds(d["meta"])
    test_idx = np.load(RES / f"test_idx{suffix}.npy")
    y = d["y"][test_idx]
    bounds = np.cumsum([0] + [len(f["test"]) for f in fs])
    folds_mask = [np.arange(len(y))[a:b] for a, b in zip(bounds[:-1], bounds[1:])]

    preds = {p.stem: np.load(p) for p in sorted((RES / f"preds{suffix}").glob("*.npy"))}
    for e in args.ensembles:
        preds["ens:" + e] = np.mean([preds[k] for k in e.split("+")], axis=0)
    names = args.only or list(preds)

    print(f"Pooled test: {len(y)} windows, {len(fs)} folds, {y.mean():.1%} up\n")
    print("| method | accuracy | Δ vs best constant [95% CI] | balanced acc | AUC [95% CI] | within-fold AUC | pred up | folds beating constant |")
    print("|---|---|---|---|---|---|---|---|")
    for k in names:
        s = score(y, preds[k], folds_mask)
        print(f"| {k} | {s['acc']:.3f} | {s['dacc']:+.3f} [{s['dacc_lo']:+.3f}, {s['dacc_hi']:+.3f}] | {s['bal']:.3f} | "
              f"{s['auc']:.3f} [{s['auc_lo']:.3f}, {s['auc_hi']:.3f}] | {s['fold_auc']:.3f} | {s['up_share']:.2f} | {s['wins']}/{len(fs)} |")


if __name__ == "__main__":
    main()
