"""Linear + image combinations: does adding an image model to a linear model help, out of sample?

For every (linear model, image model) pair with saved walk-forward predictions, three combinations:
  avg     50/50 average of the two probabilities (no fitting)
  blend   p = a * p_linear + (1 - a) * p_image, with a in {0, 0.1, ..., 1} chosen on all EARLIER folds' test predictions
          (walk-forward stacking: fold k only sees folds < k; the first fold uses the linear model alone, a = 1)
  stack   logistic regression on [logit p_linear, logit p_image], fit on all earlier folds' test predictions

Joint models trained end to end (hybrid, residual) are in image_models.py; their rows are added here for comparison.
Each row reports AUC, the change against the linear model alone with a paired moving-block bootstrap interval and
one-sided p-value, the average weight the blend put on the image model, and the correlation of the two models' ranks.

    .venv/bin/python experiments/v3/combine.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "v3"))
import beat_logreg as V3  # noqa: E402

D = V3.D
IMG = V3.OUT / "preds_img"

LINEAR = {"lr": "logistic, raw 14x48 window", "lr_vm": "logistic, VIX + index windows",
          "lr_vf_last": "logistic, 8 latest vol values", "lr_feat": "logistic, 33 features",
          "ens_lin": "linear ensemble (lr_feat + har + lr_vm)"}
IMAGE = {"cnn": "GAF CNN (v2)", "cnn_gaf3": "GASF+GADF+MTF CNN (v2)", "img_vf": "vol-series images CNN",
         "img_vm": "VIX + index images CNN", "img_vm_auc": "VIX + index images, 5 seeds",
         "img_vm24_auc": "VIX + index 24x24 images", "img_ens": "image ensemble (img_vm + img_vm_auc + cnn_gaf3)"}
JOINT = {"img_vf_hyb": "joint hybrid (images + latest values, trained together)",
         "img_vf_hyb_auc": "joint hybrid, val-AUC stopping, 5 seeds",
         "img_vf24_hyb_auc": "joint hybrid, 24x24 images",
         "img_vf_resid": "residual: logistic + CNN correction (48x48)",
         "img_vf24_resid": "residual: logistic + CNN correction (24x24)",
         "img_vm_resid": "residual: lr_vm + CNN correction from VIX + index images"}
JOINT_REF = {"img_vm_resid": "lr_vm"}  # everything else is built on lr_vf_last


def get(model, label):
    p = IMG / f"wf__{model}__{label}.npy"
    if p.exists():
        return np.load(p)
    if model in ("ens_lin",):
        return V3.ensembles(label)[model]
    if model == "img_ens":
        return np.mean([get(m, label) for m in ("img_vm", "img_vm_auc", "cnn_gaf3")], axis=0)
    return V3.load_pred(model, label)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fold_ids(label):
    *_, folds = V3.folds_for(label)
    return np.concatenate([np.full(len(f["test"]), k) for k, f in enumerate(folds)])


def walk_forward_combos(y, pl, pi, fid):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    blend, stack, alphas = np.empty_like(pl), np.empty_like(pl), []
    grid = np.linspace(0, 1, 11)
    for k in np.unique(fid):
        cur, past = fid == k, fid < k
        if past.sum() < 200 or len(np.unique(y[past])) < 2:
            a = 1.0
            blend[cur], stack[cur] = pl[cur], pl[cur]
        else:
            losses = [log_loss(y[past], np.clip(a * pl[past] + (1 - a) * pi[past], 1e-6, 1 - 1e-6)) for a in grid]
            a = grid[int(np.argmin(losses))]
            blend[cur] = a * pl[cur] + (1 - a) * pi[cur]
            Z = np.column_stack([logit(pl), logit(pi)])
            m = LogisticRegression(C=1.0).fit(Z[past], y[past])
            stack[cur] = m.predict_proba(Z[cur])[:, 1]
        alphas.append(a)
    return blend, stack, float(1 - np.mean(alphas))


def main():
    rows = []
    for label in ("vol_high", "up"):
        test = V3.test_index(label)
        y = D[f"y_{label}"][test].astype(int)
        fid = fold_ids(label)
        lin = {m: get(m, label) for m in LINEAR if _exists(m, label)}
        img = {m: get(m, label) for m in IMAGE if _exists(m, label)}
        for lm, pl in lin.items():
            base = V3.auc(y, pl)
            rows.append(dict(label=label, linear=lm, image="-", method="linear alone", auc=base))
            for im, pi in img.items():
                blend, stack, w_img = walk_forward_combos(y, pl, pi, fid)
                rho = V3.spearman(pl, pi)
                for meth, p in (("avg 50/50", (pl + pi) / 2), ("blend (past folds)", blend),
                                ("stack (past folds)", stack)):
                    d, lo, hi, pv = V3.paired_auc_boot(y, p, pl)
                    rows.append(dict(label=label, linear=lm, image=im, method=meth, auc=V3.auc(y, p),
                                     image_auc=V3.auc(y, pi), dAUC_vs_linear=d, lo=lo, hi=hi, p_not_better=pv,
                                     image_weight=w_img if meth.startswith("blend") else np.nan, rank_corr=rho))
        for jm in JOINT:
            if (IMG / f"wf__{jm}__{label}.npy").exists():
                p = np.load(IMG / f"wf__{jm}__{label}.npy")
                rname = JOINT_REF.get(jm, "lr_vf_last")
                ref = lin.get(rname)
                row = dict(label=label, linear=rname, image=jm, method="joint model", auc=V3.auc(y, p))
                if ref is not None:
                    d, lo, hi, pv = V3.paired_auc_boot(y, p, ref)
                    row.update(dAUC_vs_linear=d, lo=lo, hi=hi, p_not_better=pv)
                be = IMG / f"best_epochs__{jm}__{label}.npy"
                if be.exists():
                    row["image_weight"] = float((np.load(be) >= 0).mean())  # share of fold-seeds keeping the CNN
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(V3.OUT / "combinations.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_rows", 500)
    print(df.round(3).to_string(index=False))


def _exists(m, label):
    try:
        get(m, label)
        return True
    except (FileNotFoundError, KeyError):
        return False


if __name__ == "__main__":
    main()
