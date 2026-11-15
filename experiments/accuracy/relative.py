"""Relative-direction target: does a stock beat the equal-weight Mag 7 index over the next 5 trading days?

One row per (window, stock), same walk-forward folds as run.py. Removing the market-wide move takes away the up-drift
that made absolute direction unbeatable; the base rate is close to 50%.

Methods
  majority          training majority class
  reversal5         rule: a stock beats the index iff it lagged the index over the last 5 days (short-term reversal)
  momentum60        rule: a stock beats the index iff it led the index over the last 60 days
  pooled_lr_rel     logistic regression on the stock's returns/vol/MA gaps relative to the index + stock one-hot
  pooled_hgb_rel    gradient boosting on the same features

    .venv/bin/python experiments/accuracy/relative.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
from run import LR_GRID, HGB_GRID, make_lr, make_hgb, select_fit  # noqa: E402

COLS = ["ret5", "ret20", "ret60", "vol20", "ma50gap", "ma200gap"]


def build(d):
    m = d["market"]
    rows = []
    for s, t in enumerate(D.MAG7):
        own = d["stock"][t]
        rel = pd.DataFrame({f"rel_{c}": own[f"own_{c}"] - m[f"mag7_{c}"] for c in COLS})
        rel["vix_level"], rel["dispersion20"] = m["vix_level"], m["dispersion20"]
        for k, t2 in enumerate(D.MAG7):
            rel[f"is_{t2}"] = float(k == s)
        rel["window"], rel["stock"] = np.arange(len(rel)), s
        rows.append(rel)
    return pd.concat(rows, ignore_index=True)


def main():
    d = D.load(5, "up")
    fs = D.folds(d["meta"])
    # Relative label needs actual forward returns of each stock and of the index
    from run_ideas import MAG7, YAHOO
    scaled_index = d["meta"].window_end
    adj = pd.concat({t: pd.read_csv(YAHOO / f"{t}_ohlcv.csv", parse_dates=["date"], index_col="date")["Adj Close"]
                     for t in MAG7}, axis=1)
    idx = pd.read_csv(YAHOO / "MAG7_equal_weight_index.csv", parse_dates=["date"], index_col="date")["index_level"]
    dates = adj.index
    pos = dates.get_indexer(scaled_index)
    assert (pos >= 0).all()
    fwd_s = adj.to_numpy()[pos + 5] / adj.to_numpy()[pos] - 1
    fwd_i = idx.reindex(dates).to_numpy()[pos + 5] / idx.reindex(dates).to_numpy()[pos] - 1
    assert np.allclose(fwd_i, d["meta"].fwd_return), "index forward return mismatch"

    df = build(d)
    y = (fwd_s - fwd_i[:, None] > 0).T.ravel().astype(np.int64)  # stock-major, matches build()
    feats = [c for c in df.columns if c not in ("window", "stock")]
    X = df[feats].to_numpy()
    w = df["window"].to_numpy()

    preds = {k: [] for k in ["majority", "reversal5", "momentum60", "pooled_lr_rel", "pooled_hgb_rel"]}
    ys, fold_of = [], []
    for k, f in enumerate(fs):
        tr, va, te = (np.flatnonzero(np.isin(w, f[s])) for s in ("train", "val", "test"))
        ys.append(y[te])
        fold_of.append(np.full(len(te), k))
        preds["majority"].append(np.full(len(te), float(y[tr].mean() >= 0.5)))
        preds["reversal5"].append((df["rel_ret5"].to_numpy()[te] < 0).astype(float))
        preds["momentum60"].append((df["rel_ret60"].to_numpy()[te] > 0).astype(float))
        preds["pooled_lr_rel"].append(select_fit(make_lr, LR_GRID, X[tr], y[tr], X[va], y[va], X[te])[0])
        preds["pooled_hgb_rel"].append(select_fit(make_hgb, HGB_GRID, X[tr], y[tr], X[va], y[va], X[te])[0])
    y = np.concatenate(ys)
    fold_of = np.concatenate(fold_of)
    const = int(y.mean() >= 0.5)
    print(f"Relative target: {len(y)} (window, stock) test rows, {y.mean():.1%} beat the index\n")
    print("| method | accuracy | Δ vs best constant | balanced acc | AUC | within-fold AUC | folds beating constant |")
    print("|---|---|---|---|---|---|---|")
    for k, p in preds.items():
        p = np.concatenate(p)
        hit = (p >= 0.5) == y
        base = y == const
        auc = roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5
        fa = np.mean([roc_auc_score(y[fold_of == i], p[fold_of == i]) if len(np.unique(p[fold_of == i])) > 1 else 0.5
                      for i in range(len(fs))])
        wins = sum(hit[fold_of == i].mean() > base[fold_of == i].mean() for i in range(len(fs)))
        print(f"| {k} | {hit.mean():.3f} | {hit.mean() - base.mean():+.3f} | "
              f"{balanced_accuracy_score(y, (p >= 0.5).astype(int)):.3f} | {auc:.3f} | {fa:.3f} | {wins}/{len(fs)} |")


if __name__ == "__main__":
    main()
