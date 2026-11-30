"""v3: can anything beat logistic regression? Same v2 dataset, same 15 purged walk-forward folds (2019-07 -> 2026-10),
so every number is directly comparable with results/v2/<dataset>/RESULTS.md.

Experiments
  A  engineered features (momentum, realised vol, VIX, VRP, rates, credit, dispersion, correlation, breadth)
     with logistic regression, gradient boosting (HGB) and random forest, on `up` and `vol_high`
  B  1D sequence models on the raw 14 x 48 windows (temporal CNN, GRU), 3 seeds averaged
  C  fixed-weight ensembles, including "does adding an image model to a linear model help?"
  D  regression on the 5-day return, scored by information coefficient (IC)
  E  cross-sectional task: which Mag 7 stocks beat the index over the next 5 days (pooled panel model)
  F  economics: volatility-timed exposure to the index from the vol_high model; long-short from task E
  G  significance: paired moving-block bootstrap of AUC differences against the reference models

Leakage rules: every feature at decision day t uses closes up to and including t only; hyperparameters are chosen
on each fold's validation block (log-loss), then the model is refit on train+val; nothing is tuned on test.

    .venv/bin/python experiments/v3/beat_logreg.py           # run everything (cached per model) + report
    .venv/bin/python experiments/v3/beat_logreg.py report    # rebuild tables and figures from cached predictions
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
import benchmarks as B  # noqa: E402  (loads the v2 dataset as B.D)

from marketvision.data import align as A  # noqa: E402
from marketvision.data import cv, sources, weights  # noqa: E402
from marketvision.data.config import MAG7  # noqa: E402

warnings.filterwarnings("ignore")
D, CFG = B.D, B.CFG
OUT = ROOT / "results" / "v3"
PRED = OUT / "preds"
FIG = OUT / "figures"
V2PRED = B.PRED
SEEDS = [490, 491, 492]
H = CFG.horizon

LEVELS, _ = A.align(sources.load_all(), CFG)


# ======================================================================= features

def rsi(px, n=14):
    d = px.diff()
    up, dn = d.clip(lower=0).rolling(n).mean(), (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def market_features(lv):
    """One row per calendar day; only data up to that day's close."""
    f = {}
    px = lv["MAG7"]
    lp = np.log(px)
    r = lp.diff()
    for h in (1, 5, 20, 60, 120):
        f[f"mom{h}"] = lp.diff(h)
    for h in (5, 20, 60):
        f[f"rv{h}"] = r.rolling(h).std() * np.sqrt(252)
    f["rv_ratio"] = f["rv5"] / f["rv60"]
    f["abs1"] = r.abs()
    f["dd252"] = px / px.rolling(252, min_periods=126).max() - 1
    f["ma50"] = px / px.rolling(50).mean() - 1
    f["ma200"] = px / px.rolling(200, min_periods=126).mean() - 1
    f["rsi14"] = rsi(px)
    vix = lv["VIX"]
    f["vix"] = np.log(vix)
    f["vix_chg5"] = np.log(vix).diff(5)
    f["vix_rel"] = np.log(vix / vix.rolling(252, min_periods=126).median())
    f["vrp"] = vix / 100 - f["rv20"]
    f["tnx"] = lv["TNX"]
    f["curve"] = lv["TNX"] - lv["IRX"]
    f["tnx_chg20"] = lv["TNX"].diff(20)
    f["curve_chg20"] = f["curve"].diff(20)
    f["dxy20"] = np.log(lv["DXY"]).diff(20)
    f["hyg20"] = np.log(lv["HYG"]).diff(20)
    f["hyg_rv20"] = np.log(lv["HYG"]).diff().rolling(20).std() * np.sqrt(252)
    st = lv[list(MAG7)]
    sr = np.log(st).diff()
    f["disp5"] = np.log(st).diff(5).std(axis=1)
    f["disp20"] = np.log(st).diff(20).std(axis=1)
    f["corr60"] = sr.rolling(60).corr(r).mean(axis=1)
    f["breadth50"] = (st / st.rolling(50).mean() > 1).mean(axis=1)
    f["mspr"] = lv["MSPR"]
    f["dow"] = pd.Series(lv.index.dayofweek, index=lv.index).astype(float)
    return pd.DataFrame(f, index=lv.index).replace([np.inf, -np.inf], np.nan)


MF = market_features(LEVELS)
FEAT = MF.to_numpy()[D["t"]]          # (2158, n_features), aligned with the v2 samples
FEAT_NAMES = list(MF.columns)


# ======================================================================= models

def _clip(p):
    return np.clip(p, 1e-6, 1 - 1e-6)


def tune_refit(makers, xtr, ytr, xva, yva, xte, regression=False):
    """Pick the maker with the best validation loss, refit it on train+val, predict test."""
    from sklearn.metrics import log_loss, mean_squared_error
    best, best_m = np.inf, None
    for mk in makers:
        m = mk().fit(xtr, ytr)
        loss = mean_squared_error(yva, m.predict(xva)) if regression else \
            log_loss(yva, _clip(m.predict_proba(xva)[:, 1]), labels=[0, 1])
        if loss < best:
            best, best_m = loss, mk
    m = best_m().fit(np.vstack([xtr, xva]), np.concatenate([ytr, yva]))
    return m.predict(xte) if regression else m.predict_proba(xte)[:, 1]


def makers(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        return [lambda c=c: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                          LogisticRegression(C=c, max_iter=5000)) for c in (0.001, 0.01, 0.1, 1.0)]
    if kind == "enet":
        return [lambda c=c, l1=l1: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                                 LogisticRegression(C=c, penalty="elasticnet", solver="saga",
                                                                    l1_ratio=l1, max_iter=5000))
                for c in (0.01, 0.1, 1.0) for l1 in (0.2, 0.8)]
    if kind == "hgb":
        return [lambda d=d, lr=lr: HistGradientBoostingClassifier(max_depth=d, learning_rate=lr, max_iter=200,
                                                                  min_samples_leaf=80, l2_regularization=1.0,
                                                                  random_state=0)
                for d in (2, 3) for lr in (0.02, 0.05)]
    if kind == "rf":
        return [lambda leaf=leaf: RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=leaf,
                                                         max_features=0.3, n_jobs=-1, random_state=0)
                for leaf in (25, 75)]
    if kind == "ridge":
        return [lambda a=a: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=a))
                for a in (1.0, 10.0, 100.0, 1000.0)]
    if kind == "hgbr":
        return [lambda d=d: HistGradientBoostingRegressor(max_depth=d, learning_rate=0.03, max_iter=200,
                                                          min_samples_leaf=80, l2_regularization=1.0, random_state=0)
                for d in (2, 3)]
    raise ValueError(kind)


# ---- 1D sequence models on the raw windows (n, 14, 48)

def make_seq(kind, in_ch=14):
    import torch.nn as nn

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv1d(in_ch, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 32, 5, padding=4, dilation=2), nn.BatchNorm1d(32), nn.ReLU(),
                nn.Conv1d(32, 32, 5, padding=8, dilation=4), nn.BatchNorm1d(32), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(32, 2))

        def forward(self, x):
            return self.f(x)

    class GRUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(in_ch, 32, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(32, 2))

        def forward(self, x):
            _, h = self.gru(x.transpose(1, 2))
            return self.head(h[-1])

    return TCN if kind == "tcn" else GRUNet


# ======================================================================= runners (index task: up / vol_high)

def ppath(model, label, rep="feat"):
    return PRED / f"wf__{model}__{label}__{rep}.npy"


def folds_for(label):
    idx, y, t, t1, dates = B.labelled(label)
    return idx, y, t, t1, cv.walk_forward(dates, t, t1, CFG)


def run_sklearn(model, label, xall, kind, regression=False, target=None):
    p_out = ppath(model, label)
    if p_out.exists():
        return
    idx, y, t, t1, folds = folds_for(label)
    x = xall[idx]
    yy = target[idx] if regression else y
    preds = []
    for f in folds:
        tr, va, te = f["train"], f["val"], f["test"]
        preds.append(tune_refit(makers(kind), x[tr], yy[tr], x[va], yy[va], x[te], regression))
    PRED.mkdir(parents=True, exist_ok=True)
    np.save(p_out, np.concatenate(preds))


def run_seq(model, label, rep="returns"):
    p_out = ppath(model, label, rep)
    if p_out.exists():
        return
    idx, y, t, t1, folds = folds_for(label)
    x = D[f"X_{rep}"][idx].astype(np.float32)
    preds = []
    for f in folds:
        tr, va, te = f["train"], f["val"], f["test"]
        w = weights.training_weights(t, t1, tr)
        preds.append(np.mean([B.train_cnn(make_seq(model), x, y, w, tr, va, te, s) for s in SEEDS], axis=0))
    PRED.mkdir(parents=True, exist_ok=True)
    np.save(p_out, np.concatenate(preds))


def test_index(label):
    return np.load(V2PRED / f"wf_test__{label}.npy")


def load_pred(model, label):
    """Predictions from v3 (features or sequence models) or the cached v2 runs."""
    for p in (ppath(model, label), ppath(model, label, "returns"), V2PRED / f"wf__{model}__{label}__fracdiff.npy",
              V2PRED / f"wf__{model}__{label}__har.npy", V2PRED / f"wf__{model}__{label}__returns.npy"):
        if p.exists():
            return np.load(p)
    raise FileNotFoundError(model, label)


# ======================================================================= cross-sectional task (E)

def panel():
    """Rows = (decision day, stock). Label: stock's next-5-day log return beats the index's."""
    lp = np.log(LEVELS)
    idx_up, y_up, t, t1, dates = B.labelled("up")
    fwd = lp.shift(-H) - lp
    rows = []
    stock_r = lp[list(MAG7)].diff()
    mkt_r = lp["MAG7"].diff()
    beta60 = stock_r.rolling(60).cov(mkt_r).div(mkt_r.rolling(60).var(), axis=0)
    st = LEVELS[list(MAG7)]
    per = {
        "rel5": lp[list(MAG7)].diff(5).sub(lp["MAG7"].diff(5), axis=0),
        "rel20": lp[list(MAG7)].diff(20).sub(lp["MAG7"].diff(20), axis=0),
        "rel60": lp[list(MAG7)].diff(60).sub(lp["MAG7"].diff(60), axis=0),
        "rel120": lp[list(MAG7)].diff(120).sub(lp["MAG7"].diff(120), axis=0),
        "rel1": stock_r.sub(mkt_r, axis=0),
        "rv20": stock_r.rolling(20).std() * np.sqrt(252),
        "rv_rel": (stock_r.rolling(20).std()).div(mkt_r.rolling(20).std(), axis=0),
        "beta60": beta60,
        "ma50": st / st.rolling(50).mean() - 1,
        "ma200": st / st.rolling(200, min_periods=126).mean() - 1,
        "dd252": st / st.rolling(252, min_periods=126).max() - 1,
        "rsi14": pd.DataFrame({s: rsi(st[s]) for s in MAG7}),
    }
    mk_cols = ["mom5", "mom20", "rv20", "vix", "vix_chg5", "disp20", "corr60"]
    for k, s in enumerate(MAG7):
        tt = D["t"][idx_up]
        X = np.column_stack([per[n][s].to_numpy()[tt] for n in per] +
                            [MF[c].to_numpy()[tt] for c in mk_cols] +
                            [np.tile(np.eye(len(MAG7))[k], (len(tt), 1))])
        # interactions: market state x own momentum, so a linear model can express regime-dependent momentum
        X = np.column_stack([X, per["rel20"][s].to_numpy()[tt] * MF["vix_rel"].to_numpy()[tt]])
        yv = (fwd[s].to_numpy()[tt] > fwd["MAG7"].to_numpy()[tt]).astype(int)
        rel = fwd[s].to_numpy()[tt] - fwd["MAG7"].to_numpy()[tt]
        rows.append(dict(X=X, y=yv, rel=rel, raw=fwd[s].to_numpy()[tt]))
    names = list(per) + [f"mkt_{c}" for c in mk_cols] + [f"is_{s}" for s in MAG7] + ["rel20_x_vixrel"]
    X = np.stack([r["X"] for r in rows], 1)      # (n_days, 7, F)
    Y = np.stack([r["y"] for r in rows], 1)      # (n_days, 7)
    REL = np.stack([r["rel"] for r in rows], 1)
    RAW = np.stack([r["raw"] for r in rows], 1)
    folds = cv.walk_forward(dates, t, t1, CFG)
    return X, Y, REL, RAW, folds, dates, names


def run_panel(model, kind):
    p_out = PRED / f"xs__{model}.npy"
    if p_out.exists():
        return
    X, Y, REL, RAW, folds, dates, _ = panel()
    flat = lambda a, rows: a[rows].reshape(-1, a.shape[-1]) if a.ndim == 3 else a[rows].reshape(-1)
    preds = []
    for f in folds:
        tr, va, te = f["train"], f["val"], f["test"]
        if kind == "mom20":   # rule: rank by trailing 20-day relative return (momentum)
            preds.append(X[te][:, :, 1])
        elif kind == "rev5":  # rule: short-term reversal
            preds.append(-X[te][:, :, 0])
        else:
            p = tune_refit(makers(kind), flat(X, tr), flat(Y, tr), flat(X, va), flat(Y, va), flat(X, te))
            preds.append(p.reshape(len(te), len(MAG7)))
    PRED.mkdir(parents=True, exist_ok=True)
    np.save(p_out, np.concatenate(preds))
    np.save(PRED / "xs_test_rows.npy", np.concatenate([f["test"] for f in folds]))


# ======================================================================= metrics

def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5


def scores(y, p):
    from sklearn.metrics import balanced_accuracy_score, brier_score_loss
    pred = (p >= 0.5).astype(int)
    const = int(y.mean() >= 0.5)
    acc, base = (pred == y).mean(), (y == const).mean()
    return dict(auc=auc(y, p), bal=balanced_accuracy_score(y, pred), acc=acc, gain=acc - base,
                brier=brier_score_loss(y, np.clip(p, 0, 1)), pred_up=pred.mean())


def block_starts(n, block, rng):
    nb = int(np.ceil(n / block))
    s = rng.integers(0, n - block + 1, nb)
    return (s[:, None] + np.arange(block)).ravel()[:n]


def paired_auc_boot(y, pa, pb, block=20, n=1000, seed=0):
    """AUC(pa) - AUC(pb) with a 95% moving-block bootstrap interval and a one-sided p-value for 'a is not better'."""
    rng = np.random.default_rng(seed)
    d0 = auc(y, pa) - auc(y, pb)
    ds = []
    for _ in range(n):
        i = block_starts(len(y), block, rng)
        if len(np.unique(y[i])) < 2:
            continue
        ds.append(auc(y[i], pa[i]) - auc(y[i], pb[i]))
    ds = np.array(ds)
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), float((ds <= 0).mean())


def auc_ci(y, p, block=20, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = block_starts(len(y), block, rng)
        if len(np.unique(y[i])) > 1:
            v.append(auc(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def spearman(a, b):
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


# ======================================================================= run everything

INDEX_MODELS = {  # name -> (what, how)
    "lr_feat": ("features", "lr"),
    "enet_feat": ("features", "enet"),
    "hgb_feat": ("features", "hgb"),
    "rf_feat": ("features", "rf"),
    "tcn": ("sequence", "tcn"),
    "gru": ("sequence", "gru"),
}

DESCR = {
    "constant": "constant (majority of train)",
    "lr": "logistic regression, raw 14x48 window (v2 reference)",
    "lr_vm": "logistic regression, VIX + index windows only (v2)",
    "har": "HAR logistic (v2)",
    "cnn": "GAF CNN (v2 image model)",
    "cnn_gaf3": "GASF+GADF+MTF CNN (v2 best image model)",
    "lr_feat": "logistic regression, 33 engineered features",
    "enet_feat": "elastic-net logistic, engineered features",
    "hgb_feat": "gradient boosting (HGB), engineered features",
    "rf_feat": "random forest, engineered features",
    "tcn": "1D temporal CNN on raw windows (3 seeds)",
    "gru": "GRU on raw windows (3 seeds)",
    "ens_lin": "ensemble: lr_feat + har + lr_vm (equal weights)",
    "ens_all": "ensemble: lr_feat + hgb_feat + har + lr_vm",
    "lin_plus_img": "ensemble: lr_feat + cnn_gaf3 (does the image add?)",
    "ens_up": "ensemble: lr_feat + hgb_feat + lr",
}


def run_all():
    t0 = time.time()
    log = lambda s: print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)
    for label in ("vol_high", "up"):
        for model, (what, how) in INDEX_MODELS.items():
            if what == "features":
                run_sklearn(model, label, FEAT, how)
            else:
                run_seq(model, label)
            log(f"{model} {label}")
    # D: regression on the 5-day return
    for model, how in (("ridge_ret", "ridge"), ("hgb_ret", "hgbr")):
        run_sklearn(model, "up", FEAT, how, regression=True, target=D["fwd_logret"])
        log(f"{model}")
    # E: cross-sectional
    for model, how in (("xs_mom20", "mom20"), ("xs_rev5", "rev5"), ("xs_lr", "lr"), ("xs_hgb", "hgb")):
        run_panel(model, how)
        log(f"{model}")


def ensembles(label):
    combos = {"vol_high": {"ens_lin": ["lr_feat", "har", "lr_vm"],
                           "ens_all": ["lr_feat", "hgb_feat", "har", "lr_vm"],
                           "lin_plus_img": ["lr_feat", "cnn_gaf3"]},
              "up": {"ens_up": ["lr_feat", "hgb_feat", "lr"],
                     "lin_plus_img": ["lr_feat", "cnn_gaf3"]}}[label]
    return {k: np.mean([load_pred(m, label) for m in v], axis=0) for k, v in combos.items()}


# ======================================================================= report

def index_table(label, refs):
    test = test_index(label)
    y = D[f"y_{label}"][test].astype(int)
    models = ["constant", "lr", "lr_vm", "har", "cnn", "cnn_gaf3"] + list(INDEX_MODELS)
    preds = {}
    for m in models:
        try:
            preds[m] = load_pred(m, label)
        except FileNotFoundError:
            pass
    preds.update(ensembles(label))
    rows = []
    for m, p in preds.items():
        s = scores(y, p)
        lo, hi = auc_ci(y, p)
        row = dict(label=label, model=m, description=DESCR.get(m, m), **s, auc_lo=lo, auc_hi=hi)
        for r in refs:
            if r in preds and r != m and m != "constant":
                d, dlo, dhi, pval = paired_auc_boot(y, p, preds[r])
                row.update({f"dAUC_vs_{r}": d, f"dAUC_vs_{r}_lo": dlo, f"dAUC_vs_{r}_hi": dhi, f"p_vs_{r}": pval})
        rows.append(row)
    return pd.DataFrame(rows).sort_values("auc", ascending=False), preds, y, test


def by_year(label, preds, y, test, models):
    years = pd.DatetimeIndex(D["dates"][test]).year
    out = []
    for yr in sorted(set(years)):
        m = years == yr
        if len(np.unique(y[m])) < 2:
            continue
        out.append(dict(year=yr, n=int(m.sum()), **{mm: auc(y[m], preds[mm][m]) for mm in models if mm in preds}))
    return pd.DataFrame(out)


def vol_timing(p_vol, test):
    """Hold the Mag 7 index; each 5 days, exposure 1.0 if the model says calm, 0.5 if it says vol_high.
    Non-overlapping 5-day steps from the first test day. No leverage, no costs beyond 2 bp per change."""
    lp = np.log(LEVELS["MAG7"]).to_numpy()
    t = D["t"][test]
    keep = np.arange(0, len(t), H)
    r = lp[t[keep] + H] - lp[t[keep]]
    expo = np.where(p_vol[keep] >= 0.5, 0.5, 1.0)
    cost = np.abs(np.diff(np.concatenate([[1.0], expo]))) * 0.0002
    strat = expo * r - cost
    dates = pd.DatetimeIndex(D["dates"][test][keep])

    def stats(x):
        ann = 252 / H
        eq = np.exp(np.cumsum(x))
        dd = (eq / np.maximum.accumulate(eq) - 1).min()
        return dict(ann_return=float(np.exp(x.mean() * ann) - 1), ann_vol=float(x.std() * np.sqrt(ann)),
                    sharpe=float(x.mean() / x.std() * np.sqrt(ann)), max_dd=float(dd))
    return dates, r, strat, stats(r), stats(strat), float(expo.mean())


def xs_report():
    X, Y, REL, RAW, folds, dates, names = panel()
    rows = np.load(PRED / "xs_test_rows.npy")
    y, rel = Y[rows], REL[rows]
    out, ls = [], {}
    keep = np.arange(0, len(rows), H)
    for m in ("xs_mom20", "xs_rev5", "xs_lr", "xs_hgb"):
        p = np.load(PRED / f"xs__{m}.npy")
        ics = np.array([spearman(p[i], rel[i]) for i in range(len(rows))])
        order = np.argsort(p, axis=1)
        top = np.take_along_axis(rel, order[:, -2:], 1).mean(1)
        bot = np.take_along_axis(rel, order[:, :2], 1).mean(1)
        spread = (top - bot)[keep]
        ann = 252 / H
        ls[m] = spread
        out.append(dict(model=m, pooled_auc=auc(y.ravel(), p.ravel()), mean_ic=np.nanmean(ics),
                        ic_tstat=np.nanmean(ics[keep]) / (np.nanstd(ics[keep]) / np.sqrt(np.isfinite(ics[keep]).sum())),
                        hit_rate_ic_pos=float(np.mean(ics[keep] > 0)),
                        ls_mean_5d=float(spread.mean()), ls_ann=float(spread.mean() * ann),
                        ls_sharpe=float(spread.mean() / spread.std() * np.sqrt(ann)), n_periods=len(keep)))
    return pd.DataFrame(out), ls, pd.DatetimeIndex(dates[rows][keep]), names


def regression_report():
    test = test_index("up")
    r = D["fwd_logret"][test]
    y = D["y_up"][test].astype(int)
    keep = np.arange(0, len(test), H)
    out = []
    for m in ("ridge_ret", "hgb_ret", "lr_feat", "lr"):
        p = load_pred(m, "up")
        ic = spearman(p, r)
        ic_nonover = spearman(p[keep], r[keep])
        out.append(dict(model=m, ic=ic, ic_nonoverlap=ic_nonover, auc_sign=auc(y, p), n_nonoverlap=len(keep)))
    return pd.DataFrame(out)


def figures(tabs, vt, xs_ls, xs_dates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    image = {"cnn", "cnn_gaf3"}
    new = set(INDEX_MODELS) | {"ens_lin", "ens_all", "lin_plus_img", "ens_up"}
    for label, ttl in (("vol_high", "Next-week volatility above normal (vol_high)"),
                       ("up", "Next-week index direction (up)")):
        df = tabs[label][tabs[label].model != "constant"].sort_values("auc")
        fig, ax = plt.subplots(figsize=(8.5, 0.36 * len(df) + 1.4))
        col = [ORANGE if m in image else (BLUE if m in new else GREY) for m in df.model]
        ax.barh(range(len(df)), df.auc - 0.5, left=0.5, color=col, height=0.62)
        ax.errorbar(df.auc, range(len(df)), xerr=[df.auc - df.auc_lo, df.auc_hi - df.auc], fmt="none",
                    ecolor=INK2, lw=1, capsize=2)
        ax.set_yticks(range(len(df)), [f"{m}" for m in df.model])
        ax.axvline(0.5, color=INK2, lw=1, ls="--")
        ref = df[df.model == "lr"].auc.iloc[0]
        ax.axvline(ref, color=INK, lw=1)
        ax.text(ref, len(df) - 0.4, f" logistic regression (v2) {ref:.3f}", color=INK, fontsize=9, va="bottom")
        for i, a in enumerate(df.auc):
            ax.text(max(a, df.auc_hi.iloc[i]) + 0.005, i, f"{a:.3f}", va="center", fontsize=9, color=INK)
        ax.set_xlabel("walk-forward test AUC, 15 folds 2019-07 → 2026-10 (95% block-bootstrap CI)")
        ax.set_title(ttl, loc="left", color=INK)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=GREY, label="v2 reference"), Patch(color=ORANGE, label="v2 image model"),
                           Patch(color=BLUE, label="new in v3")], loc="lower right", frameon=False, fontsize=9)
        fig.savefig(FIG / f"auc_{label}.png")
        plt.close(fig)

    dates, r, strat, s0, s1, _ = vt
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(dates, np.exp(np.cumsum(r)), color=GREY, lw=2, label=f"buy and hold Mag 7 (Sharpe {s0['sharpe']:.2f})")
    ax.plot(dates, np.exp(np.cumsum(strat)), color=BLUE, lw=2,
            label=f"vol-timed: half exposure when vol_high predicted (Sharpe {s1['sharpe']:.2f})")
    ax.set_ylabel("growth of $1")
    ax.set_title("Volatility timing with the ensemble vol_high model, out of sample", loc="left", color=INK)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(FIG / "vol_timing.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for m, c, lab in (("xs_hgb", BLUE, "gradient boosting (panel)"), ("xs_lr", ORANGE, "logistic regression (panel)"),
                      ("xs_mom20", GREY, "20-day momentum rule")):
        ax.plot(xs_dates, np.cumsum(xs_ls[m]), color=c, lw=2, label=lab)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylabel("cumulative 5-day spread (log)")
    ax.set_title("Long top-2 / short bottom-2 Mag 7 stocks vs the index, out of sample", loc="left", color=INK)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.savefig(FIG / "cross_section_long_short.png")
    plt.close(fig)


def hgb_importance(label="vol_high"):
    """Permutation importance of the HGB model fit on everything before the last test block (descriptive only)."""
    from sklearn.inspection import permutation_importance
    idx, y, t, t1, folds = folds_for(label)
    f = folds[-1]
    x = FEAT[idx]
    trva = np.concatenate([f["train"], f["val"]])
    m = makers("hgb")[1]().fit(x[trva], y[trva])
    pi = permutation_importance(m, x[f["test"]], y[f["test"]], scoring="roc_auc", n_repeats=20, random_state=0)
    return pd.Series(pi.importances_mean, index=FEAT_NAMES).sort_values(ascending=False)


def lr_coefs(label="vol_high"):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    idx, y, *_ = B.labelled(label)
    pre = D["dates"][idx] < pd.Timestamp(CFG.first_test)
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
    m.fit(FEAT[idx][pre], y[pre])
    return pd.Series(m[-1].coef_[0], index=FEAT_NAMES).sort_values(key=np.abs, ascending=False)


def report():
    OUT.mkdir(parents=True, exist_ok=True)
    tabs, extra = {}, {}
    tabs["vol_high"], pv, yv, tv = index_table("vol_high", ["lr", "har", "lr_vm"])
    tabs["up"], pu, yu, tu = index_table("up", ["lr", "constant"])
    pd.concat(tabs.values()).to_csv(OUT / "index_results.csv", index=False)
    yr_v = by_year("vol_high", pv, yv, tv, ["lr", "lr_vm", "har", "lr_feat", "hgb_feat", "ens_all", "cnn_gaf3"])
    yr_u = by_year("up", pu, yu, tu, ["lr", "lr_feat", "hgb_feat", "tcn", "gru", "cnn_gaf3"])
    yr_v.to_csv(OUT / "by_year_vol_high.csv", index=False)
    yr_u.to_csv(OUT / "by_year_up.csv", index=False)
    vt = vol_timing(pv["ens_all"], tv)
    xs, xs_ls, xs_dates, _ = xs_report()
    xs.to_csv(OUT / "cross_section.csv", index=False)
    reg = regression_report()
    reg.to_csv(OUT / "regression_ic.csv", index=False)
    imp = hgb_importance()
    coefs = lr_coefs()
    figures(tabs, vt, xs_ls, xs_dates)
    summary = dict(vol_timing=dict(buy_hold=vt[3], timed=vt[4], mean_exposure=vt[5]),
                   importance_top10=imp.head(10).round(4).to_dict(), lr_coefs_top10=coefs.head(10).round(3).to_dict())
    (OUT / "extras.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_colwidth", 60)
    cols = ["model", "auc", "auc_lo", "auc_hi", "bal", "acc", "gain", "brier", "pred_up"]
    print("\n== vol_high ==\n", tabs["vol_high"][cols + ["dAUC_vs_lr_vm", "p_vs_lr_vm", "dAUC_vs_har", "p_vs_har"]]
          .round(3).to_string(index=False))
    print("\n== up ==\n", tabs["up"][cols + ["dAUC_vs_lr", "dAUC_vs_lr_lo", "dAUC_vs_lr_hi", "p_vs_lr"]]
          .round(3).to_string(index=False))
    print("\n== by year vol_high ==\n", yr_v.round(3).to_string(index=False))
    print("\n== by year up ==\n", yr_u.round(3).to_string(index=False))
    print("\n== cross-section ==\n", xs.round(4).to_string(index=False))
    print("\n== regression IC ==\n", reg.round(4).to_string(index=False))
    print("\n== extras ==\n", json.dumps(summary, indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] != "report":
        run_all()
    report()
