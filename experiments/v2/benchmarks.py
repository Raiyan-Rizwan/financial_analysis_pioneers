"""Benchmarks on the v2 dataset (marketvision.data). Predictions are cached per (model, label, representation), so
the script can be re-run to add models.

Evaluation
  wf    walk-forward: 15 expanding folds, 6-month test blocks from 2019-07, purged by label end time
  cpcv  combinatorial purged CV (6 groups, 2 test groups -> 15 splits, 5 backtest paths), embargo >= window+horizon;
        fast models only

Models
  constant      training majority class
  lr            logistic regression on the flattened 14 x 48 window; C chosen on validation log-loss
  lr_w          same, trained with sample-uniqueness weights
  har           HAR logistic regression (vol_high only): log 1/5/22/66-day realised vol and VIX vs trailing median
  cnn           idea-1 CNN on merged GAF images, uniqueness-weighted loss, 3 seeds averaged
  tokens        idea-2 per-series encoder on merged GAF images, same training
  cnn_mtf       same CNN on Markov transition fields (14 channels)
  cnn_rp        same CNN on unthresholded recurrence plots (14 channels)
  cnn_gaf3      same CNN on GASF + GADF + MTF stacked (42 channels)
  *_vm          VIX and MAG7 channels only (cnn_gaf3_vm: 6 channels; lr_vm: logistic on the 2 x 48 window)

    .venv/bin/python experiments/v2/benchmarks.py fast          # constant, lr, lr_w, har (wf + cpcv)
    .venv/bin/python experiments/v2/benchmarks.py cnn            # cnn on every label x representation (wf)
    .venv/bin/python experiments/v2/benchmarks.py tokens         # tokens on selected combinations (wf)
    .venv/bin/python experiments/v2/benchmarks.py encodings      # cnn_mtf, cnn_rp, cnn_gaf3 (wf)
    .venv/bin/python experiments/v2/benchmarks.py vixmag         # lr_vm, cnn_gaf3_vm (wf)
    .venv/bin/python experiments/v2/benchmarks.py report         # tables -> results/v2/<dataset>/RESULTS.md
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "architectures"))

from marketvision.data import align as A  # noqa: E402
from marketvision.data import cv, gaf, sources, weights  # noqa: E402
from marketvision.data.build import LABELS, REPRS, load  # noqa: E402
from marketvision.data.config import Config  # noqa: E402

warnings.filterwarnings("ignore")
CFG = Config()
D = load()
OUT = ROOT / "results" / "v2" / D["manifest"]["dataset"]
PRED = OUT / "preds"
SEEDS = [490, 491, 492]
C_GRID = (0.001, 0.01, 0.1, 1.0)


# ---------------------------------------------------------------- data views

def labelled(label):
    y = D[f"y_{label}"]
    m = ~np.isnan(y)
    return np.flatnonzero(m), y[m].astype(np.int64), D["t"][m], D[f"t1_{label}"][m], D["dates"][m]


def har_features():
    levels, _ = A.align(sources.load_all(), CFG)
    r = np.log(levels["MAG7"]).diff()
    rv5 = r.rolling(5).std()
    med = rv5.rolling(252, min_periods=126).median()
    f = pd.DataFrame({"abs1": np.maximum(r.abs(), 1e-4), "rv5": rv5, "rv22": r.rolling(22).std(),
                      "rv66": r.rolling(66).std(), "vix": levels["VIX"] / 100 / np.sqrt(252)})
    f = np.log(f.div(med, axis=0))
    return f.to_numpy()[D["t"]]


# ---------------------------------------------------------------- models

def fit_lr(xtr, ytr, xva, yva, xte, wtr=None, wtrva=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    make = lambda c: make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
    best, best_c = np.inf, None
    for c in C_GRID:
        m = make(c).fit(xtr, ytr, logisticregression__sample_weight=wtr)
        loss = log_loss(yva, np.clip(m.predict_proba(xva)[:, 1], 1e-6, 1 - 1e-6), labels=[0, 1])
        if loss < best:
            best, best_c = loss, c
    m = make(best_c).fit(np.vstack([xtr, xva]), np.concatenate([ytr, yva]), logisticregression__sample_weight=wtrva)
    return m.predict_proba(xte)[:, 1]


def sk_predict(model, x, y, t, t1, tr, va, te):
    if model == "constant":
        return np.full(len(te), float(y[np.concatenate([tr, va])].mean() >= 0.5))
    w_tr = weights.training_weights(t, t1, tr) if model.endswith("_w") else None
    trva = np.concatenate([tr, va])
    w_trva = weights.training_weights(t, t1, trva) if model.endswith("_w") else None
    return fit_lr(x[tr], y[tr], x[va], y[va], x[te], w_tr, w_trva)


def inner_val(tr, t, t1, frac=0.15):
    """Last `frac` of a (possibly non-contiguous) training set as validation, purged from the rest."""
    tr = np.sort(tr)
    va = tr[-max(int(frac * len(tr)), 50):]
    keep = tr[(tr < va[0]) & (t1[tr] <= t[va[0]])]
    return keep, va


# ---------------------------------------------------------------- CNNs

def train_cnn(make, x, y, w, tr, va, te, seed, max_epochs=15, patience=4, lr=1e-3, wd=1e-4):
    import torch
    import torch.nn as nn
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    X = lambda idx: torch.from_numpy(np.ascontiguousarray(x[idx]))
    xtr, ytr, wtr = X(tr), torch.from_numpy(y[tr]), torch.from_numpy(w.astype(np.float32))
    xva, yva = X(va).to(dev), torch.from_numpy(y[va]).to(dev)
    best, state, stale = np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(tr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            ce = nn.functional.cross_entropy(model(xtr[b].to(dev)), ytr[b].to(dev), reduction="none")
            wb = wtr[b].to(dev)
            loss = (ce * wb).sum() / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.cross_entropy(model(xva), yva).item()
        if vl < best:
            best, stale, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        xte = X(te)
        return torch.cat([model(xte[i:i + 256].to(dev)).softmax(1)[:, 1].cpu() for i in range(0, len(te), 256)]).numpy()


def make_net(kind, in_ch=14):
    from models import MergedSmallCNN, SeriesTokenNet
    return (lambda: SeriesTokenNet(in_ch)) if kind == "tokens" else (lambda: MergedSmallCNN(in_ch))


ENCODINGS = {  # model name -> how the images are built from a scaled window stack X (n, 14, 48)
    "cnn_mtf": "Markov transition field, 14 channels",
    "cnn_rp": "unthresholded recurrence plot, 14 channels",
    "cnn_gaf3": "GASF + GADF + MTF stacked, 42 channels",
    "cnn_gaf3_vm": "GASF + GADF + MTF stacked, VIX and MAG7 only, 6 channels",
}


SUBSETS = {"_vm": ("VIX", "MAG7")}  # model-name suffix -> channels kept (e.g. cnn_gaf3_vm, lr_vm)


def channels_for(model, x):
    """Keep only the suffix's channels of a (n, 14, ...) stack; unchanged for full-channel models."""
    for suffix, names in SUBSETS.items():
        if model.endswith(suffix):
            ch = list(D["channels"])
            return x[:, [ch.index(n) for n in names]]
    return x


def encode(model, rep):
    from marketvision.data import images as I
    x = channels_for(model, D[f"X_{rep}"])
    if model == "cnn_rp":
        return I.recurrence(x)
    pre = D["dates"] < __import__("pandas").Timestamp(CFG.first_test)  # bin edges from pre-test data only
    edges = I.mtf_edges(x[pre])
    m = I.mtf(x, edges)
    if model == "cnn_mtf":
        return m
    return np.concatenate([gaf.gasf(x), gaf.gadf(x), m], axis=1)


# ---------------------------------------------------------------- runners

def path_for(scheme, model, label, rep):
    return PRED / f"{scheme}__{model}__{label}__{rep}.npy"


def run_wf(model, label, rep, images=None):
    p_out = path_for("wf", model, label, rep)
    if p_out.exists():
        return
    idx, y, t, t1, dates = labelled(label)
    folds = cv.walk_forward(dates, t, t1, CFG)
    if model == "har":
        x = HAR[idx]
    elif model.startswith("cnn") or model == "tokens":
        x = images[idx]
    else:
        x = channels_for(model, D[f"X_{rep}"])[idx].reshape(len(idx), -1)
    preds, tests = [], []
    for f in folds:
        tr, va, te = f["train"], f["val"], f["test"]
        if model.startswith("cnn") or model == "tokens":
            w = weights.training_weights(t, t1, tr)
            p = np.mean([train_cnn(make_net(model, x.shape[1]), x, y, w, tr, va, te, s) for s in SEEDS], axis=0)
        else:
            p = sk_predict(model if model != "har" else "lr", x, y, t, t1, tr, va, te)
        preds.append(p)
        tests.append(te)
    PRED.mkdir(parents=True, exist_ok=True)
    np.save(p_out, np.concatenate(preds))
    np.save(PRED / f"wf_test__{label}.npy", idx[np.concatenate(tests)])


def run_cpcv(model, label, rep):
    p_out = path_for("cpcv", model, label, rep)
    if p_out.exists():
        return
    idx, y, t, t1, _ = labelled(label)
    x = HAR[idx] if model == "har" else D[f"X_{rep}"][idx].reshape(len(idx), -1)
    splits = list(cv.cpcv(t, t1, CFG))
    n = len(idx)
    split_preds = np.full((len(splits), n), np.nan)
    for si, s in enumerate(splits):
        tr, va = inner_val(s["train"], t, t1)
        split_preds[si, s["test"]] = sk_predict(model if model != "har" else "lr", x, y, t, t1, tr, va, s["test"])
    PRED.mkdir(parents=True, exist_ok=True)
    np.save(p_out, split_preds)


# ---------------------------------------------------------------- report

def metrics(y, p):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    pred = (p >= 0.5).astype(int)
    const = int(y.mean() >= 0.5)
    acc, base = (pred == y).mean(), (y == const).mean()
    auc = roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5
    return dict(acc=acc, dacc=acc - base, bal=balanced_accuracy_score(y, pred), auc=auc, base=base)


def boot_ci(y, p, block=10, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    const = int(y.mean() >= 0.5)
    hit, hit0 = ((p >= 0.5) == y).astype(float), (y == const).astype(float)
    nb = int(np.ceil(len(y) / block))
    vals = []
    for _ in range(n):
        s = rng.integers(0, len(y) - block + 1, nb)
        i = (s[:, None] + np.arange(block)).ravel()[:len(y)]
        vals.append(hit[i].mean() - hit0[i].mean())
    return np.percentile(vals, [2.5, 97.5])


def report():
    rows = []
    for f in sorted(PRED.glob("wf__*.npy")):
        _, model, label, rep = f.stem.split("__")
        test = np.load(PRED / f"wf_test__{label}.npy")
        y = D[f"y_{label}"][test].astype(int)
        p = np.load(f)
        m = metrics(y, p)
        lo, hi = boot_ci(y, p)
        rows.append(dict(scheme="walk-forward", label=label, rep=rep, model=model, n=len(y), **m, lo=lo, hi=hi))
    for f in sorted(PRED.glob("cpcv__*.npy")):
        _, model, label, rep = f.stem.split("__")
        idx, y, *_ = labelled(label)
        sp = np.load(f)
        accs, aucs, daccs = [], [], []
        for path in cv.cpcv_paths(CFG.cpcv_groups, CFG.cpcv_test_groups):
            p = np.full(len(y), np.nan)
            bounds = np.linspace(0, len(y), CFG.cpcv_groups + 1).astype(int)
            for g, si in path:
                p[bounds[g]:bounds[g + 1]] = sp[si, bounds[g]:bounds[g + 1]]
            m = metrics(y, p)
            accs.append(m["acc"]), aucs.append(m["auc"]), daccs.append(m["dacc"])
        rows.append(dict(scheme="cpcv", label=label, rep=rep, model=model, n=len(y), acc=np.mean(accs),
                         acc_sd=np.std(accs), dacc=np.mean(daccs), auc=np.mean(aucs), auc_sd=np.std(aucs)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    L = [f"# v2 benchmarks: {D['manifest']['dataset']}", "",
         "Gain = accuracy minus the best constant guess on the same test labels. Walk-forward ranges are 95% "
         "moving-block bootstrap intervals (blocks of 10). CPCV values are mean (sd) over the 5 backtest paths.", ""]
    for label in LABELS:
        sub = df[df.label == label]
        if sub.empty:
            continue
        wf = sub[sub.scheme == "walk-forward"].sort_values("acc", ascending=False)
        L += [f"## `{label}`", "", f"Walk-forward test samples: {int(wf.n.iloc[0]) if len(wf) else 0}, "
              f"best constant {wf.base.iloc[0]:.1%}" if len(wf) else "", "",
              "| Model | Input | Accuracy | Gain [95% range] | Balanced acc | AUC |", "|---|---|---|---|---|---|"]
        for _, r in wf.iterrows():
            L.append(f"| {r.model} | {r.rep} | {r.acc:.3f} | {r.dacc:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.bal:.3f} | {r.auc:.3f} |")
        cp = sub[sub.scheme == "cpcv"].sort_values("acc", ascending=False)
        if len(cp):
            L += ["", "CPCV (5 paths):", "", "| Model | Input | Accuracy | Gain | AUC |", "|---|---|---|---|---|"]
            for _, r in cp.iterrows():
                L.append(f"| {r.model} | {r.rep} | {r.acc:.3f} ({r.acc_sd:.3f}) | {r.dacc:+.3f} | {r.auc:.3f} ({r.auc_sd:.3f}) |")
        L.append("")
    (OUT / "RESULTS.md").write_text("\n".join(L))
    print("\n".join(L))


def main():
    what = sys.argv[1]
    global HAR
    HAR = har_features()
    t0 = time.time()
    if what == "fast":
        for label in LABELS:
            for rep in REPRS:
                for model in ("constant", "lr", "lr_w"):
                    run_wf(model, label, rep)
                    run_cpcv(model, label, rep)
                print(f"[{time.time() - t0:5.0f}s] {label} {rep}", flush=True)
        run_wf("har", "vol_high", "har")
        run_cpcv("har", "vol_high", "har")
    elif what in ("cnn", "tokens"):
        combos = [(l, r) for l in LABELS for r in REPRS] if what == "cnn" else \
            [("vol_high", "vol"), ("triple_barrier", "returns"), ("up_deadzone", "returns")]
        for rep in REPRS:
            todo = [(l, r) for l, r in combos if r == rep and not path_for("wf", what, l, r).exists()]
            if not todo:
                continue
            images = gaf.merged(D[f"X_{rep}"])
            for label, _ in todo:
                ts = time.time()
                run_wf(what, label, rep, images)
                print(f"[{(time.time() - t0) / 60:5.1f} min] {what} {label} {rep} ({time.time() - ts:.0f}s)", flush=True)
            del images
    elif what == "encodings":
        # fracdiff first (the images' best input for direction), then returns
        for rep in ("fracdiff", "returns"):
            for model in ENCODINGS:
                if all(path_for("wf", model, l, rep).exists() for l in LABELS):
                    continue
                ts = time.time()
                images = encode(model, rep)
                print(f"[{(time.time() - t0) / 60:5.1f} min] encoded {model} {rep} {images.shape} "
                      f"({time.time() - ts:.0f}s)", flush=True)
                for label in ("up", "up_deadzone", "triple_barrier", "vol_high"):
                    ts = time.time()
                    run_wf(model, label, rep, images)
                    print(f"[{(time.time() - t0) / 60:5.1f} min] {model} {label} {rep} ({time.time() - ts:.0f}s)",
                          flush=True)
                del images
    elif what == "vixmag":
        # VIX + MAG7 only: stacked GASF/GADF/MTF CNN, and logistic regression on the same two series
        for rep in ("fracdiff", "returns"):
            for label in LABELS:
                run_wf("lr_vm", label, rep)
            print(f"[{(time.time() - t0) / 60:5.1f} min] lr_vm {rep}", flush=True)
            images = encode("cnn_gaf3_vm", rep)
            for label in LABELS:
                ts = time.time()
                run_wf("cnn_gaf3_vm", label, rep, images)
                print(f"[{(time.time() - t0) / 60:5.1f} min] cnn_gaf3_vm {label} {rep} ({time.time() - ts:.0f}s)",
                      flush=True)
            del images
    elif what == "report":
        report()


if __name__ == "__main__":
    main()
