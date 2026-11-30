"""v3 image models: can an image model beat logistic regression? Same v2 dataset and the same 15 purged walk-forward
folds (2019-07 -> 2026-10) as experiments/v2/benchmarks.py and experiments/v3/beat_logreg.py.

Why the v2 image models lost on vol_high, and what each config here changes:
  1. Wrong series. v2 images encode the 14 return / macro series; the volatility signal lives in VIX and realised vol.
     -> "vol-feature images": GASF, GADF and recurrence plots of 8 daily volatility series (log realised vol 5d/20d,
        log VIX, VIX minus realised vol, log |return|, HYG vol, dispersion, stock-index correlation), each robust-scaled
        with the same trailing 252-day scaler as the v2 dataset.
  2. Images drop the current level. GASF's diagonal loses the sign, GADF's diagonal is 0, RP keeps only differences,
     so "how high is volatility today" is hard to read off the picture.
     -> hybrid: the CNN's pooled image features are concatenated with the 8 series' latest scaled values before the
        linear head (the head alone is a logistic regression on those 8 numbers, so the CNN has to add to it).
  3. Unstable training (v2: early stopping on val loss, 3 seeds).
     -> early stopping on validation AUC, label smoothing 0.1, 5 seeds averaged.
  4. Too many pixels for ~1,500 overlapping samples.
     -> PAA to 24 points (24 x 24 images).

Logistic regressions on exactly the same inputs are run alongside, so "image vs logistic" is like for like.

    .venv/bin/python experiments/v3/image_models.py            # run (cached per config) + report
    .venv/bin/python experiments/v3/image_models.py report
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "v2"))
sys.path.insert(0, str(ROOT / "experiments" / "v3"))
import beat_logreg as V3  # noqa: E402  (features, metrics, v2 data via V3.B)

from marketvision.data import gaf, images, transforms, weights  # noqa: E402

warnings.filterwarnings("ignore")
B, D, CFG = V3.B, V3.D, V3.CFG
PRED = V3.OUT / "preds_img"
W = CFG.window


# ======================================================================= vol-feature series and windows

def vol_series():
    lv = V3.LEVELS
    r = np.log(lv["MAG7"]).diff()
    st = np.log(lv[list(V3.MAG7)]).diff()
    absr = r.abs()
    eps = 0.1 * absr[absr > 0].median()
    rv5, rv20 = r.rolling(5).std() * np.sqrt(252), r.rolling(20).std() * np.sqrt(252)
    df = pd.DataFrame({
        "log_rv5": np.log(rv5), "log_rv20": np.log(rv20), "log_vix": np.log(lv["VIX"]),
        "vrp": lv["VIX"] / 100 - rv20, "log_absret": np.log(absr + eps),
        "hyg_vol": np.log(np.log(lv["HYG"]).diff().rolling(20).std()),
        "disp5": np.log(lv[list(V3.MAG7)]).diff(5).std(axis=1), "corr60": st.rolling(60).corr(r).mean(axis=1),
    }, index=lv.index).replace([np.inf, -np.inf], np.nan)
    return transforms.robust_scale(df, CFG).fillna(0.0).clip(-0.999, 0.999)


S = vol_series()
SV = S.to_numpy(dtype=np.float32)                       # (calendar days, 8)
VF = np.stack([SV[t - W + 1:t + 1].T for t in D["t"]])  # (2158, 8, 48) windows ending at each decision day
LAST = VF[:, :, -1].copy()                              # (2158, 8) latest scaled value of each series


def vm_images(paa=None):
    """GASF + GADF + MTF of the VIX and MAG7 fracdiff channels (6 ch); MTF bins from pre-test values only."""
    x = B.channels_for("cnn_gaf3_vm", D["X_fracdiff"])
    if paa:
        x = gaf.paa(x, paa)
    pre = D["dates"] < pd.Timestamp(CFG.first_test)
    m = images.mtf(x, images.mtf_edges(x[pre]))
    return np.concatenate([gaf.gasf(x), gaf.gadf(x), m], axis=1)


def vf_images(paa=None):
    x = gaf.paa(VF, paa) if paa else VF
    return np.concatenate([gaf.gasf(x), gaf.gadf(x), images.recurrence(x)], axis=1)  # (n, 24, T, T)


# ======================================================================= networks and training

BEST_EPOCHS = []  # per (fold, seed); -1 = the untrained start (for residual models: pure logistic regression)


def make_net(c_img, k_side=0, width=(32, 64, 128)):
    import torch
    import torch.nn as nn
    from models import conv_block

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            a, b, c = width
            self.trunk = nn.Sequential(conv_block(c_img, a), conv_block(a, b), conv_block(b, c),
                                       nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.drop = nn.Dropout(0.3)
            self.head = nn.Linear(c + k_side, 2)

        def forward(self, x, side=None):
            h = self.drop(self.trunk(x))
            return self.head(h if side is None else torch.cat([h, side], 1))

    return Net


def make_resid(c_img, width=(32, 64, 128)):
    """Residual image model: logit = (fixed logistic-regression logit) + g(image). g's last layer starts at zero, so
    before training the model *is* the logistic regression; the image branch only keeps changes that raise
    validation AUC (the epoch-0 state is a candidate in early stopping)."""
    import torch
    import torch.nn as nn
    from models import conv_block

    class Resid(nn.Module):
        def __init__(self):
            super().__init__()
            a, b, c = width
            self.trunk = nn.Sequential(conv_block(c_img, a), conv_block(a, b), conv_block(b, c),
                                       nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3))
            self.out = nn.Linear(c, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, x, offset):
            z = offset[:, :1] + self.out(self.trunk(x))
            return torch.cat([torch.zeros_like(z), z], 1)

    return Resid


def lr_offsets(xs, y, tr, va):
    """Logistic regression on the side features, C chosen on val, fit on train only (val stays clean for the image
    branch's early stopping). Returns the logit for every sample."""
    from sklearn.metrics import log_loss
    best, model = np.inf, None
    for mk in V3.makers("lr"):
        m = mk().fit(xs[tr], y[tr])
        loss = log_loss(y[va], np.clip(m.predict_proba(xs[va])[:, 1], 1e-6, 1 - 1e-6), labels=[0, 1])
        if loss < best:
            best, model = loss, m
    return model.decision_function(xs).astype(np.float32)[:, None]


def train(make, x, side, y, w, tr, va, te, seed, select="loss", smooth=0.0, max_epochs=20, patience=5, lr=1e-3,
          wd=1e-4, eval0=False):
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    T = lambda a, idx: torch.from_numpy(np.ascontiguousarray(a[idx]))
    xtr, ytr, wtr = T(x, tr), torch.from_numpy(y[tr]), torch.from_numpy(w.astype(np.float32))
    str_ = T(side, tr) if side is not None else None

    def predict(idx):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                j = idx[i:i + 256]
                s = T(side, j).to(dev) if side is not None else None
                out.append(model(T(x, j).to(dev), s).softmax(1)[:, 1].cpu())
        return torch.cat(out).numpy()

    def val_score():
        pv = predict(va)
        if select == "auc":
            return roc_auc_score(y[va], pv) if len(np.unique(y[va])) > 1 else 0.5
        return -F.binary_cross_entropy(torch.from_numpy(np.clip(pv, 1e-6, 1 - 1e-6)),
                                       torch.from_numpy(y[va].astype(np.float32))).item()

    best, state, stale, best_ep = -np.inf, None, 0, -1
    if eval0:
        best, state = val_score(), {k: v.detach().clone() for k, v in model.state_dict().items()}
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(tr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            s = str_[b].to(dev) if side is not None else None
            ce = F.cross_entropy(model(xtr[b].to(dev), s), ytr[b].to(dev), reduction="none", label_smoothing=smooth)
            wb = wtr[b].to(dev)
            loss = (ce * wb).sum() / wb.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        score = val_score()
        if score > best:
            best, stale, best_ep = score, 0, ep
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    BEST_EPOCHS.append(best_ep)
    return predict(te)


# ======================================================================= configs

CONFIGS = {  # name -> description, builder
    "img_vm": "GASF+GADF+MTF of VIX + index only (6 ch), small CNN, v2 training",
    "img_vf": "GASF+GADF+RP of 8 vol series (24 ch), small CNN, v2 training",
    "img_vf_hyb": "same images + latest values of the 8 series into the head (hybrid)",
    "img_vf_hyb_auc": "hybrid, early stop on val AUC, label smoothing 0.1, 5 seeds",
    "img_vf24_hyb_auc": "hybrid on 24x24 PAA images, val-AUC stopping, smoothing, 5 seeds",
    "img_vf_resid": "residual: logistic logit on the 8 latest values + CNN correction from the 48x48 images",
    "img_vf24_resid": "residual on 24x24 PAA images",
    "img_vm_auc": "VIX + index images (6 ch), val-AUC stopping, label smoothing 0.1, 5 seeds",
    "img_vm24_auc": "VIX + index images on 24x24 PAA, val-AUC stopping, smoothing, 5 seeds",
    "img_vm_resid": "residual: logistic on the VIX + index windows (lr_vm) + CNN correction from their images",
    "lr_vf": "logistic regression on the same 8 x 48 vol-series windows",
    "lr_vf_last": "logistic regression on the 8 latest values only (the hybrid's side input)",
}


def run(name, label):
    p_out = PRED / f"wf__{name}__{label}.npy"
    if p_out.exists():
        return
    idx, y, t, t1, folds = V3.folds_for(label)
    if name.startswith("lr_"):
        x = (VF.reshape(len(VF), -1) if name == "lr_vf" else LAST)[idx]
        preds = [V3.tune_refit(V3.makers("lr"), x[f["train"]], y[f["train"]], x[f["val"]], y[f["val"]], x[f["test"]])
                 for f in folds]
    elif name.endswith("_resid"):
        if name.startswith("img_vm"):
            x = vm_images()[idx]
            side_feats = B.channels_for("lr_vm", D["X_fracdiff"]).reshape(len(VF), -1)[idx]
        else:
            x = vf_images(24 if name.startswith("img_vf24") else None)[idx]
            side_feats = LAST[idx]
        make = make_resid(x.shape[1])
        preds, BEST_EPOCHS[:] = [], []
        for f in folds:
            w = weights.training_weights(t, t1, f["train"])
            off = lr_offsets(side_feats, y, f["train"], f["val"])
            preds.append(np.mean([train(make, x, off, y, w, f["train"], f["val"], f["test"], s, select="auc",
                                        max_epochs=20, patience=5, eval0=True) for s in [490, 491, 492, 493, 494]],
                                 axis=0))
        PRED.mkdir(parents=True, exist_ok=True)
        np.save(PRED / f"best_epochs__{name}__{label}.npy", np.array(BEST_EPOCHS))
        del x
    else:
        if name == "img_vm":
            x, side = B.encode("cnn_gaf3_vm", "fracdiff")[idx], None
        elif name.startswith("img_vm"):
            x, side = vm_images(24 if name.startswith("img_vm24") else None)[idx], None
        else:
            x = vf_images(24 if name.startswith("img_vf24") else None)[idx]
            side = LAST[idx] if "hyb" in name else None
        best = name.endswith("_auc")
        seeds = [490, 491, 492, 493, 494] if best else [490, 491, 492]
        make = make_net(x.shape[1], 0 if side is None else side.shape[1])
        preds = []
        for f in folds:
            w = weights.training_weights(t, t1, f["train"])
            preds.append(np.mean([train(make, x, side, y, w, f["train"], f["val"], f["test"], s,
                                        select="auc" if best else "loss", smooth=0.1 if best else 0.0,
                                        max_epochs=20 if best else 15, patience=5 if best else 4)
                                  for s in seeds], axis=0))
        del x
    PRED.mkdir(parents=True, exist_ok=True)
    np.save(p_out, np.concatenate(preds))


def report():
    rows = []
    for label, refs in (("vol_high", ["lr", "lr_vm", "har", "lr_vf", "lr_vf_last", "cnn_gaf3"]),
                        ("up", ["lr", "lr_vf", "lr_vf_last", "cnn_gaf3"])):
        test = V3.test_index(label)
        y = D[f"y_{label}"][test].astype(int)
        preds = {}
        for m in ("lr", "lr_vm", "har", "cnn_gaf3", "lr_feat", "hgb_feat"):
            try:
                preds[m] = V3.load_pred(m, label)
            except FileNotFoundError:
                pass
        for m in CONFIGS:
            p = PRED / f"wf__{m}__{label}.npy"
            if p.exists():
                preds[m] = np.load(p)
        for m, p in preds.items():
            s = V3.scores(y, p)
            lo, hi = V3.auc_ci(y, p)
            row = dict(label=label, model=m, description=CONFIGS.get(m, V3.DESCR.get(m, m)), **s, auc_lo=lo, auc_hi=hi)
            for r in refs:
                if r in preds and r != m:
                    d, dlo, dhi, pval = V3.paired_auc_boot(y, p, preds[r])
                    row.update({f"dAUC_vs_{r}": d, f"lo_vs_{r}": dlo, f"hi_vs_{r}": dhi, f"p_vs_{r}": pval})
            rows.append(row)
    df = pd.DataFrame(rows).sort_values(["label", "auc"], ascending=[True, False])
    df.to_csv(V3.OUT / "image_results.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for label in ("vol_high", "up"):
        sub = df[df.label == label]
        cols = ["model", "auc", "auc_lo", "auc_hi", "bal", "acc", "gain"] + \
               [c for c in sub.columns if c.startswith(("dAUC_vs_", "p_vs_")) and sub[c].notna().any()]
        print(f"\n== {label} ==\n", sub[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    if not (len(sys.argv) > 1 and sys.argv[1] == "report"):
        t0 = time.time()
        order = ["lr_vf", "lr_vf_last", "img_vf_hyb", "img_vf", "img_vm", "img_vf_hyb_auc", "img_vf24_hyb_auc"]
        for label in ("vol_high", "up"):
            for name in order:
                ts = time.time()
                run(name, label)
                print(f"[{(time.time() - t0) / 60:5.1f} min] {name} {label} ({time.time() - ts:.0f}s)", flush=True)
    report()
