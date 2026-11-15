"""Walk-forward accuracy experiments. Each method's out-of-sample predictions are cached in
results/accuracy/preds/<method>.npy, so methods can be added one at a time; report.py scores them.

    .venv/bin/python experiments/accuracy/run.py --methods logreg_raw hgb_feat
    .venv/bin/python experiments/accuracy/run.py --methods all
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "architectures"))
import data as D  # noqa: E402
from models import MergedSmallCNN, SeriesTokenNet  # noqa: E402

warnings.filterwarnings("ignore")
PRED_DIR = ROOT / "results" / "accuracy" / "preds"
PROGRESS = ROOT / "results" / "accuracy" / "progress" / "events.jsonl"


class Progress:
    """Appends one JSON line per training event so monitor/server.py can show live progress."""

    def __init__(self, path):
        import json
        import os
        self.json, self.pid, self.ctx = json, os.getpid(), {}
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a")

    def emit(self, kind, **kw):
        self.fh.write(self.json.dumps({"t": time.time(), "pid": self.pid, "kind": kind, **self.ctx, **kw}) + "\n")
        self.fh.flush()


PROG = None  # set in main()


def emit(kind, **kw):
    if PROG is not None:
        PROG.emit(kind, **kw)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEEDS = [490, 491, 492]
MAG7 = D.MAG7


# ---------------------------------------------------------------- feature matrices

def feat_all(d):
    """Market features (19) + each stock's own price features (7 x 6) = 61 columns."""
    import pandas as pd
    return pd.concat([d["market"]] + [f.add_prefix(f"{t}_") for t, f in d["stock"].items()], axis=1).to_numpy()


def pooled_rows(d, idx):
    """One row per (window, stock): own 6 + market 19 + stock one-hot 7 = 32 columns."""
    m = d["market"].to_numpy()[idx]
    rows, ys = [], []
    for s, t in enumerate(MAG7):
        onehot = np.zeros((len(idx), len(MAG7)))
        onehot[:, s] = 1
        rows.append(np.hstack([d["stock"][t].to_numpy()[idx], m, onehot]))
        ys.append(d["y_stock"][idx, s])
    return np.vstack(rows), np.concatenate(ys)


# ---------------------------------------------------------------- sklearn models with validation selection

LR_GRID = [dict(C=c) for c in (0.001, 0.01, 0.1, 1.0)]
HGB_GRID = [dict(max_depth=d, max_iter=n) for d in (2, 3) for n in (50, 150, 300)]


def make_lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def make_hgb(max_depth, max_iter):
    return HistGradientBoostingClassifier(max_depth=max_depth, max_iter=max_iter, learning_rate=0.05,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def select_fit(make, grid, xtr, ytr, xva, yva, xte, yva_eval=None, pool=None):
    """Pick hyper-parameters by validation log loss, refit on train+val, predict test.
    pool: optional fn mapping stacked per-stock probs back to per-window MAG7 probs for scoring val."""
    best, best_hp = np.inf, None
    for hp in grid:
        p = make(**hp).fit(xtr, ytr).predict_proba(xva)[:, 1]
        if pool is not None:
            p = pool(p)
        loss = log_loss(yva_eval if yva_eval is not None else yva, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])
        if loss < best:
            best, best_hp = loss, hp
    model = make(**best_hp).fit(np.vstack([xtr, xva]), np.concatenate([ytr, yva]))
    return model.predict_proba(xte)[:, 1], best_hp


# ---------------------------------------------------------------- CNNs on merged GAF images

def merged(phi):
    return (np.cos(phi[..., :, None] - np.pi / 4) * np.cos(phi[..., None, :] + np.pi / 4)).astype(np.float32)


def train_cnn(make, x, y, f, seed, max_epochs=15, patience=4, lr=1e-3, wd=1e-4, augment=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    xtr, ytr = torch.from_numpy(x[f["train"]]), torch.from_numpy(y[f["train"]])
    xva, yva = torch.from_numpy(x[f["val"]]).to(DEVICE), torch.from_numpy(y[f["val"]]).to(DEVICE)
    best, state, stale = np.inf, None, 0
    emit("seed_start", seed=seed, n_train=len(xtr), max_epochs=max_epochs,
         params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            xb, yb = xtr[b].to(DEVICE), ytr[b].to(DEVICE)
            if augment:  # small Gaussian noise on the images
                xb = xb + 0.05 * torch.randn_like(xb)
            loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.cross_entropy(model(xva), yva).item()
        emit("epoch", seed=seed, epoch=epoch, val_loss=vl, images=len(xtr))
        if vl < best:
            best, stale = vl, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    emit("seed_end", seed=seed, epochs=epoch)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        xte = torch.from_numpy(x[f["test"]])
        return torch.cat([model(xte[i:i + 256].to(DEVICE)).softmax(1)[:, 1].cpu()
                          for i in range(0, len(xte), 256)]).numpy()


# ---------------------------------------------------------------- methods: fn(d, fold, cache) -> p_up for fold test

def m_always_up(d, f, c):
    return np.ones(len(f["test"]))


def m_trend200(d, f, c):
    return (d["market"]["mag7_ma200gap"].to_numpy()[f["test"]] > 0).astype(float)


def m_momentum20(d, f, c):
    return (d["market"]["mag7_ret20"].to_numpy()[f["test"]] > 0).astype(float)


def m_logreg_raw_c1(d, f, c):
    """The ablation's logistic regression (C=1) on the flattened 14 x 48 window, no class weights."""
    x = d["series"].reshape(len(d["y"]), -1)
    return make_lr(1.0).fit(x[f["train"]], d["y"][f["train"]]).predict_proba(x[f["test"]])[:, 1]


def _sk(make, grid, x, d, f):
    y = d["y"]
    return select_fit(make, grid, x[f["train"]], y[f["train"]], x[f["val"]], y[f["val"]], x[f["test"]])[0]


def m_logreg_raw(d, f, c):
    return _sk(make_lr, LR_GRID, d["series"].reshape(len(d["y"]), -1), d, f)


def m_logreg_feat(d, f, c):
    return _sk(make_lr, LR_GRID, c.setdefault("feat", feat_all(d)), d, f)


def m_hgb_feat(d, f, c):
    return _sk(make_hgb, HGB_GRID, c.setdefault("feat", feat_all(d)), d, f)


def m_hgb_market(d, f, c):
    """Gradient boosting on the 19 market-level features only."""
    return _sk(make_hgb, HGB_GRID, d["market"].to_numpy(), d, f)


def _pooled(make, grid, d, f):
    n = lambda idx: len(idx)
    xtr, ytr = pooled_rows(d, f["train"])
    xva, yva = pooled_rows(d, f["val"])
    xte, _ = pooled_rows(d, f["test"])
    to_window = lambda p: p.reshape(len(MAG7), -1).mean(0)  # average the 7 stocks' P(up)
    p, _ = select_fit(make, grid, xtr, ytr, xva, yva, xte, yva_eval=d["y"][f["val"]], pool=to_window)
    return to_window(p)


def m_pooled_logreg(d, f, c):
    return _pooled(make_lr, LR_GRID, d, f)


def m_pooled_hgb(d, f, c):
    return _pooled(make_hgb, HGB_GRID, d, f)


def _cnn(make, d, f, c, **kw):
    x = c.setdefault("merged", merged(d["phi"]))
    return np.mean([train_cnn(make, x, d["y"], f, s, **kw) for s in SEEDS], axis=0)


def m_idea1_cnn(d, f, c):
    return _cnn(lambda: MergedSmallCNN(14), d, f, c)


def m_idea2_tokens(d, f, c):
    return _cnn(lambda: SeriesTokenNet(14), d, f, c)


def m_idea2_tokens_reg(d, f, c):
    """Idea 2 with heavier regularisation: weight decay 1e-2, lr 3e-4, noise augmentation."""
    return _cnn(lambda: SeriesTokenNet(14), d, f, c, lr=3e-4, wd=1e-2, augment=True)


# ---------------------------------------------------------------- round 2: fewer features, recent data, thresholds

SMALL = ["mag7_ma200gap", "mag7_ret60", "mag7_vol20", "vix_vs_20d"]
ROLL = 504  # ~2 years of daily windows


def rolling(f):
    return dict(f, train=f["train"][-ROLL:])


def m_small_lr(d, f, c):
    """Logistic regression on 4 trend / risk features."""
    return _sk(make_lr, LR_GRID, d["market"][SMALL].to_numpy(), d, f)


def m_small_lr_roll(d, f, c):
    return _sk(make_lr, LR_GRID, d["market"][SMALL].to_numpy(), d, rolling(f))


def m_logreg_raw_roll(d, f, c):
    return _sk(make_lr, LR_GRID, d["series"].reshape(len(d["y"]), -1), d, rolling(f))


def m_hgb_feat_roll(d, f, c):
    return _sk(make_hgb, HGB_GRID, c.setdefault("feat", feat_all(d)), d, rolling(f))


THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.01), 2)


def _thr(make, grid, x, d, f):
    """Choose the decision threshold that maximises VALIDATION accuracy (threshold 0 = always up is allowed),
    then shift test probabilities so 0.5 is that threshold. Shifting leaves AUC unchanged."""
    y = d["y"]
    xtr, ytr, xva, yva = x[f["train"]], y[f["train"]], x[f["val"]], y[f["val"]]
    best, best_hp, best_pva = np.inf, None, None
    for hp in grid:
        pva = make(**hp).fit(xtr, ytr).predict_proba(xva)[:, 1]
        loss = log_loss(yva, np.clip(pva, 1e-6, 1 - 1e-6), labels=[0, 1])
        if loss < best:
            best, best_hp, best_pva = loss, hp, pva
    cands = [0.0] + list(THRESHOLDS)
    accs = [((best_pva >= t) == yva).mean() for t in cands]
    t = cands[int(np.argmax(accs))]  # first max: ties go to the lowest threshold (more "up")
    p = make(**best_hp).fit(np.vstack([xtr, xva]), np.concatenate([ytr, yva])).predict_proba(x[f["test"]])[:, 1]
    return np.ones_like(p) if t == 0.0 else np.clip(p - t + 0.5, 0, 1)


def m_small_lr_thr(d, f, c):
    return _thr(make_lr, LR_GRID, d["market"][SMALL].to_numpy(), d, f)


def m_logreg_raw_thr(d, f, c):
    return _thr(make_lr, LR_GRID, d["series"].reshape(len(d["y"]), -1), d, f)


def m_hgb_feat_thr(d, f, c):
    return _thr(make_hgb, HGB_GRID, c.setdefault("feat", feat_all(d)), d, f)


# ---------------------------------------------------------------- round 3: regime-relative (rolling z-scored) features

def zscored(df, lookback=252, min_periods=126):
    """Causal z-score of each feature against its own trailing year. Windows are consecutive trading days, so
    rolling over rows is rolling over days."""
    r = df.rolling(lookback, min_periods=min_periods)
    return ((df - r.mean()) / r.std()).fillna(0).clip(-4, 4)


def m_small_lr_z(d, f, c):
    return _sk(make_lr, LR_GRID, c.setdefault("mz", zscored(d["market"]))[SMALL].to_numpy(), d, f)


def m_logreg_market_z(d, f, c):
    return _sk(make_lr, LR_GRID, c.setdefault("mz", zscored(d["market"])).to_numpy(), d, f)


def m_hgb_market_z(d, f, c):
    return _sk(make_hgb, HGB_GRID, c.setdefault("mz", zscored(d["market"])).to_numpy(), d, f)


def m_small_lr_z_thr(d, f, c):
    return _thr(make_lr, LR_GRID, c.setdefault("mz", zscored(d["market"]))[SMALL].to_numpy(), d, f)


# ---------------------------------------------------------------- round 4: volatility targets

VOL_FEATS = ["rv_past", "rv_past_vs_med", "rv_past_vs_vol20", "absret1", "mag7_vol20", "vix_level", "vix_vs_20d",
             "vix_chg5"]


def m_majority(d, f, c):
    """Constant: the training majority class."""
    return np.full(len(f["test"]), float(d["y"][f["train"]].mean() >= 0.5))


def m_vol_revert(d, f, c):
    """vol_up rule: next week is more volatile iff this week was calmer than the last 20 days."""
    return (d["market"]["rv_past_vs_vol20"].to_numpy()[f["test"]] < 0).astype(float)


def m_vol_persist(d, f, c):
    """vol_high rule: next week is above-median volatility iff this week was."""
    return (d["market"]["rv_past_vs_med"].to_numpy()[f["test"]] > 0).astype(float)


def m_vol_lr(d, f, c):
    return _sk(make_lr, LR_GRID, d["market"][VOL_FEATS].to_numpy(), d, f)


def m_vol_hgb(d, f, c):
    return _sk(make_hgb, HGB_GRID, d["market"][VOL_FEATS].to_numpy(), d, f)


HAR = ["log_abs1_med", "log_rv5_med", "log_rv22_med", "log_rv66_med", "log_vix_med"]


def m_har_lr(d, f, c):
    """HAR-style logistic regression: log 1/5/22/66-day realised vol and VIX-implied vol, all over the trailing median."""
    return _sk(make_lr, LR_GRID, d["market"][HAR].to_numpy(), d, f)


def m_har_vol_lr(d, f, c):
    return _sk(make_lr, LR_GRID, d["market"][HAR + VOL_FEATS].to_numpy(), d, f)


# ---------------------------------------------------------------- round 5: volatility-aware GAF images

N_MICRO = 8  # first 8 series: the 7 stocks and the Mag 7 index (price-only channels)


def m_logreg_volseries(d, f, c):
    """Non-image control: logistic regression on the flattened 14 x 48 ln|f| series."""
    return _sk(make_lr, LR_GRID, d["series_vol"].reshape(len(d["y"]), -1), d, f)


def m_volgaf_cnn(d, f, c):
    """Idea 1 CNN on merged GAF images of the ln|f| series (14 channels)."""
    x = c.setdefault("merged_vol", merged(d["phi_vol"]))
    return np.mean([train_cnn(lambda: MergedSmallCNN(14), x, d["y"], f, s) for s in SEEDS], axis=0)


def m_volgaf_cnn_micro(d, f, c):
    """Same, price-only channels (proposal question 1: do macro channels help?)."""
    x = c.setdefault("merged_vol", merged(d["phi_vol"]))[:, :N_MICRO]
    return np.mean([train_cnn(lambda: MergedSmallCNN(N_MICRO), x, d["y"], f, s) for s in SEEDS], axis=0)


def m_volgaf_tokens(d, f, c):
    x = c.setdefault("merged_vol", merged(d["phi_vol"]))
    return np.mean([train_cnn(lambda: SeriesTokenNet(14), x, d["y"], f, s, lr=3e-4, wd=1e-2, augment=True)
                    for s in SEEDS], axis=0)


def m_volgaf_resnet(d, f, c):
    """Proposal question 2, part 1: ResNet-34 (notebook 03 stem) on the volatility-aware merged GAF."""
    import ablation_study as ab
    x = c.setdefault("merged_vol", merged(d["phi_vol"]))
    return np.mean([train_cnn(lambda: ab.make_resnet34(14), x, d["y"], f, s) for s in SEEDS[:2]], axis=0)


def m_volgaf_vil(d, f, c):
    """Proposal question 2, part 2: Vision-LSTM (ablation settings: dim 128, depth 6, 4x4 patches)."""
    import ablation_study as ab
    x = c.setdefault("merged_vol", merged(d["phi_vol"]))
    return np.mean([train_cnn(lambda: ab.ViLClassifier(14), x, d["y"], f, s) for s in SEEDS[:2]], axis=0)


class HarPlusCNN(nn.Module):
    """Idea 6 on the volatility target: logit = HAR logistic regression + a small CNN correction from the image.
    The CNN's last layer starts at zero, so training starts exactly at a linear HAR model."""

    def __init__(self, n_har, in_ch=14):
        super().__init__()
        self.linear = nn.Linear(n_har, 1)
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 1))
        nn.init.zeros_(self.cnn[-1].weight)
        nn.init.zeros_(self.cnn[-1].bias)

    def forward(self, h, m):
        return (self.linear(h) + self.cnn(m)).squeeze(1)


def train_har_cnn(h, x, y, f, seed, max_epochs=30, patience=5):
    torch.manual_seed(seed)
    mu, sd = h[f["train"]].mean(0), h[f["train"]].std(0) + 1e-8
    h = ((h - mu) / sd).astype(np.float32)
    model = HarPlusCNN(h.shape[1], x.shape[1]).to(DEVICE)
    opt = torch.optim.Adam([{"params": model.linear.parameters(), "weight_decay": 1e-3},
                            {"params": model.cnn.parameters(), "weight_decay": 1e-2}], lr=1e-3)
    t = lambda a, idx: torch.from_numpy(np.ascontiguousarray(a[idx]))
    htr, xtr, ytr = t(h, f["train"]), t(x, f["train"]), t(y, f["train"]).float()
    hva, xva, yva = t(h, f["val"]).to(DEVICE), t(x, f["val"]).to(DEVICE), t(y, f["val"]).float().to(DEVICE)
    bce = nn.functional.binary_cross_entropy_with_logits
    best, state, stale = np.inf, None, 0
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            loss = bce(model(htr[b].to(DEVICE), xtr[b].to(DEVICE)), ytr[b].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = bce(model(hva, xva), yva).item()
        if vl < best:
            best, stale, state = vl, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(t(h, f["test"]).to(DEVICE), t(x, f["test"]).to(DEVICE))).cpu().numpy()


def m_har_linear_torch(d, f, c):
    """Control for har_plus_cnn: the same training loop with the CNN branch removed (zero images)."""
    x = np.zeros((len(d["y"]), 14, 48, 48), dtype=np.float32)
    return np.mean([train_har_cnn(d["market"][HAR].to_numpy(), x, d["y"], f, s) for s in SEEDS], axis=0)


def m_har_plus_cnn(d, f, c):
    x = c.setdefault("merged_vol", merged(d["phi_vol"]))
    return np.mean([train_har_cnn(d["market"][HAR].to_numpy(), x, d["y"], f, s) for s in SEEDS], axis=0)


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}
# Seeds each neural method trains per fold (for progress / ETA); everything else is a fast sklearn fit
N_SEEDS = {**{k: 3 for k in ("idea1_cnn", "idea2_tokens", "idea2_tokens_reg", "volgaf_cnn", "volgaf_cnn_micro",
                             "volgaf_tokens", "har_plus_cnn", "har_linear_torch")},
           "volgaf_resnet": 2, "volgaf_vil": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--target", default="up", choices=D.TARGETS)
    args = ap.parse_args()
    global PRED_DIR
    suffix = ("" if args.horizon == 5 else f"_h{args.horizon}") + ("" if args.target == "up" else f"_{args.target}")
    PRED_DIR = PRED_DIR.parent / f"preds{suffix}"
    names = list(METHODS) if args.methods == ["all"] else args.methods
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    global PROG
    PROG = Progress(PROGRESS)
    d = D.load(args.horizon, args.target)
    fs = D.folds(d["meta"])
    test_idx = np.concatenate([f["test"] for f in fs])
    np.save(PRED_DIR.parent / f"test_idx{suffix}.npy", test_idx)
    cache = {}
    for name in names:
        path = PRED_DIR / f"{name}.npy"
        if path.exists() and not args.force:
            print(f"{name}: cached")
            continue
        t0 = time.time()
        PROG.ctx = {"method": name, "target": args.target, "horizon": args.horizon}
        emit("method_start", n_folds=len(fs), n_train=[len(f["train"]) for f in fs], n_seeds=N_SEEDS.get(name, 0))
        parts = []
        for k, f in enumerate(fs):
            PROG.ctx["fold"] = k
            emit("fold_start", n_train=len(f["train"]))
            parts.append(METHODS[name](d, f, cache))
            emit("fold_end")
        PROG.ctx.pop("fold")
        p = np.concatenate(parts)
        assert len(p) == len(test_idx)
        np.save(path, p)
        acc = ((p >= 0.5) == d["y"][test_idx]).mean()
        emit("method_end", accuracy=float(acc), seconds=time.time() - t0)
        print(f"{name:22s} acc {acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
