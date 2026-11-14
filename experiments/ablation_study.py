"""One-factor ablation study for Market Vision (GAF images -> 5-day up/down of the Mag 7 index).

Reuses the split, purge gap, model and training loop of notebooks/03_resnet34.ipynb, extended to
multi-channel inputs. Writes everything to results/ablation/<timestamp>/.

    .venv/bin/python experiments/ablation_study.py                 # full study
    .venv/bin/python experiments/ablation_study.py --configs baseline --seeds 490 --out-root /tmp/x
"""

import argparse
import json
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet34

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party"))
from vision_lstm import VisionLSTM2  # vendored NX-AI/vision-lstm @ 381ba95, see third_party/vision_lstm/VENDORED.txt

REPO_ROOT = Path(__file__).resolve().parent.parent
GAF_DIR = REPO_ROOT / "data" / "processed" / "gaf"
DATA_FILE = GAF_DIR / "MAG7_gaf_48d_stride5.npz"
WINDOWS_FILE = GAF_DIR / "MAG7_gaf_windows.csv"

# Notebook 03 settings
TARGET = "MAG7"  # the "market": equal-weight Mag 7 index
TEST_SIZE = 70
VAL_SIZE = 70
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
# Study settings
MAX_EPOCHS = 15
PATIENCE = 4
SEEDS = [490, 491]
TIME_BUDGET_MIN = 75
# Vision-LSTM: 48x48 input, 4x4 patches -> 12x12 = 144 tokens; depth counts VisionLSTM2 block pairs (each pair is
# one top-left->bottom-right block and one reversed block), so depth 6 = 12 mLSTM blocks
VIL = dict(dim=128, depth=6, patch_size=4)

MICRO = ["AAPL_return", "MSFT_return", "AMZN_return", "GOOGL_return", "META_return", "NVDA_return",
         "TSLA_return", "MAG7_return"]
MACRO_EXTRA = ["VIX_return", "TNX_change", "CURVE_change", "DXY_return", "HYG_return", "MAG7_mean_mspr"]
CHANNEL_SETS = {"micro": MICRO, "macro": MICRO + MACRO_EXTRA}

BASELINE = dict(encoding="gadf", channels="macro", class_weight="balanced", model="resnet34", label="zero")
# name -> (overrides of BASELINE, ablations whose table it appears in)
CONFIGS = {
    "baseline":     ({}, "ABCEFG"),
    "enc_gasf":     (dict(encoding="gasf"), "A"),
    "enc_both":     (dict(encoding="both"), "AD"),
    "ch_micro":     (dict(channels="micro"), "B"),
    "cw_none":      (dict(class_weight="none"), "C"),
    "cw_down2":     (dict(class_weight="down2"), "C"),
    "micro_both":   (dict(channels="micro", encoding="both"), "D"),
    "micro_gasf":   (dict(channels="micro", encoding="gasf"), "D"),
    "small_cnn":    (dict(model="small_cnn"), "E"),
    "label_median": (dict(label="median", class_weight="none"), "F"),
    "logreg":       (dict(model="logreg"), "G"),
    "vil_gadf_macro":      (dict(model="vil", patch_order="rowwise"), "H"),
    "vil_both_macro":      (dict(model="vil", patch_order="rowwise", encoding="both"), "H"),
    "vil_gadf_micro":      (dict(model="vil", patch_order="rowwise", channels="micro"), "H"),
    "vil_diag_gadf_macro": (dict(model="vil", patch_order="diagonal"), "H"),
    "vil_diag_both_macro": (dict(model="vil", patch_order="diagonal", encoding="both"), "H"),
}
ABLATIONS = {
    "A": ("Encoding (macro channels)", ["enc_gasf", "baseline", "enc_both"]),
    "B": ("Channel set (GADF)", ["ch_micro", "baseline"]),
    "C": ("Class weight", ["cw_none", "baseline", "cw_down2"]),
    "D": ("Channel set × encoding", ["micro_gasf", "enc_gasf", "ch_micro", "baseline", "micro_both", "enc_both"]),
    "E": ("Model capacity", ["baseline", "small_cnn"]),
    "F": ("Label definition", ["baseline", "label_median"]),
    "G": ("Non-image baseline", ["baseline", "logreg"]),
    "H": ("Vision-LSTM vs ResNet-34", ["baseline", "vil_gadf_macro", "vil_diag_gadf_macro", "enc_both",
                                       "vil_both_macro", "vil_diag_both_macro", "ch_micro", "vil_gadf_micro"]),
}
# (variant, reference) contrasts reported per ablation; D compares micro vs macro under each encoding
COMPARISONS = {
    **{k: [(n, "baseline") for n in ABLATIONS[k][1] if n != "baseline"] for k in "ABCEFG"},
    "D": [("micro_gasf", "enc_gasf"), ("ch_micro", "baseline"), ("micro_both", "enc_both")],
    "H": [("vil_gadf_macro", "baseline"), ("vil_both_macro", "enc_both"), ("vil_gadf_micro", "ch_micro"),
          ("vil_diag_gadf_macro", "vil_gadf_macro"), ("vil_diag_both_macro", "vil_both_macro")],
}
# Image models (everything except the logistic-regression baseline)
IMAGE_MODELS = {"resnet34": "ResNet-34", "small_cnn": "small CNN", "vil": "Vision-LSTM"}
METRICS = ["accuracy", "macro_f1", "balanced_accuracy", "roc_auc", "pred_up_share", "best_epoch"]

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# Plot styling (reference palette, light mode)
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
NEUTRAL = "#9a9893"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "font.size": 12, "axes.titlesize": 14, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "axes.axisbelow": True,
})


# ---------------------------------------------------------------- data

def load_data():
    data = np.load(DATA_FILE)
    windows = pd.read_csv(WINDOWS_FILE, parse_dates=["window_start", "window_end", "target_date"])
    feature_names = list(data["feature_names"])
    assert set(CHANNEL_SETS["macro"]) == set(feature_names), feature_names
    assert windows[f"{TARGET}_up"].to_numpy().tolist() == \
        data["labels_up_5d"][:, list(data["target_names"]).index(TARGET)].tolist()

    # Split exactly as notebook 03
    n = len(windows)
    purge = int(np.ceil((int(data["window_size"]) + int(data["forecast_horizon"])) / int(data["window_stride"])))
    test_idx = np.arange(n - TEST_SIZE, n)
    val_idx = np.arange(test_idx[0] - purge - VAL_SIZE, test_idx[0] - purge)
    train_idx = np.arange(val_idx[0] - purge)
    for a, b in [(train_idx, val_idx), (val_idx, test_idx)]:
        assert windows.target_date[a[-1]] < windows.window_start[b[0]], "Labels leak across splits"

    return dict(
        gasf=data["gasf"], gadf=data["gadf"],
        # Scaled series behind the images (polar angle phi = arccos(x), so x = cos(phi))
        series=np.cos(data["polar_angles"]).astype(np.float32),
        feature_names=feature_names, windows=windows,
        fwd_return=windows[f"{TARGET}_return_5d"].to_numpy(),
        split=dict(train=train_idx, val=val_idx, test=test_idx), purge=purge,
    )


def make_labels(d, label):
    r = d["fwd_return"]
    threshold = 0.0 if label == "zero" else float(np.median(r[d["split"]["train"]]))
    return (r > threshold).astype(np.int64), threshold


def make_inputs(d, cfg):
    ch = [d["feature_names"].index(c) for c in CHANNEL_SETS[cfg["channels"]]]
    if cfg["model"] == "logreg":
        return d["series"][:, ch].reshape(len(d["series"]), -1)
    if cfg["encoding"] == "both":
        return np.concatenate([d["gasf"][:, ch], d["gadf"][:, ch]], axis=1)
    return d[cfg["encoding"]][:, ch]


def class_weights(y_train, kind):
    if kind == "none":
        return None
    if kind == "balanced":
        counts = np.bincount(y_train, minlength=2)
        return len(y_train) / (2 * counts)
    if kind == "down2":
        return np.array([2.0, 1.0])
    raise ValueError(kind)


# ---------------------------------------------------------------- models

def make_resnet34(in_channels):
    # Notebook 03: random init, 3x3 stride-1 stem, max-pool kept
    model = resnet34(weights=None, num_classes=2)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
    return model


def make_small_cnn(in_channels):
    layers, c_in = [], in_channels
    for c_out in (32, 64, 128):
        layers += [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                   nn.MaxPool2d(2)]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 2))


def diagonal_order(h, w):
    """Rowwise token indices sorted along anti-diagonals (i + j constant), top-left to bottom-right."""
    return sorted(range(h * w), key=lambda r: (r // w + r % w, r // w))


class PermutedScan(nn.Module):
    """Runs an mLSTM cell over the tokens in a different order, then restores the original order.

    Only the recurrent scan is reordered; the block's 2D conv still sees the real 12x12 patch grid."""

    def __init__(self, cell, order):
        super().__init__()
        self.cell = cell
        self.register_buffer("order", torch.as_tensor(order), persistent=False)
        self.register_buffer("inverse", torch.argsort(torch.as_tensor(order)), persistent=False)

    def forward(self, q, k, v):
        o = self.order
        return self.cell(q=q[:, o], k=k[:, o], v=v[:, o])[:, self.inverse]


class ViLClassifier(nn.Module):
    """Official VisionLSTM2 backbone (features mode), mean-pooled over tokens, linear head."""

    def __init__(self, in_channels, patch_order="rowwise"):
        super().__init__()
        self.backbone = VisionLSTM2(**VIL, input_shape=(in_channels, 48, 48), mode="features", pooling=None,
                                    output_shape=None)
        if patch_order == "diagonal":
            h, w = self.backbone.patch_embed.seqlens
            diag = diagonal_order(h, w)
            n = h * w
            for pair in self.backbone.blocks:
                # forward blocks see tokens in rowwise order; reversed blocks see them flipped (position p is
                # rowwise index n-1-p), so their scan runs the anti-diagonals backwards
                fwd, bwd = pair.rowwise_from_top_left.layer, pair.rowwise_from_bot_right.layer
                fwd.mlstm_cell = PermutedScan(fwd.mlstm_cell, diag)
                bwd.mlstm_cell = PermutedScan(bwd.mlstm_cell, [n - 1 - r for r in reversed(diag)])
        elif patch_order != "rowwise":
            raise ValueError(patch_order)
        self.head = nn.Linear(VIL["dim"], 2)

    def forward(self, x):
        return self.head(self.backbone(x).mean(dim=1))


def make_model(cfg, in_channels):
    if cfg["model"] == "resnet34":
        return make_resnet34(in_channels)
    if cfg["model"] == "small_cnn":
        return make_small_cnn(in_channels)
    if cfg["model"] == "vil":
        return ViLClassifier(in_channels, cfg.get("patch_order", "rowwise"))
    raise ValueError(cfg["model"])


def count_params(cfg, in_features):
    if cfg["model"] == "logreg":
        return in_features + 1
    return sum(p.numel() for p in make_model(cfg, in_features).parameters())


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loader(x, y, idx, shuffle):
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(x[idx])), torch.from_numpy(y[idx]))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def run_epoch(model, dl, weight, opt=None):
    model.train(opt is not None)
    total_loss, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for xb, yb in dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = nn.functional.cross_entropy(model(xb), yb, weight=weight)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total_loss += loss.item() * len(yb)
            n += len(yb)
    return total_loss / n


def train_cnn(x, y, split, cfg, seed):
    seed_everything(seed)
    model = make_model(cfg, x.shape[1]).to(DEVICE)
    w = class_weights(y[split["train"]], cfg["class_weight"])
    weight = None if w is None else torch.tensor(w, dtype=torch.float32, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    train_dl, val_dl = loader(x, y, split["train"], True), loader(x, y, split["val"], False)

    history, best_loss, best_epoch, best_state, stale = [], np.inf, 0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        tr_loss = run_epoch(model, train_dl, weight, opt)
        va_loss = run_epoch(model, val_dl, weight)
        history.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss))
        if va_loss < best_loss:
            best_loss, best_epoch, stale = va_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_up = torch.cat([model(xb.to(DEVICE)).softmax(1)[:, 1].cpu()
                          for xb, _ in loader(x, y, split["test"], False)]).numpy()
    return p_up, best_epoch, history, w


def train_logreg(x, y, split, cfg, seed):
    seed_everything(seed)
    w = class_weights(y[split["train"]], cfg["class_weight"])
    cw = None if w is None else {0: w[0], 1: w[1]}
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight=cw, max_iter=5000))
    clf.fit(x[split["train"]], y[split["train"]])
    return clf.predict_proba(x[split["test"]])[:, 1], np.nan, [], w


# ---------------------------------------------------------------- metrics

def score(y_true, p_up):
    y_pred = (p_up >= 0.5).astype(int)
    return dict(
        accuracy=accuracy_score(y_true, y_pred),
        macro_f1=f1_score(y_true, y_pred, average="macro", zero_division=0),
        balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        roc_auc=roc_auc_score(y_true, p_up),
        pred_up_share=y_pred.mean(),
    )


def always_up(y_true):
    s = score(y_true, np.ones(len(y_true)))
    return {k: s[k] for k in ("accuracy", "macro_f1", "balanced_accuracy")}


# ---------------------------------------------------------------- reporting

def fmt(mean, std, digits=3):
    if pd.isna(mean):
        return "–"
    return f"{mean:.{digits}f} ± {std:.{digits}f}" if not pd.isna(std) else f"{mean:.{digits}f}"


def backfill(runs):
    """Fill n_params / sec_per_epoch for rows written before those columns existed."""
    runs = runs.copy()
    for col in ("n_params", "sec_per_epoch"):
        if col not in runs:
            runs[col] = np.nan
    for i, r in runs[runs.status == "ok"].iterrows():
        if pd.isna(r.n_params):
            cfg = {**BASELINE, **CONFIGS[r.config][0]}
            runs.at[i, "n_params"] = count_params(cfg, int(r.in_features))
        if pd.isna(r.sec_per_epoch) and r.epochs_run > 0:
            runs.at[i, "sec_per_epoch"] = r.seconds / r.epochs_run
    return runs


def summarize(runs):
    ok = runs[runs.status == "ok"]
    g = ok.groupby("config")
    summary = g[METRICS + ["always_up_accuracy", "always_up_macro_f1", "always_up_balanced_accuracy",
                           "n_test", "seconds", "sec_per_epoch", "n_params"]].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary["n_runs"] = g.size()
    summary["n_collapsed"] = g.pred_up_share.apply(lambda s: int(((s == 0) | (s == 1)).sum()))
    return summary.reindex([c for c in CONFIGS if c in summary.index])


def se_acc(p, n):
    return float(np.sqrt(p * (1 - p) / n))


def compare(summary, variant, ref):
    v, r = summary.loc[variant], summary.loc[ref]
    se = se_acc(r.accuracy_mean, r.n_test_mean)
    d_acc = v.accuracy_mean - r.accuracy_mean
    d_bal = v.balanced_accuracy_mean - r.balanced_accuracy_mean
    d_auc = v.roc_auc_mean - r.roc_auc_mean
    verdict = "within noise" if abs(d_acc) <= se else ("exceeds noise, better" if d_acc > 0 else "exceeds noise, worse")
    return dict(d_acc=d_acc, d_bal=d_bal, d_auc=d_auc, se=se, verdict=verdict)


def write_summary_md(out, runs, summary, cfg_meta):
    L = ["# Market Vision ablation study", ""] + overview(runs, summary, cfg_meta)
    L += [f"Setup: test split {cfg_meta['split']['test']['n']} "
          f"windows ({cfg_meta['split']['test']['from']} → {cfg_meta['split']['test']['to']}). "
          f"Seeds {cfg_meta['seeds']}; values are mean ± std across seeds. "
          f"Device {cfg_meta['device']}; total runtime {cfg_meta['total_runtime_min']:.1f} min.", ""]
    L += ["Noise level: standard error of accuracy, SE = sqrt(p(1−p)/n_test) with p = the reference config's "
          "mean accuracy. A difference is called \"within noise\" when |Δaccuracy| ≤ SE. Caveat: the test split is "
          f"{cfg_meta['split']['test']['up_share']:.0%} up, so accuracy largely tracks how often a model predicts up "
          "(always-up scores the highest accuracy here). An accuracy gain that exceeds noise with little change in "
          "balanced accuracy or AUC is a threshold shift, not better ranking; read Δbal.acc and ΔAUC alongside it.", ""]
    if cfg_meta.get("dropped_configs"):
        L += [f"**Dropped for time budget:** {', '.join(cfg_meta['dropped_configs'])}", ""]
    failed = runs[runs.status != "ok"]
    if len(failed):
        L += ["**Failed runs:** " + "; ".join(f"{r.config} seed {r.seed}: {r.error}" for r in failed.itertuples()), ""]

    cols = ["accuracy", "macro_f1", "balanced_accuracy", "roc_auc", "pred_up_share", "best_epoch"]
    L += ["## 1. Results by ablation", ""]
    takeaways = {}
    for key, (title, names) in ABLATIONS.items():
        names = [n for n in names if n in summary.index]
        L += [f"### {key}. {title}", ""]
        if not names:
            L += ["Not run.", ""]
            continue
        extra = ["model", "params", "s/epoch"] if key == "H" else []
        L += ["| config | " + " | ".join(extra + cols) + " |", "|---" * (len(extra) + len(cols) + 1) + "|"]
        for n in names:
            s = summary.loc[n]
            label = f"**{n}**" if n == "baseline" else n
            cfg = {**BASELINE, **CONFIGS[n][0]}
            info = [IMAGE_MODELS.get(cfg["model"], cfg["model"]) + (f" ({cfg['patch_order']})" if cfg["model"] == "vil" else ""),
                    f"{s.n_params_mean:,.0f}", f"{s.sec_per_epoch_mean:.1f}"] if extra else []
            L.append(f"| {label} | " + " | ".join(info + [
                fmt(s[f"{c}_mean"], s[f"{c}_std"], 1 if c == "best_epoch" else 3) for c in cols]) + " |")
        # Always-up row(s): one per label definition present in the table
        for lab in dict.fromkeys(CONFIGS[n][0].get("label", "zero") for n in names):
            n = next(n for n in names if CONFIGS[n][0].get("label", "zero") == lab)
            s = summary.loc[n]
            name = "always up" + (" (median label)" if lab == "median" else "")
            L.append(f"| *{name}* | " + "– | " * len(extra) + f"{s.always_up_accuracy_mean:.3f} | {s.always_up_macro_f1_mean:.3f} | "
                     f"{s.always_up_balanced_accuracy_mean:.3f} | 0.500 | 1.000 | – |")
        if key == "H":
            L += ["", "params = trainable parameters; s/epoch = run wall time ÷ epochs run (includes model setup and "
                  f"test inference; device {DEVICE}). Vision-LSTM: official VisionLSTM2, dim {VIL['dim']}, "
                  f"{VIL['depth']} block pairs (= {2 * VIL['depth']} mLSTM blocks, alternating scan direction), "
                  f"{VIL['patch_size']}×{VIL['patch_size']} patches → 144 tokens, mean-pooled, linear head. "
                  "\"diagonal\" reorders only the mLSTM scan along anti-diagonals (i + j constant); the blocks' 2D "
                  "convolution still sees the real patch grid."]
        L.append("")

        parts = []
        for n, ref in COMPARISONS[key]:
            if n not in summary.index or ref not in summary.index:
                continue
            c = compare(summary, n, ref)
            parts.append(f"{n} vs {ref}: Δacc {c['d_acc']:+.3f} ({c['verdict']}, SE {c['se']:.3f}), "
                         f"Δbal.acc {c['d_bal']:+.3f}, ΔAUC {c['d_auc']:+.3f}")
        takeaways[key] = parts
    L += ["## 2. Takeaways (effect vs noise)", ""]
    for key, parts in takeaways.items():
        L.append(f"- **{key}. {ABLATIONS[key][0]}:** " + ("; ".join(parts) + "." if parts else "nothing to compare."))
    L.append("")

    L += ["## 3. Collapsed runs (all test predictions in one class)", ""]
    ok = runs[runs.status == "ok"]
    col = ok[(ok.pred_up_share == 0) | (ok.pred_up_share == 1)]
    if len(col):
        for r in col.itertuples():
            L.append(f"- {r.config}, seed {r.seed}: pred_up_share = {r.pred_up_share:.0f} "
                     f"(always predicts {'up' if r.pred_up_share == 1 else 'down'})")
    else:
        L.append("- None: every run predicted both classes on the test split.")
    near = ok[((ok.pred_up_share > 0) & (ok.pred_up_share <= 0.1)) | ((ok.pred_up_share < 1) & (ok.pred_up_share >= 0.9))]
    for r in near.itertuples():
        L.append(f"- Near-collapse: {r.config}, seed {r.seed}: pred_up_share = {r.pred_up_share:.3f}")
    L.append("")

    L += ["## 4. Key findings", ""] + key_findings(summary, ok) + [""]
    L += ["## Figures", "", *[f"- `figures/{f}`" for f in FIGURES], ""]
    (out / "SUMMARY.md").write_text("\n".join(L))


def overview(runs, summary, cfg_meta):
    sp = cfg_meta["split"]
    L = ["## Overview", ""]
    L.append("- **Target:** 5-day direction of the equal-weight Mag 7 index, not AAPL as in notebook 03. The question "
             "is whether *the market* goes up, and the study feeds all 8–14 market-wide channels into one model; the "
             "index is the target that matches those inputs (notebook 03 pairs AAPL with AAPL's own channel only).")
    L.append("- **Share of windows labelled up (index, return > 0):** "
             + ", ".join(f"{k} {sp[k]['up_share']:.1%} (n={sp[k]['n']}, {sp[k]['from']} → {sp[k]['to']})"
                         for k in ("train", "val", "test"))
             + f"; purge gap {cfg_meta['purge_windows']} windows between splits.")
    if "logreg" in summary.index:
        lr = summary.loc["logreg"]
        img = summary.drop(index="logreg")
        wins = {m: (lr[f"{m}_mean"] > img[f"{m}_mean"]).all() for m in ("roc_auc", "balanced_accuracy")}
        best = {m: (img[f"{m}_mean"].idxmax(), img[f"{m}_mean"].max()) for m in wins}
        kinds = ", ".join(dict.fromkeys(IMAGE_MODELS[{**BASELINE, **CONFIGS[n][0]}["model"]] for n in img.index))
        text = {True: "beats every image-model config", False: "does not beat every image-model config"}
        L.append(f"- **Logistic regression (G) vs the {len(img)} image-model configs ({kinds}):** on mean test AUC it "
                 f"{text[wins['roc_auc']]} "
                 f"({lr.roc_auc_mean:.3f} vs best image model {best['roc_auc'][0]} {best['roc_auc'][1]:.3f}); on mean "
                 f"balanced accuracy it {text[wins['balanced_accuracy']]} ({lr.balanced_accuracy_mean:.3f} vs best "
                 f"{best['balanced_accuracy'][0]} {best['balanced_accuracy'][1]:.3f}). Logistic regression is "
                 "deterministic, so its two seeds are identical (std 0).")
    ok = runs[runs.status == "ok"]
    n_col = int(((ok.pred_up_share == 0) | (ok.pred_up_share == 1)).sum())
    L.append(f"- **Collapsed runs:** {n_col} of {len(runs)} runs predicted a single class for every test window "
             f"(details in section 3).")
    return L + [""]


def key_findings(summary, ok):
    F = []
    b = summary.loc["baseline"]
    se = se_acc(b.accuracy_mean, b.n_test_mean)
    zero = summary[[CONFIGS[n][0].get("label", "zero") == "zero" for n in summary.index]]
    beats = zero[zero.accuracy_mean - zero.always_up_accuracy_mean > se]
    F.append(f"- **Nothing beats \"always up\" ({b.always_up_accuracy_mean:.3f} accuracy), and the ResNet-34 baseline "
             f"is at chance.** {len(beats)} of {len(zero)} configs on the >0 label beat always-up by more than one SE "
             f"(±{se:.3f}; closest: {zero.accuracy_mean.idxmax()} at {zero.accuracy_mean.max():.3f}). The baseline has "
             f"balanced accuracy {b.balanced_accuracy_mean:.3f} and AUC {b.roc_auc_mean:.3f}.")
    img_ok = ok[ok.config != "logreg"]
    above = [n for n, g in img_ok.groupby("config", sort=False) if (g.roc_auc > 0.5).all()]
    F.append(f"- **{len(above)} of {img_ok.config.nunique()} image-model configs rank above chance (AUC > 0.5) on both "
             "seeds**" + (": " + ", ".join(f"{n} ({summary.loc[n].roc_auc_mean:.3f})" for n in above) if above else "")
             + ". Small margins on 70 windows and 2 seeds: leads to re-test, not results.")
    if "logreg" in summary.index:
        lr = summary.loc["logreg"]
        img = summary.drop(index="logreg")
        F.append(f"- **A linear model on the raw 48-day series beats every image model** on AUC ({lr.roc_auc_mean:.3f} "
                 f"vs best {img.roc_auc_mean.max():.3f}) and balanced accuracy ({lr.balanced_accuracy_mean:.3f} vs best "
                 f"{img.balanced_accuracy_mean.max():.3f})" if (lr.roc_auc_mean > img.roc_auc_mean).all()
                 and (lr.balanced_accuracy_mean > img.balanced_accuracy_mean).all() else
                 f"- **Logistic regression on the raw 48-day series** reaches AUC {lr.roc_auc_mean:.3f} and balanced "
                 f"accuracy {lr.balanced_accuracy_mean:.3f} (best image model: AUC {img.roc_auc_mean.max():.3f}, "
                 f"balanced accuracy {img.balanced_accuracy_mean.max():.3f})")
        F[-1] += f"; its accuracy {lr.accuracy_mean:.3f} is still below always-up."
    pairs = [(v, r) for v, r in COMPARISONS["H"][:3] if v in summary.index and r in summary.index]
    if pairs:
        d_auc = [summary.loc[v].roc_auc_mean - summary.loc[r].roc_auc_mean for v, r in pairs]
        vil = [n for n in summary.index if CONFIGS[n][0].get("model") == "vil"]
        res = [r for _, r in pairs]
        p_ratio = summary.loc[res].n_params_mean.mean() / summary.loc[vil].n_params_mean.mean()
        t_ratio = summary.loc[vil].sec_per_epoch_mean.mean() / summary.loc[res].sec_per_epoch_mean.mean()
        diag = [(v, summary.loc[v].roc_auc_mean - summary.loc[r].roc_auc_mean, summary.loc[v].roc_auc_mean)
                for v, r in COMPARISONS["H"][3:] if v in summary.index and r in summary.index]
        F.append(f"- **Vision-LSTM performs about the same as ResNet-34** on matching inputs (ΔAUC "
                 + ", ".join(f"{x:+.3f}" for x in d_auc) + f"; largest |ΔAUC| {max(map(abs, d_auc)):.3f}) with "
                 f"{p_ratio:.0f}× fewer parameters, but is {t_ratio:.1f}× slower per epoch on {DEVICE}. Diagonal scan vs "
                 "rowwise: " + "; ".join(f"{v} ΔAUC {x:+.3f} (AUC {a:.3f})" for v, x, a in diag) + ".")
    cw = [n for n in ("cw_none", "baseline", "cw_down2") if n in summary.index]
    if len(cw) > 1:
        F.append("- **Class weighting only moves the threshold:** predicted-up share "
                 + " → ".join(f"{summary.loc[n].pred_up_share_mean:.2f}" for n in cw)
                 + " (none → balanced → down×2) while AUC stays " + "/".join(f"{summary.loc[n].roc_auc_mean:.2f}" for n in cw)
                 + " and balanced accuracy ≈ 0.50.")
    n_col = int(((ok.pred_up_share == 0) | (ok.pred_up_share == 1)).sum())
    F.append(f"- **Image models overfit almost immediately and are unstable:** median best epoch "
             f"{img_ok.best_epoch.median():.0f} of 15, {n_col} of {len(ok)} runs collapsed to one class, and the mean "
             f"seed-to-seed std of accuracy ({img_ok.groupby('config').accuracy.std().mean():.3f}) is about the size of "
             "the sampling SE.")
    return F


FIGURES = ["ablation_bars.png", "encoding_compare.png", "class_weight_compare.png", "curves_baseline.png",
           "example_inputs.png", "resnet_vs_vil.png"]


def make_figures(out, runs, summary, histories, d):
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    ok = runs[runs.status == "ok"]

    # 1. AUC by config
    names = list(summary.index)
    fig, ax = plt.subplots(figsize=(max(12, 0.85 * len(names)), 5.8))
    kind = {n: "ResNet-34 baseline" if n == "baseline" else
            {"resnet34": "ResNet-34 / small CNN variant", "small_cnn": "ResNet-34 / small CNN variant",
             "vil": "Vision-LSTM", "logreg": "logistic regression"}[{**BASELINE, **CONFIGS[n][0]}["model"]] for n in names}
    palette = {"ResNet-34 baseline": SERIES[0], "ResNet-34 / small CNN variant": SERIES[1], "Vision-LSTM": SERIES[2],
               "logistic regression": NEUTRAL}
    ax.bar(names, summary.roc_auc_mean, yerr=summary.roc_auc_std.fillna(0), color=[palette[kind[n]] for n in names],
           width=0.6, error_kw=dict(ecolor=INK, capsize=4, lw=1.2), edgecolor=SURFACE, linewidth=2)
    present = dict.fromkeys(kind[n] for n in names)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=palette[k]) for k in present], present, frameon=False,
              loc="upper left", ncols=len(present), fontsize=11)
    for i, n in enumerate(names):
        pts = ok[ok.config == n].roc_auc
        ax.scatter([i] * len(pts), pts, color=INK, s=18, zorder=3)
    ax.axhline(0.5, ls="--", color=INK_2, lw=1.2)
    ax.text(-0.45, 0.505, "chance (0.5)", ha="left", va="bottom", color=INK_2, fontsize=11)
    ax.set_ylabel("Test ROC AUC")
    ax.set_ylim(min(0.3, summary.roc_auc_mean.min() - 0.1), max(0.78, summary.roc_auc_mean.max() + 0.15))
    ax.set_title("Test AUC by config (bar = mean, whisker = seed std, dots = seeds)")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_bars.png", dpi=150)
    plt.close(fig)

    # 2. Encoding comparison, micro vs macro
    grid = {("macro", "gasf"): "enc_gasf", ("macro", "gadf"): "baseline", ("macro", "both"): "enc_both",
            ("micro", "gasf"): "micro_gasf", ("micro", "gadf"): "ch_micro", ("micro", "both"): "micro_both"}
    fig, ax = plt.subplots(figsize=(9, 5.5))
    width = 0.26
    for j, enc in enumerate(["gasf", "gadf", "both"]):
        for i, chs in enumerate(["micro", "macro"]):
            n = grid[(chs, enc)]
            xpos = i + (j - 1) * (width + 0.02)
            if n is None or n not in summary.index:
                ax.text(xpos, 0.02, "not run", rotation=90, ha="center", va="bottom", color=INK_2, fontsize=10)
                continue
            s = summary.loc[n]
            ax.bar(xpos, s.balanced_accuracy_mean, width, yerr=s.balanced_accuracy_std, color=SERIES[j],
                   label=enc.upper() if enc != "both" else "GASF+GADF", error_kw=dict(ecolor=INK, capsize=4))
            ax.text(xpos, s.balanced_accuracy_mean + (s.balanced_accuracy_std or 0) + 0.01,
                    f"{s.balanced_accuracy_mean:.2f}", ha="center", va="bottom", fontsize=10, color=INK)
    ax.axhline(0.5, ls="--", color=INK_2, lw=1.2)
    ax.set_xticks([0, 1], ["micro (8 ch: Mag 7 + index)", "macro (14 ch: + VIX, rates, $, credit, sentiment)"])
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), frameon=False, loc="upper left", ncols=3)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Test balanced accuracy")
    ax.set_title("Encoding × channel set (mean ± seed std; dashed = chance)")
    fig.tight_layout()
    fig.savefig(fig_dir / "encoding_compare.png", dpi=150)
    plt.close(fig)

    # 3. Class weights
    cw = [n for n in ("cw_none", "baseline", "cw_down2") if n in summary.index]
    cw_label = {"cw_none": "none", "baseline": "balanced", "cw_down2": "down ×2"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, m, title in [(axes[0], "pred_up_share", "Share of test windows predicted up"),
                         (axes[1], "balanced_accuracy", "Test balanced accuracy")]:
        mean, std = summary.loc[cw, f"{m}_mean"], summary.loc[cw, f"{m}_std"].fillna(0)
        yerr = [mean - (mean - std).clip(lower=0), (mean + std).clip(upper=1) - mean]  # clipped to [0, 1]
        ax.bar([cw_label[n] for n in cw], mean, yerr=yerr, color=SERIES[0], width=0.55,
               error_kw=dict(ecolor=INK, capsize=4))
        for i, n in enumerate(cw):
            pts = ok[ok.config == n][m]
            ax.scatter([i] * len(pts), pts, color=INK, s=18, zorder=3)
        ax.set_ylim(0, 1.2)  # headroom above 1.0 for the legend
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_title(title)
        ax.set_xlabel("class weight on loss")
    axes[0].axhline(summary.loc["baseline"].always_up_accuracy_mean if "baseline" in summary.index else 0.5,
                    ls=":", color=INK_2, lw=1.5, label="actual up share of test windows")
    axes[0].legend(frameon=False, loc="upper right", fontsize=10)
    axes[1].axhline(0.5, ls="--", color=INK_2, lw=1.2, label="chance")
    axes[1].legend(frameon=False, loc="upper right", fontsize=10)
    fig.suptitle("Class weighting: bar = mean, whisker = seed std (clipped to 0–1), dots = seeds")
    fig.tight_layout()
    fig.savefig(fig_dir / "class_weight_compare.png", dpi=150)
    plt.close(fig)

    # 4. Baseline learning curves, seed 490
    h = histories[(histories.config == "baseline") & (histories.seed == SEEDS[0])]
    if len(h):
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.plot(h.epoch, h.train_loss, color=SERIES[0], lw=2, marker="o", ms=6, label="train")
        ax.plot(h.epoch, h.val_loss, color=SERIES[1], lw=2, marker="o", ms=6, label="validation")
        best = runs[(runs.config == "baseline") & (runs.seed == SEEDS[0])].best_epoch.iloc[0]
        ax.axvline(best, ls="--", color=INK_2, lw=1)
        ax.text(best + 0.1, ax.get_ylim()[1] * 0.95, f"kept: epoch {int(best)}", color=INK_2, fontsize=10, va="top")
        ax.set_xlabel("epoch")
        ax.set_xticks(h.epoch)
        ax.set_ylabel("class-weighted cross-entropy")
        ax.set_title(f"Baseline learning curves (seed {SEEDS[0]})")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(fig_dir / "curves_baseline.png", dpi=150)
        plt.close(fig)

    # 6. ResNet-34 vs Vision-LSTM (rowwise, diagonal) on matching inputs, logistic regression as reference
    groups = {"GADF, macro (14 ch)": ["baseline", "vil_gadf_macro", "vil_diag_gadf_macro"],
              "GASF+GADF, macro (28 ch)": ["enc_both", "vil_both_macro", "vil_diag_both_macro"]}
    models = ["ResNet-34", "Vision-LSTM (rowwise)", "Vision-LSTM (diagonal)"]
    if any(n in summary.index for g in groups.values() for n in g[1:]):
        fig, ax = plt.subplots(figsize=(10, 5.8))
        width = 0.26
        for i, (gname, cfgs) in enumerate(groups.items()):
            for j, (n, mname) in enumerate(zip(cfgs, models)):
                xpos = i + (j - 1) * (width + 0.02)
                if n not in summary.index:
                    ax.text(xpos, 0.32, "not run", rotation=90, ha="center", va="bottom", color=INK_2, fontsize=10)
                    continue
                s = summary.loc[n]
                ax.bar(xpos, s.roc_auc_mean, width, yerr=s.roc_auc_std, color=SERIES[j], label=mname,
                       error_kw=dict(ecolor=INK, capsize=4))
                pts = ok[ok.config == n].roc_auc
                ax.scatter([xpos] * len(pts), pts, color=INK, s=16, zorder=3)
                ax.text(xpos, max(s.roc_auc_mean + (s.roc_auc_std or 0), pts.max()) + 0.01, f"{s.roc_auc_mean:.2f}",
                        ha="center", va="bottom", fontsize=10, color=INK)
        ticks, labels = [0, 1], list(groups)
        if "logreg" in summary.index:
            lr = summary.loc["logreg"]
            ax.bar(2, lr.roc_auc_mean, width, color=NEUTRAL, label="logistic regression (raw series)")
            ax.text(2, lr.roc_auc_mean + 0.01, f"{lr.roc_auc_mean:.2f}", ha="center", va="bottom", fontsize=10, color=INK)
            ticks, labels = ticks + [2], labels + ["reference:\nlogistic regression"]
        ax.axhline(0.5, ls="--", color=INK_2, lw=1.2, label="chance (0.5)")
        ax.set_xticks(ticks, labels)
        ax.set_ylim(0.3, 0.8)
        ax.set_ylabel("Test ROC AUC")
        ax.set_title("ResNet-34 vs Vision-LSTM (bar = mean, whisker = seed std, dots = seeds)")
        handles, hl = ax.get_legend_handles_labels()
        uniq = dict(zip(hl, handles))
        ax.legend(uniq.values(), uniq.keys(), frameon=False, loc="upper left", ncols=2, fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "resnet_vs_vil.png", dpi=150)
        plt.close(fig)

    # 5. Example GASF / GADF of the index channel for one test window
    i = d["split"]["test"][-1]
    c = d["feature_names"].index("MAG7_return")
    w = d["windows"].iloc[i]
    y0, _ = make_labels(d, "zero")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), gridspec_kw=dict(width_ratios=[1.2, 1, 1], wspace=0.3))
    axes[0].plot(np.arange(48), d["series"][i, c], color=SERIES[0], lw=2)
    axes[0].set(title="Scaled index return (input series)", xlabel="day in window", ylim=(-1.05, 1.05))
    for ax, enc in zip(axes[1:], ["gasf", "gadf"]):
        im = ax.imshow(d[enc][i, c], cmap="RdBu_r", vmin=-1, vmax=1, origin="lower")
        ax.set(title=enc.upper(), xlabel="day", ylabel="day" if enc == "gasf" else "")
        ax.grid(False)
    fig.colorbar(im, ax=axes[1:], shrink=0.85)
    fig.suptitle(f"Mag 7 index channel, test window {w.window_start:%Y-%m-%d} → {w.window_end:%Y-%m-%d} "
                 f"(next 5 days: {'up' if y0[i] else 'down'}, {w[f'{TARGET}_return_5d']:+.2%})", y=1.06)
    fig.savefig(fig_dir / "example_inputs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main

def git_commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip()
        return sha + (" (uncommitted changes present)" if dirty else "")
    except Exception as e:
        return f"unknown ({e})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    ap.add_argument("--out-root", default=str(REPO_ROOT / "results" / "ablation"))
    ap.add_argument("--replot", help="redraw figures and SUMMARY.md from an existing results directory")
    ap.add_argument("--append", help="run --configs and add them to an existing results directory")
    ap.add_argument("--budget-min", type=float, help="append mode: time budget in minutes for the new configs")
    ap.add_argument("--drop-order", nargs="*", default=[], help="append mode: configs to drop first if over budget")
    args = ap.parse_args()

    if args.replot or args.append:
        out = Path(args.replot or args.append)
        runs = backfill(pd.read_csv(out / "runs.csv"))
        histories = pd.read_csv(out / "histories.csv")
        cfg_meta = json.loads((out / "config.json").read_text())
        if args.append:
            t_start, d = time.time(), load_data()
            new = [n for n in args.configs if n not in set(runs.config)]
            dropped, n_before, budget_done = [], len(runs), False
            for name in list(new):
                if name in dropped:
                    continue
                for seed in args.seeds:
                    if args.budget_min and not budget_done and len(runs) > n_before:
                        budget_done = True
                        # After the first appended run: estimate the rest at that run's cost, drop in --drop-order
                        per_run = runs.iloc[-1].seconds
                        est = per_run * (len(new) * len(args.seeds) - 1) / 60
                        print(f"Budget check: {per_run:.0f}s per run -> ≈{est:.0f} min for {len(new)} configs "
                              f"(budget {args.budget_min} min)", flush=True)
                        for drop in args.drop_order:
                            if est > args.budget_min and drop in new and drop != name:
                                dropped.append(drop)
                                est -= per_run * len(args.seeds) / 60
                        if dropped:
                            print(f"Dropping for time budget: {dropped}", flush=True)
                    row, hist = run_one(d, name, seed)
                    runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
                    histories = pd.concat([histories, pd.DataFrame(hist)], ignore_index=True)
                    runs.to_csv(out / "runs.csv", index=False)
                    histories.to_csv(out / "histories.csv", index=False)
                cfg_meta["configs"][name] = {**BASELINE, **CONFIGS[name][0]}
            cfg_meta["ablations"] = {k: dict(title=t, configs=c, comparisons=COMPARISONS[k])
                                     for k, (t, c) in ABLATIONS.items()}
            new = [n for n in new if n not in dropped]
            cfg_meta["appended_configs"] = cfg_meta.get("appended_configs", []) + new
            if dropped:
                cfg_meta["dropped_configs"] = cfg_meta.get("dropped_configs", []) + dropped
            if any(CONFIGS[n][0].get("model") == "vil" for n in new):
                cfg_meta["vision_lstm"] = dict(
                    implementation="official VisionLSTM2 from NX-AI/vision-lstm @ 381ba95c95c901a2ebc8aa6eabc13e34078e0e29 "
                                   "(vendored unmodified in experiments/third_party/vision_lstm; not pip-installable)",
                    **VIL, depth_meaning="block pairs; each pair = forward + reversed mLSTM block (12 mLSTM blocks)",
                    tokens="48x48 / 4x4 patches = 12x12 = 144", head="features mode, mean-pool over tokens, Linear(128, 2)",
                    patch_orders=dict(rowwise="official alternating rowwise scan",
                                      diagonal="mLSTM scan reordered along anti-diagonals (i + j constant, ties by i); "
                                               "reversed blocks scan the same order backwards; 2D conv unchanged"),
                    training="same split, purge gap, Adam lr 1e-3, wd 1e-4, batch 32, 15 epochs, patience 4 as ResNet-34",
                    device=str(DEVICE))
            cfg_meta["per_run_columns"] = dict(n_params="trainable parameters (logreg: coefficients + intercept)",
                                               sec_per_epoch="run wall time / epochs run")
            cfg_meta["total_runtime_min"] += (time.time() - t_start) / 60
            cfg_meta["git_commit"] = git_commit()
            (out / "config.json").write_text(json.dumps(cfg_meta, indent=2, default=str))
        summary = summarize(runs)
        summary.to_csv(out / "summary.csv")
        make_figures(out, runs, summary, histories, load_data())
        write_summary_md(out, runs, summary, cfg_meta)
        print(f"Updated summary, figures and SUMMARY.md in {out}")
        return

    t_start = time.time()
    out = Path(args.out_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    d = load_data()
    split = d["split"]
    print(f"Device {DEVICE}; writing to {out}")

    # Run order: baseline first (its timing drives the budget check), the optional E and F last
    order = [n for n in CONFIGS if n in args.configs and n not in ("small_cnn", "label_median")] + \
            [n for n in ("label_median", "small_cnn") if n in args.configs]
    rows, hist_rows, dropped = [], [], []
    budget_checked = False
    for name in order:
        for seed in args.seeds:
            # Budget check after the first ResNet run: estimate the rest at the same per-run cost
            if budget_checked is False and rows and rows[0]["status"] == "ok":
                per_run = rows[0]["seconds"]
                n_cnn = sum(n != "logreg" for n in order) * len(args.seeds)
                est_min = per_run * n_cnn / 60
                print(f"Budget check: {per_run:.0f}s per run x {n_cnn} CNN runs ≈ {est_min:.0f} min")
                for drop in ("small_cnn", "label_median"):
                    if est_min > TIME_BUDGET_MIN and drop in order:
                        order.remove(drop)
                        dropped.append(drop)
                        est_min -= per_run * len(args.seeds) / 60
                budget_checked = True
            if name in dropped:
                continue
            row, hist = run_one(d, name, seed)
            rows.append(row)
            hist_rows += hist
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)

    runs = pd.DataFrame(rows)
    histories = pd.DataFrame(hist_rows, columns=["config", "seed", "epoch", "train_loss", "val_loss"])
    runs.to_csv(out / "runs.csv", index=False)
    histories.to_csv(out / "histories.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(out / "summary.csv")

    w = d["windows"]
    y0, _ = make_labels(d, "zero")
    split_meta = {k: dict(n=len(i), **{"from": f"{w.window_end[i[0]]:%Y-%m-%d}", "to": f"{w.window_end[i[-1]]:%Y-%m-%d}"},
                          up_share=round(float(y0[i].mean()), 4)) for k, i in split.items()}
    cfg_meta = dict(
        target=TARGET, dataset_file=str(DATA_FILE.relative_to(REPO_ROOT)),
        windows_file=str(WINDOWS_FILE.relative_to(REPO_ROOT)), git_commit=git_commit(), device=str(DEVICE),
        torch=torch.__version__, seeds=args.seeds, baseline=BASELINE,
        configs={n: {**BASELINE, **CONFIGS[n][0]} for n in order}, dropped_configs=dropped,
        ablations={k: dict(title=t, configs=c, comparisons=COMPARISONS[k]) for k, (t, c) in ABLATIONS.items()},
        channel_sets=CHANNEL_SETS,
        training=dict(optimizer="Adam", lr=LR, weight_decay=WEIGHT_DECAY, batch_size=BATCH_SIZE, max_epochs=MAX_EPOCHS,
                      early_stopping=f"patience {PATIENCE} on validation loss; best-validation-loss weights restored"),
        class_weights=dict(none=None, balanced="n / (2 * count), training split only", down2=[2.0, 1.0]),
        labels=dict(zero="up if 5-day return > 0", median="up if 5-day return > training-split median (none weights)"),
        logreg=("StandardScaler + LogisticRegression(C=1.0, class_weight balanced as baseline), fit on train split, "
                "on flattened scaled series x = cos(polar_angles) (exact inverse of notebook 02's arccos; the "
                "tanh-squashed trailing z-scores that the GAF images are built from)"),
        split=split_meta, purge_windows=d["purge"],
        total_runtime_min=(time.time() - t_start) / 60,
    )
    make_figures(out, runs, summary, histories, d)
    cfg_meta["total_runtime_min"] = (time.time() - t_start) / 60
    (out / "config.json").write_text(json.dumps(cfg_meta, indent=2, default=str))
    write_summary_md(out, runs, summary, cfg_meta)
    print(f"\nDone in {cfg_meta['total_runtime_min']:.1f} min -> {out}")


def run_one(d, name, seed):
    split = d["split"]
    cfg = {**BASELINE, **CONFIGS[name][0]}
    hist_rows = []
    y, threshold = make_labels(d, cfg["label"])
    row = dict(config=name, seed=seed, **cfg, label_threshold=threshold, n_test=len(split["test"]),
               **{f"always_up_{k}": v for k, v in always_up(y[split["test"]]).items()})
    t0 = time.time()
    try:
        x = make_inputs(d, cfg)
        fit = train_logreg if cfg["model"] == "logreg" else train_cnn
        p_up, best_epoch, history, w = fit(x, y, split, cfg, seed)
        row.update(status="ok", error="", in_features=x.shape[1], best_epoch=best_epoch,
                   epochs_run=len(history) or np.nan, n_params=count_params(cfg, x.shape[1]),
                   class_weight_values=None if w is None else [round(float(v), 6) for v in w],
                   **score(y[split["test"]], p_up))
        hist_rows += [dict(config=name, seed=seed, **h) for h in history]
    except Exception as e:
        traceback.print_exc()
        row.update(status="failed", error=f"{type(e).__name__}: {e}")
    row["seconds"] = time.time() - t0
    row["sec_per_epoch"] = row["seconds"] / row["epochs_run"] if row.get("epochs_run", 0) > 0 else np.nan
    print(f"{name:13s} seed {seed}  {row['status']}  {row['seconds']:5.0f}s  "
          + (f"acc {row['accuracy']:.3f}  bal {row['balanced_accuracy']:.3f}  auc {row['roc_auc']:.3f}  "
             f"up {row['pred_up_share']:.2f}  best_ep {row['best_epoch']}" if row["status"] == "ok" else row["error"]),
          flush=True)
    return row, hist_rows


if __name__ == "__main__":
    main()
