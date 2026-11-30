"""New image encodings under the original ablation study's exact setup, plus every later experiment, collected into
results/share_for_slides/ for slides.

Reuses experiments/ablation_study.py for data, split, ResNet-34, class weights, optimiser, epochs, early stopping,
seeds and metrics; only the input encoding changes. The original study's GASF / GADF / GASF+GADF / logistic
regression rows are copied from results/ablation/latest_share/runs.csv, not re-run.

    .venv/bin/python experiments/share_for_slides.py          # train new configs (cached) and write the folder
    .venv/bin/python experiments/share_for_slides.py --collect  # rewrite tables and figures only
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_study as A  # noqa: E402  (also sets the shared plot style)

plt = A.plt
ROOT = A.REPO_ROOT
OUT = ROOT / "results" / "share_for_slides"
ORIG = ROOT / "results" / "ablation" / "latest_share"
MTF_BINS = 8
FUSION_LR = 0.05  # learning rate for the 14 fusion logits only (see METHODS.md)

# name -> (encoding, description). All: ResNet-34, macro channels, balanced class weights, label "zero".
NEW = {
    "enc_mtf": ("mtf", "MTF, 14 channels"),
    "enc_rp": ("rp", "recurrence plot, 14 channels"),
    "enc_fused_fixed": ("fused_fixed", "0.5·GASF + 0.5·GADF, 14 channels"),
    "enc_fused_learned": ("fused_learned", "w_c·GASF + (1−w_c)·GADF, w_c learned per channel"),
    "enc_gaf_mtf": ("gaf_mtf", "GASF + GADF + MTF stacked, 42 channels"),
}
ORIG_KEEP = {"enc_gasf": "GASF", "baseline": "GADF", "enc_both": "GASF+GADF", "logreg": "logistic regression"}
LABEL = {**ORIG_KEEP, "enc_fused_fixed": "fusion, fixed w=0.5", "enc_fused_learned": "fusion, learned w",
         "enc_mtf": "MTF", "enc_rp": "recurrence plot", "enc_gaf_mtf": "GAF+MTF"}


# ---------------------------------------------------------------- encodings

def mtf_edges(values, n_bins=MTF_BINS):
    v = values.ravel()
    return np.quantile(v[np.isfinite(v)], np.linspace(0, 1, n_bins + 1)[1:-1])


def mtf(x, edges):
    """x: (n, C, T) in [-1, 1] -> (n, C, T, T). MTF_ij = P(bin of day i -> bin of day j), estimated in-window."""
    n, c, t = x.shape
    q = np.digitize(x.reshape(-1, t), edges)
    o = np.eye(len(edges) + 1, dtype=np.float32)[q]
    counts = np.einsum("bta,btc->bac", o[:, :-1], o[:, 1:])
    rows = counts.sum(-1, keepdims=True)
    w = np.divide(counts, rows, out=np.zeros_like(counts), where=rows > 0)
    return np.einsum("bia,bac,bjc->bij", o, w, o).reshape(n, c, t, t).astype(np.float32)


def rp(x):
    return (1.0 - np.abs(x[..., :, None] - x[..., None, :])).astype(np.float32)


def inputs(d, enc):
    ch = [d["feature_names"].index(c) for c in A.CHANNEL_SETS["macro"]]
    g, a, s = d["gasf"][:, ch], d["gadf"][:, ch], d["series"][:, ch]
    if enc in ("mtf", "gaf_mtf"):
        edges = mtf_edges(s[d["split"]["train"]])  # training split only
        m = mtf(s, edges)
        return (m if enc == "mtf" else np.concatenate([g, a, m], axis=1)), edges
    if enc == "rp":
        return rp(s), None
    if enc == "fused_fixed":
        return (0.5 * g + 0.5 * a).astype(np.float32), None
    if enc == "fused_learned":
        return np.concatenate([g, a], axis=1), None  # split back into GASF / GADF inside the model
    raise ValueError(enc)


class LearnedFusion(nn.Module):
    """x = [GASF (C), GADF (C)] -> w_c·GASF_c + (1 − w_c)·GADF_c, w_c = sigmoid(a_c), a_c = 0 at init (w = 0.5)."""

    def __init__(self, n_ch):
        super().__init__()
        self.n = n_ch
        self.logit = nn.Parameter(torch.zeros(n_ch))
        self.backbone = A.make_resnet34(n_ch)

    def weights(self):
        return torch.sigmoid(self.logit)

    def forward(self, x):
        w = self.weights()[None, :, None, None]
        return self.backbone(w * x[:, :self.n] + (1 - w) * x[:, self.n:])


# ---------------------------------------------------------------- training (ablation_study.train_cnn + fusion)

def train(x, y, split, seed, enc):
    A.seed_everything(seed)
    model = (LearnedFusion(x.shape[1] // 2) if enc == "fused_learned" else A.make_resnet34(x.shape[1])).to(A.DEVICE)
    w = A.class_weights(y[split["train"]], "balanced")
    weight = torch.tensor(w, dtype=torch.float32, device=A.DEVICE)
    if enc == "fused_learned":
        opt = torch.optim.Adam([
            {"params": model.backbone.parameters(), "lr": A.LR, "weight_decay": A.WEIGHT_DECAY},
            {"params": [model.logit], "lr": FUSION_LR, "weight_decay": 0.0}])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=A.LR, weight_decay=A.WEIGHT_DECAY)
    tr_dl, va_dl = A.loader(x, y, split["train"], True), A.loader(x, y, split["val"], False)
    hist, best, best_ep, state, stale = [], np.inf, 0, None, 0
    for ep in range(1, A.MAX_EPOCHS + 1):
        tl = A.run_epoch(model, tr_dl, weight, opt)
        vl = A.run_epoch(model, va_dl, weight)
        row = dict(epoch=ep, train_loss=tl, val_loss=vl)
        if enc == "fused_learned":
            row.update({f"w_{c}": float(v) for c, v in zip(A.CHANNEL_SETS["macro"], model.weights().detach().cpu())})
        hist.append(row)
        if vl < best:
            best, best_ep, stale = vl, ep, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= A.PATIENCE:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        p = torch.cat([model(xb.to(A.DEVICE)).softmax(1)[:, 1].cpu()
                       for xb, _ in A.loader(x, y, split["test"], False)]).numpy()
    fw = model.weights().detach().cpu().numpy() if enc == "fused_learned" else None
    n_params = sum(q.numel() for q in model.parameters())
    return p, best_ep, hist, w, fw, n_params


def run_new(d):
    runs_f, hist_f, fw_f = OUT / "new_encodings" / "runs.csv", OUT / "new_encodings" / "histories.csv", \
        OUT / "new_encodings" / "fusion_weights.csv"
    runs_f.parent.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(runs_f) if runs_f.exists() else pd.DataFrame()
    hists = [pd.read_csv(hist_f)] if hist_f.exists() else []
    fws = [pd.read_csv(fw_f)] if fw_f.exists() else []
    y, _ = A.make_labels(d, "zero")
    split = d["split"]
    meta = {}
    for name, (enc, _) in NEW.items():
        x, edges = inputs(d, enc)
        if edges is not None:
            meta["mtf_edges"] = [round(float(e), 4) for e in edges]
        for seed in A.SEEDS:
            if len(runs) and ((runs.config == name) & (runs.seed == seed)).any():
                continue
            t0 = time.time()
            p, best_ep, hist, w, fw, n_params = train(x, y, split, seed, enc)
            secs = time.time() - t0
            row = dict(config=name, seed=seed, encoding=enc, channels="macro", class_weight="balanced",
                       model="resnet34", label="zero", n_test=len(split["test"]), in_channels=x.shape[1],
                       input_shape=f"{x.shape[1]}x48x48", status="ok", best_epoch=best_ep, epochs_run=len(hist),
                       **A.score(y[split["test"]], p), seconds=secs, n_params=n_params,
                       sec_per_epoch=secs / len(hist),
                       class_weight_values=[round(float(v), 6) for v in w])
            runs = pd.concat([runs, pd.DataFrame([row])], ignore_index=True)
            hists.append(pd.DataFrame([dict(config=name, seed=seed, **h) for h in hist]))
            if fw is not None:
                fws.append(pd.DataFrame([dict(seed=seed, channel=c, w_gasf=float(v), w_gadf=1 - float(v))
                                         for c, v in zip(A.CHANNEL_SETS["macro"], fw)]))
            runs.to_csv(runs_f, index=False)
            pd.concat(hists).to_csv(hist_f, index=False)
            if fws:
                pd.concat(fws).to_csv(fw_f, index=False)
            print(f"{name:18s} seed {seed}  {secs:5.0f}s  auc {row['roc_auc']:.3f}  bal {row['balanced_accuracy']:.3f}"
                  f"  acc {row['accuracy']:.3f}  up {row['pred_up_share']:.2f}  best_ep {best_ep}", flush=True)
    (OUT / "new_encodings" / "mtf_edges.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------- tables

COLS = ["roc_auc", "balanced_accuracy", "accuracy", "macro_f1", "pred_up_share", "best_epoch", "n_params",
        "sec_per_epoch"]


def summarize(runs):
    g = runs.groupby("config", sort=False)
    s = g[COLS].agg(["mean", "std"])
    s.columns = [f"{m}_{k}" for m, k in s.columns]
    s["n_seeds"] = g.size()
    s["n_collapsed"] = g.pred_up_share.apply(lambda v: int(((v == 0) | (v == 1)).sum()))
    return s


def pm(m, s, digits=3):
    if pd.isna(m):
        return "–"
    return f"{m:.{digits}f}" if pd.isna(s) else f"{m:.{digits}f} ± {s:.{digits}f}"


def md_table(summary, order):
    L = ["| pipeline | config | AUC | balanced acc | accuracy | macro-F1 | pred_up_share | best_epoch | params | "
         "s/epoch | collapsed |", "|" + "---|" * 11]
    for n in order:
        if n not in summary.index:
            continue
        r = summary.loc[n]
        L.append(f"| {LABEL.get(n, n)} | `{n}` | {pm(r.roc_auc_mean, r.roc_auc_std)} | "
                 f"{pm(r.balanced_accuracy_mean, r.balanced_accuracy_std)} | {pm(r.accuracy_mean, r.accuracy_std)} | "
                 f"{pm(r.macro_f1_mean, r.macro_f1_std)} | {pm(r.pred_up_share_mean, r.pred_up_share_std, 2)} | "
                 f"{pm(r.best_epoch_mean, r.best_epoch_std, 1)} | "
                 f"{'–' if pd.isna(r.n_params_mean) else f'{int(r.n_params_mean):,}'} | "
                 f"{pm(r.sec_per_epoch_mean, r.sec_per_epoch_std, 2)} | {int(r.n_collapsed)}/{int(r.n_seeds)} |")
    return L


def v2_table():
    """Walk-forward v2 benchmarks, recomputed from saved predictions with the slide metrics."""
    sys.path.insert(0, str(ROOT))
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
    from marketvision.data.build import load
    D = load()
    pred = ROOT / "results" / "v2" / D["manifest"]["dataset"] / "preds"
    sys.path.insert(0, str(ROOT / "architectures"))
    from models import MergedSmallCNN
    rows = []
    for f in sorted(pred.glob("wf__*.npy")):
        _, model, label, rep = f.stem.split("__")
        test = np.load(pred / f"wf_test__{label}.npy")
        y = D[f"y_{label}"][test].astype(int)
        p = np.load(f)
        yp = (p >= 0.5).astype(int)
        const = int(y.mean() >= 0.5)
        in_ch = {"cnn": 14, "cnn_mtf": 14, "cnn_rp": 14, "cnn_gaf3": 42, "cnn_gaf3_vm": 6}.get(model)
        rows.append(dict(
            model=model, label=label, input=rep, n_test=len(y),
            roc_auc=roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
            balanced_accuracy=balanced_accuracy_score(y, yp), accuracy=(yp == y).mean(),
            macro_f1=f1_score(y, yp, average="macro", zero_division=0), pred_up_share=yp.mean(),
            best_constant_accuracy=(y == const).mean(),
            n_params=sum(q.numel() for q in MergedSmallCNN(in_ch).parameters()) if in_ch else np.nan,
            seeds="3 seeds, probabilities averaged" if model.startswith("cnn") or model == "tokens" else "deterministic"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def example_window(d):
    i = d["split"]["test"][-1]  # same window as results/ablation/latest_share/figures/example_inputs.png
    c = d["feature_names"].index("MAG7_return")
    return i, c, d["windows"].iloc[i]


def fig_examples(d, fw):
    fig_dir = OUT / "figures"
    i, c, w = example_window(d)
    y0, _ = A.make_labels(d, "zero")
    title = (f"Mag 7 index channel, test window {w.window_start:%Y-%m-%d} → {w.window_end:%Y-%m-%d} "
             f"(next 5 days: {'up' if y0[i] else 'down'}, {w[f'{A.TARGET}_return_5d']:+.2%})")
    s = d["series"][i, c]
    ch = [d["feature_names"].index(n) for n in A.CHANNEL_SETS["macro"]]
    edges = mtf_edges(d["series"][:, ch][d["split"]["train"]])
    seq = A.matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#3987e5", "#0d366b"])

    def panel(imgs, fname, cbar=(-1, 1)):
        fig, axes = plt.subplots(1, 1 + len(imgs), figsize=(5.2 * (1 + len(imgs)), 4.8),
                                 gridspec_kw=dict(width_ratios=[1.2] + [1] * len(imgs), wspace=0.45))
        axes[0].plot(np.arange(48), s, color=A.SERIES[0], lw=2)
        axes[0].set(title="Scaled index return (input series)", xlabel="day in window", ylim=(-1.05, 1.05))
        for ax, (t, img, cm, lo, hi) in zip(axes[1:], imgs):
            im = ax.imshow(img, cmap=cm, vmin=lo, vmax=hi, origin="lower")
            ax.set_title(t, fontsize=12)
            ax.set(xlabel="day", ylabel="day")
            ax.grid(False)
            fig.colorbar(im, ax=ax, shrink=0.85)
        fig.suptitle(title, y=1.06)
        fig.savefig(fig_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    panel([(f"MTF\n({MTF_BINS} bins, edges from train split)", mtf(s[None, None], edges)[0, 0], seq, 0, 1)],
          "example_mtf.png")
    g, a = d["gasf"][i, c], d["gadf"][i, c]
    wl = float(fw[fw.channel == "MAG7_return"].w_gasf.mean())
    panel([("Fixed fusion\n0.5·GASF + 0.5·GADF", 0.5 * g + 0.5 * a, "RdBu_r", -1, 1),
           (f"Learned fusion (2-seed mean)\n{wl:.3f}·GASF + {1 - wl:.3f}·GADF", wl * g + (1 - wl) * a, "RdBu_r", -1, 1)],
          "example_weighted_fusion.png")
    panel([("Recurrence plot\n1 − |x_i − x_j|", rp(s[None])[0], seq.reversed(), -1, 1)], "example_rp.png")


def fig_auc(runs_all, summary, order):
    fig_dir = OUT / "figures"
    names = [n for n in order if n in summary.index and n != "logreg"]
    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    col = {n: (A.SERIES[0] if n in ORIG_KEEP else A.SERIES[1]) for n in names}
    ax.bar(range(len(names)), summary.loc[names].roc_auc_mean, yerr=summary.loc[names].roc_auc_std.fillna(0),
           color=[col[n] for n in names], width=0.6, edgecolor=A.SURFACE, linewidth=2,
           error_kw=dict(ecolor=A.INK, capsize=4, lw=1.2))
    for k, n in enumerate(names):
        pts = runs_all[runs_all.config == n].roc_auc
        ax.scatter([k] * len(pts), pts, color=A.INK, s=18, zorder=3)
        r = summary.loc[n]
        ax.text(k, r.roc_auc_mean + (0 if pd.isna(r.roc_auc_std) else r.roc_auc_std) + 0.012, f"{r.roc_auc_mean:.3f}",
                ha="center", va="bottom", fontsize=10)
    lr = summary.loc["logreg"].roc_auc_mean
    ax.axhline(lr, color=A.NEUTRAL, lw=2)
    ax.text(-0.45, lr + 0.006, f"logistic regression {lr:.3f}", ha="left", va="bottom", color=A.INK_2,
            fontsize=11)
    ax.axhline(0.5, ls="--", color=A.INK_2, lw=1.2)
    ax.set_xticks(range(len(names)), [LABEL[n] for n in names])
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    ax.set_ylabel("Test ROC AUC")
    ax.set_ylim(0.3, 0.75)
    ax.set_title("Test AUC by encoding: ResNet-34, 14 macro channels, same split\n"
                 "(bar = mean of 2 seeds, whisker = seed std, dots = seeds)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=A.SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=A.SERIES[1]),
               plt.Line2D([], [], color=A.INK_2, ls="--", lw=1.2)],
              ["original ablation study", "new pipelines (this folder)", "chance (0.5)"], frameon=False,
              loc="upper right", ncols=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "auc_by_pipeline.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()
    d = A.load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    if not args.collect:
        run_new(d)

    new = pd.read_csv(OUT / "new_encodings" / "runs.csv")
    summarize(new).to_csv(OUT / "new_encodings" / "summary.csv")

    orig = pd.read_csv(ORIG / "runs.csv")
    orig = orig[orig.config.isin(ORIG_KEEP)]
    (OUT / "original_ablation_reference").mkdir(exist_ok=True)
    orig.to_csv(OUT / "original_ablation_reference" / "runs.csv", index=False)
    shutil.copy(ORIG / "figures" / "example_inputs.png", OUT / "figures" / "example_inputs_original.png")

    both = pd.concat([orig, new], ignore_index=True)
    summary = summarize(both)
    order = ["enc_gasf", "baseline", "enc_both", "enc_fused_fixed", "enc_fused_learned", "enc_mtf", "enc_gaf_mtf",
             "enc_rp", "logreg"]
    summary.reindex([n for n in order if n in summary.index]).to_csv(OUT / "summary_all_pipelines.csv")

    ideas_src = ROOT / "results" / "ideas" / "20261114_121217"
    (OUT / "ideas_small_models").mkdir(exist_ok=True)
    for f in ("runs.csv", "summary.csv", "SUMMARY.md", "config.json"):
        shutil.copy(ideas_src / f, OUT / "ideas_small_models" / f)

    (OUT / "v2_walkforward").mkdir(exist_ok=True)
    v2 = v2_table()
    v2.to_csv(OUT / "v2_walkforward" / "results.csv", index=False)
    v2dir = ROOT / "results" / "v2" / "mv2_093005bbb3bf"
    shutil.copy(v2dir / "RESULTS.md", OUT / "v2_walkforward" / "RESULTS_original_format.md")
    (OUT / "v1_accuracy_walkforward").mkdir(exist_ok=True)
    for f in sorted((ROOT / "results" / "accuracy").glob("table_*.md")):
        shutil.copy(f, OUT / "v1_accuracy_walkforward" / f.name)

    fw = pd.read_csv(OUT / "new_encodings" / "fusion_weights.csv")
    fig_examples(d, fw)
    fig_auc(both, summary, order)
    print("\n".join(md_table(summary, order)))


if __name__ == "__main__":
    main()
