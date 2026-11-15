"""Train and test architecture ideas 1 and 2 on the original pool (stride 5) and a 5x larger pool (stride 1).

Target and training setup match experiments/ablation_study.py (5-day direction of the equal-weight Mag 7 index,
balanced class weights, Adam 1e-3 / wd 1e-4, max 15 epochs, early stop on val loss with patience 4, batch 32).

Pools
  stride5: data/processed/gaf/MAG7_gaf_48d_stride5.npz, exactly the ablation's 444 windows
  stride1: same features and scaling as notebook 02, rebuilt with a new window every trading day (~2,200 windows)

Splits are by date, using the ablation's boundaries, so both pools train on the same period. Every model is
scored on the SAME test set: all stride-1 windows in the test period (~350). The stride-5 test windows are a
subset of it, so the 70-window test numbers are reported too.

    .venv/bin/python architectures/run_ideas.py                 # full run
    .venv/bin/python architectures/run_ideas.py --quick          # 1 seed, 2 epochs, smoke test
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(HERE))
import ablation_study as ab  # noqa: E402
from models import MergedSmallCNN, SeriesTokenNet  # noqa: E402

YAHOO, FINNHUB = ROOT / "data" / "raw" / "yahoo", ROOT / "data" / "raw" / "finnhub"
MAG7 = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA"]
WIN, HORIZON = 48, 5
SEEDS = [490, 491, 492]

# name -> (model, encoding). Encodings: gadf (14 ch), both (GASF+GADF, 28 ch), merged (14 ch), series (logreg)
CONFIGS = {
    "logreg":          ("logreg", "series"),
    "resnet34_gadf":   ("resnet34", "gadf"),    # the ablation baseline
    "small_cnn_both":  ("small_cnn", "both"),   # existing small CNN on GASF+GADF: the control for idea 1
    "idea1_merged":    ("merged_cnn", "merged"),
    "idea2_tokens":    ("token_net", "merged"),
}


# ---------------------------------------------------------------- data

def build_features(raw=False):
    """Notebook 02, cells 3-6: daily scaled features (tanh(z/2) of a trailing 252-day z-score) and target levels."""
    read = lambda n: pd.read_csv(YAHOO / f"{n}_ohlcv.csv", parse_dates=["date"], index_col="date")
    adj = pd.concat({t: read(t)["Adj Close"] for t in MAG7}, axis=1).dropna()
    f = adj.pct_change().add_suffix("_return")
    idx = pd.read_csv(YAHOO / "MAG7_equal_weight_index.csv", parse_dates=["date"], index_col="date")
    f["MAG7_return"] = idx["equal_weight_daily_return"]
    f["VIX_return"] = read("VIX")["Close"].pct_change()
    macro = pd.concat({"TNX": read("TNX")["Close"], "IRX": read("IRX")["Close"], "DXY": read("DXY")["Close"],
                       "HYG": read("HYG")["Adj Close"]}, axis=1, sort=True).reindex(f.index, method="ffill")
    f["TNX_change"] = macro["TNX"].diff()
    f["CURVE_change"] = (macro["TNX"] - macro["IRX"]).diff()
    f["DXY_return"] = macro["DXY"].pct_change()
    f["HYG_return"] = macro["HYG"].pct_change()
    s = pd.read_csv(FINNHUB / "MAG7_insider_sentiment_monthly.csv", parse_dates=["period"])
    mspr = s.pivot(index="period", columns="symbol", values="mspr")[MAG7].dropna().mean(axis=1)
    mspr.index = mspr.index + pd.offsets.MonthBegin(2)
    f["MAG7_mean_mspr"] = mspr.reindex(f.index, method="ffill")
    f = f.dropna()
    level = idx["index_level"].reindex(f.index)

    roll = f.rolling(252, min_periods=126)
    mean, std = roll.mean(), roll.std()
    warm = mean.notna().all(axis=1)
    z = ((f - mean) / std.where(std > 0))[warm].fillna(0)
    if raw:  # also return the unscaled daily features (full history, before warm-up is dropped)
        return np.tanh(z / 2), level[warm], f
    return np.tanh(z / 2), level[warm]


def make_pool(scaled, level, stride):
    windows = sliding_window_view(scaled.to_numpy(), WIN, axis=0)
    starts = np.arange(0, len(windows) - HORIZON, stride)
    ends = starts + WIN - 1
    lv = level.to_numpy()
    fwd = lv[ends + HORIZON] / lv[ends] - 1
    dates = scaled.index
    meta = pd.DataFrame({"window_start": dates[starts], "window_end": dates[ends],
                         "target_date": dates[ends + HORIZON], "fwd_return": fwd})
    phi = np.arccos(np.clip(windows[starts], -1, 1)).astype(np.float32)  # (N, 14, 48)
    return dict(phi=phi, y=(fwd > 0).astype(np.int64), meta=meta, features=list(scaled.columns))


def date_split(meta, val_start, test_start):
    """Ablation boundaries applied by date. A window is only in a split if its label is known before the next
    split's first window starts, which reproduces the purge gap at any stride."""
    ws, td = meta.window_start, meta.target_date
    test = np.flatnonzero(ws >= test_start)
    val = np.flatnonzero((ws >= val_start) & (td < test_start))
    train = np.flatnonzero(td < val_start)
    return dict(train=train, val=val, test=test)


def encode(phi, encoding):
    if encoding == "series":
        return np.cos(phi).reshape(len(phi), -1)
    pi, pj = phi[..., :, None], phi[..., None, :]
    if encoding == "gadf":
        return np.sin(pi - pj).astype(np.float32)
    if encoding == "both":
        return np.concatenate([np.cos(pi + pj), np.sin(pi - pj)], axis=1).astype(np.float32)
    if encoding == "merged":
        return (np.cos(pi - np.pi / 4) * np.cos(pj + np.pi / 4)).astype(np.float32)
    raise ValueError(encoding)


# ---------------------------------------------------------------- training

def make_model(name, in_ch):
    if name == "resnet34":
        return ab.make_resnet34(in_ch)
    if name == "small_cnn":
        return ab.make_small_cnn(in_ch)
    if name == "merged_cnn":
        return MergedSmallCNN(in_ch)
    if name == "token_net":
        return SeriesTokenNet(in_ch)
    raise ValueError(name)


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(xb.to(ab.DEVICE)).softmax(1)[:, 1].cpu()
                          for xb, _ in ab.loader(x, np.zeros(len(x), dtype=np.int64), np.arange(len(x)), False)]).numpy()


def train_eval(model_name, x, y, split, x_test, seed, max_epochs, patience):
    ab.seed_everything(seed)
    w = ab.class_weights(y[split["train"]], "balanced")
    if model_name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight={0: w[0], 1: w[1]}, max_iter=5000))
        clf.fit(x[split["train"]], y[split["train"]])
        return clf.predict_proba(x_test)[:, 1], np.nan, 0

    model = make_model(model_name, x.shape[1]).to(ab.DEVICE)
    weight = torch.tensor(w, dtype=torch.float32, device=ab.DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=ab.LR, weight_decay=ab.WEIGHT_DECAY)
    tr, va = ab.loader(x, y, split["train"], True), ab.loader(x, y, split["val"], False)
    best, best_epoch, state, stale = np.inf, 0, None, 0
    for epoch in range(1, max_epochs + 1):
        ab.run_epoch(model, tr, weight, opt)
        loss = ab.run_epoch(model, va, weight)
        if loss < best:
            best, best_epoch, stale = loss, epoch, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return predict(model, x_test), best_epoch, n_params


# ---------------------------------------------------------------- stats

def block_bootstrap_auc(y, p, block=10, n=2000, seed=0):
    """95% CI for AUC, resampling contiguous blocks so overlapping 5-day labels stay together."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(len(y) / block))
    out = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, min(s + block, len(y))) for s in rng.integers(0, len(y) - block + 1, nb)])
        if len(np.unique(y[idx])) == 2:
            out.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    args = ap.parse_args()
    seeds = SEEDS[:1] if args.quick else SEEDS
    max_epochs, patience = (2, 1) if args.quick else (ab.MAX_EPOCHS, ab.PATIENCE)

    out = ROOT / "results" / "ideas" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    t0 = time.time()

    # Original split boundaries from the ablation
    d_ab = ab.load_data()
    w_ab = d_ab["windows"]
    val_start = w_ab.window_start[d_ab["split"]["val"][0]]
    test_start = w_ab.window_start[d_ab["split"]["test"][0]]

    scaled, level = build_features()
    pools = {s: make_pool(scaled, level, s) for s in (5, 1)}

    # Sanity: the rebuilt stride-5 pool must match the saved npz the ablation used
    saved = np.load(ab.DATA_FILE)
    assert pools[5]["phi"].shape == saved["polar_angles"].shape, (pools[5]["phi"].shape, saved["polar_angles"].shape)
    err = np.abs(pools[5]["phi"] - saved["polar_angles"]).max()
    assert err < 1e-4, f"rebuilt stride-5 angles differ from saved npz by {err}"
    assert (pools[5]["y"] == w_ab["MAG7_up"].to_numpy()).all()
    print(f"rebuilt stride-5 pool matches saved npz (max angle diff {err:.1e})")

    # stride 5: the ablation's exact split; stride 1: same boundaries by date (purge from label dates)
    splits = {5: d_ab["split"], 1: date_split(pools[1]["meta"], val_start, test_start)}
    assert (splits[1]["test"].size and pools[1]["meta"].window_start.iloc[splits[1]["test"][0]] == test_start)
    for s, sp in splits.items():
        m = pools[s]["meta"]
        for a, b in [("train", "val"), ("val", "test")]:
            assert m.target_date[sp[a][-1]] < m.window_start[sp[b][0]], f"leak stride {s} {a}->{b}"
        print(f"stride {s}: " + ", ".join(f"{k} {len(v)}" for k, v in sp.items()))

    # Common test set: every stride-1 window in the test period. Map stride-5 test windows into it.
    test_meta = pools[1]["meta"].iloc[splits[1]["test"]].reset_index(drop=True)
    y_test = pools[1]["y"][splits[1]["test"]]
    s5_starts = set(pools[5]["meta"].window_start.iloc[splits[5]["test"]])
    s5_mask = test_meta.window_start.isin(s5_starts).to_numpy()
    assert s5_mask.sum() == len(splits[5]["test"])
    phi_test = pools[1]["phi"][splits[1]["test"]]

    runs, preds = [], {}
    for name in args.configs:
        model_name, enc = CONFIGS[name]
        x_test = encode(phi_test, enc)
        for stride in (5, 1):
            x = encode(pools[stride]["phi"], enc)
            y = pools[stride]["y"]
            for seed in seeds:
                ts = time.time()
                p, best_epoch, n_params = train_eval(model_name, x, y, splits[stride], x_test, seed, max_epochs,
                                                     patience)
                preds[(name, stride, seed)] = p
                for test_name, mask in [("test350", np.ones(len(y_test), bool)), ("test70", s5_mask)]:
                    runs.append(dict(config=name, pool=f"stride{stride}", n_train=len(splits[stride]["train"]),
                                     seed=seed, test=test_name, best_epoch=best_epoch, params=n_params,
                                     **ab.score(y_test[mask], p[mask])))
                r = runs[-2]
                print(f"[{(time.time() - t0) / 60:5.1f} min] {name:15s} stride{stride} seed {seed}: "
                      f"AUC {r['roc_auc']:.3f} bal.acc {r['balanced_accuracy']:.3f} acc {r['accuracy']:.3f} "
                      f"up-share {r['pred_up_share']:.2f} epoch {best_epoch} ({time.time() - ts:.0f}s)", flush=True)
            del x
        pd.DataFrame(runs).to_csv(out / "runs.csv", index=False)

    runs = pd.DataFrame(runs)
    metrics = ["accuracy", "balanced_accuracy", "roc_auc", "macro_f1", "pred_up_share", "best_epoch"]
    summary = runs.groupby(["test", "pool", "config"], sort=False)[metrics].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")

    # Seed-averaged predictions -> block-bootstrap AUC CI on the 350-window test
    ci = {}
    for name in args.configs:
        for stride in (5, 1):
            p = np.mean([preds[(name, stride, s)] for s in seeds], axis=0)
            ci[(name, stride)] = (ab.score(y_test, p)["roc_auc"], *block_bootstrap_auc(y_test, p))

    always = {t: ab.score(y_test[m], np.ones(m.sum())) for t, m in
              [("test350", np.ones(len(y_test), bool)), ("test70", s5_mask)]}
    write_md(out, runs, ci, always, splits, test_meta, y_test, seeds, time.time() - t0, args.configs)
    json.dump(dict(seeds=seeds, configs=CONFIGS, max_epochs=max_epochs, patience=patience,
                   val_start=str(val_start.date()), test_start=str(test_start.date()), device=str(ab.DEVICE)),
              open(out / "config.json", "w"), indent=2)
    print(f"\nwrote {out}  ({(time.time() - t0) / 60:.1f} min)")


def write_md(out, runs, ci, always, splits, test_meta, y_test, seeds, secs, configs):
    L = ["# Ideas 1 and 2: results", ""]
    L.append(f"Target: 5-day direction of the equal-weight Mag 7 index. Seeds {seeds}; mean ± std across seeds. "
             f"Runtime {secs / 60:.1f} min.")
    L.append("")
    L.append(f"- **stride5 pool:** {len(splits[5]['train'])} train / {len(splits[5]['val'])} val windows "
             "(the ablation's data).")
    L.append(f"- **stride1 pool:** {len(splits[1]['train'])} train / {len(splits[1]['val'])} val windows, "
             "same dates, a new window every trading day.")
    L.append(f"- **Test:** {len(y_test)} stride-1 windows, {test_meta.window_start.iloc[0]:%Y-%m-%d} → "
             f"{test_meta.target_date.iloc[-1]:%Y-%m-%d}, {y_test.mean():.1%} up. `test70` is the ablation's "
             "70-window subset. Overlapping windows mean the 350 are not independent: there are only about 70 "
             "non-overlapping 5-day periods, so treat differences under ~0.05 AUC as noise.")
    L.append("")
    for test in ("test350", "test70"):
        L.append(f"## {test}")
        L.append("")
        L.append("| config | pool | params | AUC | balanced acc | accuracy | pred up share | best epoch |")
        L.append("|---|---|---|---|---|---|---|---|")
        for name in configs:
            for pool in ("stride5", "stride1"):
                g = runs[(runs.test == test) & (runs.config == name) & (runs.pool == pool)]
                f = lambda c: f"{g[c].mean():.3f} ± {g[c].std():.3f}"
                params = "—" if name == "logreg" else f"{int(g.params.iloc[0]):,}"
                ep = "—" if name == "logreg" else f"{g.best_epoch.mean():.1f}"
                L.append(f"| {name} | {pool} | {params} | {f('roc_auc')} | {f('balanced_accuracy')} | "
                         f"{f('accuracy')} | {g.pred_up_share.mean():.2f} | {ep} |")
        a = always[test]
        L.append(f"| *always up* | — | — | 0.500 | {a['balanced_accuracy']:.3f} | {a['accuracy']:.3f} | 1.00 | — |")
        L.append("")
    L.append("## Seed-averaged AUC with 95% block-bootstrap CI (test350, blocks of 10 windows)")
    L.append("")
    L.append("| config | stride5 | stride1 |")
    L.append("|---|---|---|")
    for name in configs:
        cells = [f"{ci[(name, s)][0]:.3f} [{ci[(name, s)][1]:.3f}, {ci[(name, s)][2]:.3f}]" for s in (5, 1)]
        L.append(f"| {name} | {cells[0]} | {cells[1]} |")
    (out / "SUMMARY.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
