"""v3 robustness: stress-test the two headline claims using only predictions already saved in results/v2 and results/v3
(no training, CPU only, all seeds fixed).

Claims
  1  "Volatility timing raises Sharpe 1.12 -> 1.27 and cuts max drawdown -48% -> -34%"  (beat_logreg.vol_timing)
  2  "Image + linear ensembles significantly beat linear models"                      (combine.py, image_models.py)

Sections
  0  reproduce vol_timing exactly against results/v3/extras.json (gate: stops on any mismatch)
  A  vol timing: matched constant exposure, random-timing nulls, paired block bootstrap, week alignment,
     sensitivity grid, per-year table
  B  long-or-cash direction backtest on the `up` label (promised in the proposal)
  C  multiple-comparison correction (Holm, Benjamini-Hochberg) of the bootstrap p-values, and a claim-by-claim
     check of results/v3/FINDINGS_FOR_SLIDES.txt

Conventions follow beat_logreg.vol_timing so numbers stay comparable: non-overlapping 5-day steps from the first test
day, strategy log return = exposure x index log return - cost x |change in exposure|, exposure starts at 1.0,
annualisation 252 / 5, Sharpe = mean / std (population std) without a risk-free rate.

    .venv/bin/python experiments/v3/robustness.py          # writes results/v3_robustness/

The numeric helpers below import no data, so tests/test_robustness.py runs without anything on disk.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "v3_robustness"
SEED = 490
N_BOOT_FILE = 1000      # resamples behind every p-value stored in results/v3/*.csv
N_BOOT_HIRES = 10_000   # resamples for the re-run of the specific claims in FINDINGS_FOR_SLIDES.txt
BLOCK_STEPS = 8         # block length (weekly steps) for nulls and bootstraps in section A
N_DRAWS = 2000
TOL = 1e-6


# ======================================================================= pure helpers (no data)

def max_drawdown(logret):
    """Most negative peak-to-trough fall of exp(cumsum(logret)), starting from 1 like beat_logreg."""
    eq = np.exp(np.cumsum(logret))
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def sharpe(logret, ann):
    sd = logret.std()
    return float(logret.mean() / sd * np.sqrt(ann)) if sd > 0 else np.nan


def strategy_returns(r, expo, cost, start=1.0):
    """Per-step strategy log return: exposure x index log return - cost per unit change of exposure."""
    expo = np.broadcast_to(np.asarray(expo, dtype=float), np.shape(r))
    change = np.abs(np.diff(np.concatenate([[start], expo])))
    return expo * r - change * cost, change


def backtest(r, expo, cost, ann=252 / 5, start=1.0):
    """Stats of the exposure-scaled strategy on per-step log returns r. cost is per unit of exposure change
    (0.0002 = 2 bp). turnover = average yearly sum of |exposure change|."""
    s, change = strategy_returns(r, expo, cost, start)
    return dict(ann_return=float(np.exp(s.mean() * ann) - 1), ann_vol=float(s.std() * np.sqrt(ann)),
                sharpe=sharpe(s, ann), max_dd=max_drawdown(s),
                mean_exposure=float(np.mean(np.broadcast_to(expo, np.shape(r)))),
                turnover=float(change.sum() / len(s) * ann), n_steps=int(len(s)))


def circular_shifts(expo):
    """Every circular shift of the exposure path (row k = shift by k; row 0 is the actual path)."""
    expo = np.asarray(expo)
    n = len(expo)
    return np.stack([np.roll(expo, k) for k in range(n)])


def block_permutation(expo, block, rng):
    """Cut the path into consecutive blocks of `block` steps and shuffle their order. Keeps the exact count of
    each exposure level and the clustering inside blocks."""
    expo = np.asarray(expo)
    blocks = [expo[i:i + block] for i in range(0, len(expo), block)]
    return np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])


def block_indices(n, block, rng):
    """Moving-block bootstrap indices (same scheme as beat_logreg.block_starts)."""
    nb = int(np.ceil(n / block))
    s = rng.integers(0, n - block + 1, nb)
    return (s[:, None] + np.arange(block)).ravel()[:n]


def p_upper(null, actual):
    """One-sided share of the null at least as large as the actual value."""
    null = np.asarray(null, dtype=float)
    return float((null >= actual - 1e-12).mean())


def p_upper_plus_one(null, actual):
    """(k + 1) / (n + 1) version for random draws that do not include the actual path."""
    null = np.asarray(null, dtype=float)
    return float(((null >= actual - 1e-12).sum() + 1) / (len(null) + 1))


def boot_p_conservative(p, n=N_BOOT_FILE):
    """A stored bootstrap p (share of n resamples) -> (k + 1) / (n + 1), so a stored 0 becomes 1 / (n + 1)."""
    k = np.round(np.asarray(p, dtype=float) * n)
    return (k + 1) / (n + 1)


def adjust(pvals, alpha=0.05):
    """Holm and Benjamini-Hochberg adjusted p-values (statsmodels)."""
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(pvals, dtype=float)
    holm = multipletests(p, alpha=alpha, method="holm")[1]
    bh = multipletests(p, alpha=alpha, method="fdr_bh")[1]
    return holm, bh


def rank_auc(y, p):
    """AUC as the Mann-Whitney statistic with average ranks for ties (equals sklearn's roc_auc_score); 0.5 for a
    constant score, like beat_logreg.auc. Much faster per call, which matters for 10,000 resamples."""
    p = np.asarray(p)
    _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
    if len(cnt) == 1:
        return 0.5
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    pos = np.asarray(y) == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def paired_auc_boot_fast(y, pa, pb, block=20, n=1000, seed=0):
    """Same resampling as beat_logreg.paired_auc_boot (same generator, same skipped draws), using rank_auc.
    Returns the one-sided p for 'a is not better'."""
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(n):
        i = block_indices(len(y), block, rng)
        if len(np.unique(y[i])) < 2:
            continue
        ds.append(rank_auc(y[i], pa[i]) - rank_auc(y[i], pb[i]))
    return float((np.array(ds) <= 0).mean()), len(ds)


def paired_sharpe_boot(sa, sb, ann, block, n, seed):
    """Sharpe(sa) - Sharpe(sb) over the same moving-block resamples of the steps: point, 95% CI, P(diff <= 0)."""
    rng = np.random.default_rng(seed)
    d0 = sharpe(sa, ann) - sharpe(sb, ann)
    ds = np.empty(n)
    for i in range(n):
        idx = block_indices(len(sa), block, rng)
        ds[i] = sharpe(sa[idx], ann) - sharpe(sb[idx], ann)
    return d0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float((ds <= 0).mean())


# ======================================================================= data-dependent pieces

def _load():
    """Import the v3 modules (this loads data/processed/v2/LATEST and rebuilds features from data/raw/)."""
    sys.path.insert(0, str(ROOT / "experiments" / "v3"))
    import beat_logreg as V3  # noqa: E402
    import combine as C  # noqa: E402
    return V3, C


def schedule(V3, label, offset=0):
    """Non-overlapping 5-day steps from test-day `offset`: (positions in test arrays, decision-day positions,
    per-step index log returns, dates)."""
    test = V3.test_index(label)
    t = V3.D["t"][test]
    keep = np.arange(offset, len(t), V3.H)
    lp = np.log(V3.LEVELS["MAG7"]).to_numpy()
    r = lp[t[keep] + V3.H] - lp[t[keep]]
    return keep, t[keep], r, pd.DatetimeIndex(V3.D["dates"][test][keep])


def vol_signals(V3, C):
    ens = V3.ensembles("vol_high")
    sig = {"ens_all": ens["ens_all"], "ens_lin": ens["ens_lin"],
           "lr_vf_last": C.get("lr_vf_last", "vol_high"), "har": V3.load_pred("har", "vol_high"),
           "lr_vm": V3.load_pred("lr_vm", "vol_high"), "img_vm": C.get("img_vm", "vol_high"),
           "img_vm_resid": C.get("img_vm_resid", "vol_high")}
    sig["ens_lin+img_ens"] = (ens["ens_lin"] + C.get("img_ens", "vol_high")) / 2
    return sig


def step0_gate(V3, log):
    """Reproduce vol_timing exactly; stop on any mismatch."""
    extras = json.loads((V3.OUT / "extras.json").read_text())["vol_timing"]
    keep, tk, r, dates = schedule(V3, "vol_high")
    p = V3.ensembles("vol_high")["ens_all"]
    expo = np.where(p[keep] >= 0.5, 0.5, 1.0)
    bh, timed = backtest(r, 1.0, 0.0002), backtest(r, expo, 0.0002)
    # the original function itself, called (not modified), as a second reference
    _, r0, s0, bh0, tm0, me0 = V3.vol_timing(p, V3.test_index("vol_high"))
    checks = {"buy_hold.sharpe": (bh["sharpe"], extras["buy_hold"]["sharpe"]),
              "timed.sharpe": (timed["sharpe"], extras["timed"]["sharpe"]),
              "buy_hold.max_dd": (bh["max_dd"], extras["buy_hold"]["max_dd"]),
              "timed.max_dd": (timed["max_dd"], extras["timed"]["max_dd"]),
              "buy_hold.ann_return": (bh["ann_return"], extras["buy_hold"]["ann_return"]),
              "timed.ann_return": (timed["ann_return"], extras["timed"]["ann_return"]),
              "buy_hold.ann_vol": (bh["ann_vol"], extras["buy_hold"]["ann_vol"]),
              "timed.ann_vol": (timed["ann_vol"], extras["timed"]["ann_vol"]),
              "mean_exposure": (timed["mean_exposure"], extras["mean_exposure"]),
              "vs_vol_timing().timed.sharpe": (timed["sharpe"], tm0["sharpe"]),
              "vs_vol_timing().buy_hold.sharpe": (bh["sharpe"], bh0["sharpe"])}
    bad = {k: (a, b, a - b) for k, (a, b) in checks.items() if not abs(a - b) <= TOL}
    if bad:
        for k, (a, b, d) in bad.items():
            print(f"MISMATCH {k}: recomputed {a:.8f} vs saved {b:.8f} (diff {d:+.2e})")
        raise SystemExit("Step 0 failed: the recomputed vol timing does not match results/v3/extras.json. "
                         "Not continuing with mismatched numbers.")
    gaps = np.diff(tk)
    if not (np.all(gaps > 0) and np.all(gaps >= V3.H)):
        raise SystemExit(f"Step 0 failed: decision days overlap (min gap {gaps.min()} trading days).")
    wide = [(str(dates[i].date()), str(dates[i + 1].date()), int(gaps[i])) for i in np.where(gaps > V3.H)[0]]
    log(f"step 0 ok: Sharpe {bh['sharpe']:.4f} -> {timed['sharpe']:.4f}, max DD {bh['max_dd']:.4f} -> "
        f"{timed['max_dd']:.4f}, mean exposure {timed['mean_exposure']:.4f}; {len(tk)} steps, min gap "
        f"{gaps.min()} days, {len(wide)} gaps > {V3.H} days")
    return dict(keep=keep, r=r, dates=dates, expo=expo, bh=bh, timed=timed, gaps=wide, signal=p)


# ----------------------------------------------------------------------- A

def section_a(V3, C, g, log):
    ann, r, expo, dates = 252 / V3.H, g["r"], g["expo"], g["dates"]
    c_bar = float(expo.mean())
    const = backtest(r, c_bar, 0.0002)
    summary = pd.DataFrame([dict(strategy="buy_and_hold", **g["bh"]),
                            dict(strategy=f"matched_constant_{c_bar:.3f}", **const),
                            dict(strategy="vol_timed_ens_all", **g["timed"])])

    # A2 random-timing nulls
    act_sr, act_dd = g["timed"]["sharpe"], g["timed"]["max_dd"]
    rows = []
    for k, e in enumerate(circular_shifts(expo)):
        b = backtest(r, e, 0.0002)
        rows.append(dict(null="circular_shift", draw=k, sharpe=b["sharpe"], max_dd=b["max_dd"],
                         n_risk_off=int((e < 1).sum())))
    rng = np.random.default_rng(SEED)
    for k in range(N_DRAWS):
        e = block_permutation(expo, BLOCK_STEPS, rng)
        b = backtest(r, e, 0.0002)
        rows.append(dict(null="block_shuffle", draw=k, sharpe=b["sharpe"], max_dd=b["max_dd"],
                         n_risk_off=int((e < 1).sum())))
    null = pd.DataFrame(rows)
    null_stats = []
    for name, grp in null.groupby("null", sort=False):
        f = p_upper if name == "circular_shift" else p_upper_plus_one
        null_stats.append(dict(null=name, n=len(grp), actual_sharpe=act_sr, null_sharpe_median=grp.sharpe.median(),
                               null_sharpe_p95=grp.sharpe.quantile(0.95), p_sharpe=f(grp.sharpe, act_sr),
                               actual_max_dd=act_dd, null_max_dd_median=grp.max_dd.median(),
                               null_max_dd_p95=grp.max_dd.quantile(0.95), p_max_dd=f(grp.max_dd, act_dd)))
    null_stats = pd.DataFrame(null_stats)
    log("A2 nulls done")

    # A3 paired block bootstrap of Sharpe differences
    s_t, _ = strategy_returns(r, expo, 0.0002)
    s_b, _ = strategy_returns(r, 1.0, 0.0002)
    s_c, _ = strategy_returns(r, c_bar, 0.0002)
    boot = []
    for name, sb in (("timed - buy_and_hold", s_b), ("timed - matched_constant", s_c)):
        d, lo, hi, p = paired_sharpe_boot(s_t, sb, ann, BLOCK_STEPS, N_DRAWS, SEED)
        boot.append(dict(comparison=name, sharpe_diff=d, ci_lo=lo, ci_hi=hi, p_diff_le_0=p))
    boot = pd.DataFrame(boot)
    log("A3 bootstrap done")

    # A4 week alignment
    off = []
    for o in range(V3.H):
        keep, _, ro, _ = schedule(V3, "vol_high", o)
        eo = np.where(g["signal"][keep] >= 0.5, 0.5, 1.0)
        bo, to, co = backtest(ro, 1.0, 0.0002), backtest(ro, eo, 0.0002), backtest(ro, eo.mean(), 0.0002)
        off.append(dict(offset=o, n_steps=len(ro), bh_sharpe=bo["sharpe"], timed_sharpe=to["sharpe"],
                        const_sharpe=co["sharpe"], bh_max_dd=bo["max_dd"], timed_max_dd=to["max_dd"],
                        const_max_dd=co["max_dd"], mean_exposure=to["mean_exposure"]))
    off = pd.DataFrame(off)
    agg = off.drop(columns="offset").agg(["mean", "min", "max"]).reset_index().rename(columns={"index": "offset"})
    off = pd.concat([off.astype({"offset": str}), agg], ignore_index=True)

    # A5 sensitivity grid
    sig = vol_signals(V3, C)
    keep = g["keep"]
    grid = []
    for sname, p in sig.items():
        for thr in (0.4, 0.5, 0.6):
            for lo_e in (0.0, 0.25, 0.5, 0.75):
                e = np.where(p[keep] >= thr, lo_e, 1.0)
                for bp in (2, 5, 10):
                    b = backtest(r, e, bp / 1e4)
                    cb = backtest(r, b["mean_exposure"], bp / 1e4)
                    grid.append(dict(signal=sname, threshold=thr, risk_off_exposure=lo_e, cost_bp=bp, **b,
                                     const_sharpe=cb["sharpe"], const_max_dd=cb["max_dd"],
                                     bh_sharpe=g["bh"]["sharpe"], bh_max_dd=g["bh"]["max_dd"],
                                     headline=(sname == "ens_all" and thr == 0.5 and lo_e == 0.5 and bp == 2)))
    grid = pd.DataFrame(grid)
    log("A5 grid done")

    # A6 per year
    yrs = []
    paths = {"buy_and_hold": np.ones_like(expo), "matched_constant": np.full_like(expo, c_bar), "vol_timed": expo}
    for yr in sorted(set(dates.year)):
        m = dates.year == yr
        i0 = int(np.where(m)[0][0])
        for name, e in paths.items():
            # each year starts from the exposure held at the previous step (1.0 before the first step)
            b = backtest(r[m], e[m], 0.0002, start=1.0 if i0 == 0 else float(e[i0 - 1]))
            yrs.append(dict(year=int(yr), partial=bool(yr in (dates.year.min(), dates.year.max())),
                            strategy=name, **b))
    yrs = pd.DataFrame(yrs)
    return dict(summary=summary, null=null, null_stats=null_stats, boot=boot, offsets=off, grid=grid, years=yrs,
                const=const, c_bar=c_bar, s=(s_b, s_c, s_t))


# ----------------------------------------------------------------------- B

def section_b(V3, C, log):
    keep, tk, r, dates = schedule(V3, "up")
    up = V3.ensembles("up")
    sig = {"lr": V3.load_pred("lr", "up"), "lr_feat": V3.load_pred("lr_feat", "up"),
           "hgb_feat": V3.load_pred("hgb_feat", "up"), "cnn_gaf3": V3.load_pred("cnn_gaf3", "up"),
           "img_vm": C.get("img_vm", "up"), "ens_up": up["ens_up"]}
    rows = [dict(signal="always_long (= buy and hold)", **backtest(r, 1.0, 0.0005), p_sharpe_circular=np.nan)]
    for name, p in sig.items():
        e = np.where(p[keep] >= 0.5, 1.0, 0.0)
        b = backtest(r, e, 0.0005)
        null = [backtest(r, x, 0.0005)["sharpe"] for x in circular_shifts(e)]
        rows.append(dict(signal=name, **b, share_long=float(e.mean()), p_sharpe_circular=p_upper(null, b["sharpe"])))
    log("B direction done")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- C

def _family(df, pcol, family, keys):
    d = df[df[pcol].notna()].copy()
    d["p_raw"] = d[pcol]
    d["p_conservative"] = boot_p_conservative(d[pcol])
    d["p_holm"], d["q_bh"] = adjust(d["p_conservative"])
    d["survives_holm"], d["survives_bh"] = d["p_holm"] < 0.05, d["q_bh"] < 0.05
    d["family"], d["m"] = family, len(d)
    d["test"] = d[keys].astype(str).agg(" | ".join, axis=1) + f" [{pcol}]"
    return d[["family", "m", "test", "p_raw", "p_conservative", "p_holm", "q_bh", "survives_holm", "survives_bh"]]


def section_c(V3, C, log):
    comb = pd.read_csv(V3.OUT / "combinations.csv")
    img = pd.read_csv(V3.OUT / "image_results.csv")
    idx = pd.read_csv(V3.OUT / "index_results.csv")
    cv_, iv, xv = (d[d.label == "vol_high"] for d in (comb, img, idx))
    fams = [_family(cv_, "p_not_better", "F1 combinations vol_high", ["linear", "image", "method"]),
            _family(iv, "p_vs_lr", "F2a image_results vol_high vs lr", ["model"]),
            _family(iv, "p_vs_lr_vm", "F2b image_results vol_high vs lr_vm", ["model"])]
    for col in [c for c in xv.columns if c.startswith("p_vs_") and xv[c].notna().any()]:
        fams.append(_family(xv, col, f"F3 index_results vol_high {col}", ["model"]))
    mt = pd.concat(fams, ignore_index=True)

    # claims in FINDINGS_FOR_SLIDES.txt that cite a p-value: (claim, cited, file, row filter, p column, family)
    def crow(lin, im, meth):
        return ("combinations", dict(linear=lin, image=im, method=meth), "p_not_better", "F1 combinations vol_high")
    claims = [
        ("img_vm vs raw-window logistic (sec. 2)", "p = 0.045",
         ("image_results", dict(model="img_vm"), "p_vs_lr", "F2a image_results vol_high vs lr")),
        ("img_vm_resid vs raw-window logistic (sec. 2)", "p = 0.01",
         ("image_results", dict(model="img_vm_resid"), "p_vs_lr", "F2a image_results vol_high vs lr")),
        ("raw-window logistic + img_vm, avg (+0.064)", "p < 0.001", crow("lr", "img_vm", "avg 50/50")),
        ("raw-window logistic + image ensemble, stack", "p = 0.02", crow("lr", "img_ens", "stack (past folds)")),
        ("feature logistic + img_vm_auc, avg", "p = 0.002", crow("lr_feat", "img_vm_auc", "avg 50/50")),
        ("feature logistic + img_vm_auc, stack", "p = 0.005", crow("lr_feat", "img_vm_auc", "stack (past folds)")),
        ("feature logistic + img_vm, avg", "p = 0.004", crow("lr_feat", "img_vm", "avg 50/50")),
        ("VIX + index logistic + image ensemble, avg", "p = 0.05", crow("lr_vm", "img_ens", "avg 50/50")),
        ("linear ensemble + image ensemble, avg (0.773)", "p = 0.28", crow("ens_lin", "img_ens", "avg 50/50")),
        ("ens_all vs HAR (sec. 6)", "p = 0.006",
         ("index_results", dict(model="ens_all"), "p_vs_har", "F3 index_results vol_high p_vs_har")),
    ]
    files = {"combinations": cv_, "image_results": iv, "index_results": xv}
    out = []
    for claim, cited, (fname, filt, pcol, fam) in claims:
        d = files[fname]
        m = np.ones(len(d), bool)
        for k, v in filt.items():
            m &= (d[k] == v).to_numpy()
        row = dict(claim=claim, cited=cited, file=f"results/v3/{fname}.csv", match=json.dumps(filt), p_column=pcol,
                   family=fam)
        if m.sum() != 1:
            out.append(dict(row, verdict=f"could not match to exactly one row ({int(m.sum())} found)"))
            continue
        p = float(d.loc[m, pcol].iloc[0])
        f = mt[mt.family == fam]
        test = " | ".join(str(d.loc[m, k].iloc[0]) for k in
                          (["linear", "image", "method"] if fname == "combinations" else ["model"])) + f" [{pcol}]"
        fr = f[f.test == test].iloc[0]
        out.append(dict(row, m=int(fr.m), p_raw=p, p_conservative=fr.p_conservative, p_holm=fr.p_holm,
                        q_bh=fr.q_bh, survives_holm=bool(fr.survives_holm), survives_bh=bool(fr.survives_bh)))
    claims_df = pd.DataFrame(out)
    claims_df = hires_claims(V3, C, claims_df, log)
    claims_df["verdict"] = claims_df.apply(_verdict, axis=1)
    log("C multiple testing done")
    return mt, claims_df


def hires_claims(V3, C, df, log):
    """Re-run each claim's paired bootstrap (block 20, seed 0, as in the original) first with 1,000 resamples to check
    it reproduces the stored p exactly, then with 10,000 resamples. Bonferroni p x m bounds Holm from above."""
    preds = {}
    rows = []
    for _, row in df.iterrows():
        filt = json.loads(row["match"])
        label = "vol_high"
        test = V3.test_index(label)
        y = V3.D[f"y_{label}"][test].astype(int)
        if row["file"].endswith("combinations.csv"):
            pl, pi = C.get(filt["linear"], label), C.get(filt["image"], label)
            if filt["method"].startswith("avg"):
                pa = (pl + pi) / 2
            else:
                key = (filt["linear"], filt["image"])
                if key not in preds:
                    preds[key] = C.walk_forward_combos(y, pl, pi, C.fold_ids(label))
                pa = preds[key][0] if filt["method"].startswith("blend") else preds[key][1]
            pb = pl
        elif row["file"].endswith("image_results.csv"):
            pa = np.load(C.IMG / f"wf__{filt['model']}__{label}.npy")
            pb = V3.load_pred("lr", label)
        else:
            pa = V3.ensembles(label)[filt["model"]]
            pb = V3.load_pred("har", label)
        # 1k with the original helper must reproduce the stored p; the fast version must then agree with it exactly
        _, _, _, p1k = V3.paired_auc_boot(y, pa, pb, n=N_BOOT_FILE, seed=0)
        p1k_fast, _ = paired_auc_boot_fast(y, pa, pb, n=N_BOOT_FILE, seed=0)
        if abs(p1k_fast - p1k) > 1e-12:
            raise SystemExit(f"fast AUC bootstrap disagrees with beat_logreg.paired_auc_boot for {row['claim']}: "
                             f"{p1k_fast} vs {p1k}")
        p10k, n_used = paired_auc_boot_fast(y, pa, pb, n=N_BOOT_HIRES, seed=0)
        p10c = (round(p10k * n_used) + 1) / (n_used + 1)
        rows.append(dict(p_rerun_1k=p1k, reproduces_stored=bool(abs(p1k - row["p_raw"]) < 1e-9),
                         p_rerun_10k=p10c, bonferroni_10k=min(1.0, p10c * row["m"])))
        log(f"  claim re-run: {row['claim']}: stored {row['p_raw']:.3f}, 1k {p1k:.3f}, 10k {p10c:.4f}")
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def _verdict(r):
    if "survives_holm" not in r or pd.isna(r.get("p_raw")):
        return r.get("verdict", "not matched")
    if r.survives_holm:
        return "survives Holm (and BH)"
    if r.get("bonferroni_10k", 1) < 0.05:
        return "survives Holm with 10k resamples (fails at 1k only from resampling resolution)"
    if r.survives_bh:
        return "survives BH only, not Holm"
    return "does not survive"


# ======================================================================= figures and write-up

def figures(a, g):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, (col, actual, lab) in enumerate((("sharpe", g["timed"]["sharpe"], "Sharpe"),
                                            ("max_dd", g["timed"]["max_dd"], "Max drawdown"))):
        for name, color in (("circular_shift", "#4C72B0"), ("block_shuffle", "#DD8452")):
            v = a["null"].loc[a["null"].null == name, col]
            ax[i].hist(v, bins=40, alpha=0.55, color=color, density=True,
                       label=f"{name.replace('_', ' ')} null (n={len(v)})")
        ax[i].axvline(actual, color="k", lw=2, label=f"actual timed: {actual:.3f}")
        ax[i].set_xlabel(lab)
        ax[i].set_ylabel("density")
        ax[i].legend(fontsize=8)
    ax[0].set_title("Same risk-off weeks, random timing: Sharpe")
    ax[1].set_title("Same risk-off weeks, random timing: max drawdown")
    fig.tight_layout()
    fig.savefig(OUT / "vol_timing_null.png", dpi=150)
    plt.close(fig)

    s_b, s_c, s_t = a["s"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for s, lab in ((s_b, "buy and hold"), (s_c, f"constant {a['c_bar']:.3f} exposure"),
                   (s_t, "vol-timed (ens_all)")):
        ax.plot(g["dates"], np.exp(np.cumsum(s)), label=lab, lw=1.5)
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log scale)")
    ax.set_title("Mag 7 index, weekly steps, 2 bp per unit exposure change (out of sample)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "vol_timing_equity.png", dpi=150)
    plt.close(fig)

    gr = a["grid"]
    h = gr[(gr.signal == "ens_all") & (gr.cost_bp == 2)].pivot(index="threshold", columns="risk_off_exposure",
                                                                  values="sharpe")
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(h.to_numpy(), cmap="viridis", origin="lower", aspect="auto")
    ax.set_xticks(range(h.shape[1]), [f"{c:g}" for c in h.columns])
    ax.set_yticks(range(h.shape[0]), [f"{c:g}" for c in h.index])
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            ax.text(j, i, f"{h.iloc[i, j]:.2f}", ha="center", va="center", color="w", fontsize=10)
    hi, hj = list(h.index).index(0.5), list(h.columns).index(0.5)
    ax.add_patch(plt.Rectangle((hj - 0.5, hi - 0.5), 1, 1, fill=False, ec="red", lw=2.5))
    ax.set_xlabel("exposure in predicted high-vol weeks")
    ax.set_ylabel("threshold on P(vol_high)")
    ax.set_title(f"Sharpe, ens_all, 2 bp (buy and hold {g['bh']['sharpe']:.2f}; red = headline)", fontsize=9)
    fig.colorbar(im, ax=ax, label="Sharpe")
    fig.tight_layout()
    fig.savefig(OUT / "vol_timing_sensitivity.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.1f}s] {s}", flush=True)
    np.random.seed(SEED)
    V3, C = _load()
    log("data loaded")
    # the bootstrap index helper here must match beat_logreg's exactly
    assert np.array_equal(block_indices(100, 8, np.random.default_rng(1)),
                          V3.block_starts(100, 8, np.random.default_rng(1)))
    OUT.mkdir(parents=True, exist_ok=True)

    g = step0_gate(V3, log)
    a = section_a(V3, C, g, log)
    direction = section_b(V3, C, log)
    mt, claims = section_c(V3, C, log)

    a["summary"].to_csv(OUT / "vol_timing_summary.csv", index=False)
    with open(OUT / "vol_timing_summary.csv", "a", newline="") as fh:
        fh.write("\n")
        a["null_stats"].to_csv(fh, index=False)
        fh.write("\n")
        a["boot"].to_csv(fh, index=False)
    a["null"].to_csv(OUT / "vol_timing_null.csv", index=False)
    a["grid"].to_csv(OUT / "vol_timing_sensitivity.csv", index=False)
    a["years"].to_csv(OUT / "vol_timing_by_year.csv", index=False)
    a["offsets"].to_csv(OUT / "vol_timing_offsets.csv", index=False)
    direction.to_csv(OUT / "direction_long_cash.csv", index=False)
    mt.to_csv(OUT / "multiple_testing.csv", index=False)
    claims.to_csv(OUT / "findings_claims_check.csv", index=False)
    (OUT / "step0_gate.json").write_text(json.dumps(dict(
        buy_hold=g["bh"], timed=g["timed"], n_steps=int(len(g["r"])), gaps_over_5_days=g["gaps"]), indent=2))
    figures(a, g)
    log("outputs written")

    pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 60)
    print("\n== A1 summary ==\n", a["summary"].round(4).to_string(index=False))
    print("\n== A2 nulls ==\n", a["null_stats"].round(4).to_string(index=False))
    print("\n== A3 bootstrap ==\n", a["boot"].round(4).to_string(index=False))
    print("\n== A4 offsets ==\n", a["offsets"].round(4).to_string(index=False))
    gr = a["grid"]
    print("\n== A5 grid: share of cells where timed Sharpe > matched-constant Sharpe, by signal ==\n",
          gr.assign(win=gr.sharpe > gr.const_sharpe + 1e-9).groupby("signal")["win"].mean().round(3).to_string())
    print("\n== A6 by year ==\n", a["years"].pivot(index="year", columns="strategy", values="sharpe").round(3)
          .to_string())
    print("\n== B direction (long or cash, 5 bp) ==\n", direction.round(4).to_string(index=False))
    print("\n== C families ==\n", mt.groupby("family").agg(m=("m", "first"), holm=("survives_holm", "sum"),
                                                            bh=("survives_bh", "sum")).to_string())
    print("\n== C claims ==\n", claims[["claim", "cited", "p_raw", "p_holm", "q_bh", "p_rerun_10k", "bonferroni_10k",
                                        "verdict"]].round(4).to_string(index=False))
    log("done")


if __name__ == "__main__":
    main()
