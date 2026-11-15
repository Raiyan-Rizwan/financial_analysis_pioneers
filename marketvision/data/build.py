"""Build a versioned Market Vision dataset.

    .venv/bin/python -m marketvision.data.build            # writes data/processed/v2/mv2_<config hash>/

Output folder
  dataset.npz         X_returns / X_fracdiff / X_vol (n, 14, 48) scaled to (-1, 1); t, y_*, t1_*, sigma, fwd_logret
  samples.csv         one row per sample: dates, labels, label end dates
  manifest.json       config, config hash, raw-file SHA-256s, library versions, git commit, counts
  quality_report.json full audit of the raw files
  DATA_CARD.md        human-readable summary: sources, processing, labels, splits, limitations
"""

import json
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import align as A
from . import cv, quality, sources, transforms, weights
from .config import OUT_ROOT, ROOT, Config
from .labels import make_labels

LABELS = ("up", "up_deadzone", "triple_barrier", "vol_high")
REPRS = ("returns", "fracdiff", "vol")


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def build_arrays(cfg):
    raw = sources.load_all()
    levels, align_rep = A.align(raw, cfg)
    cal = levels.index
    qrep = quality.audit(raw, cfg, cal)
    ret = transforms.returns_channels(levels, cfg)
    fd, fd_rep = transforms.fracdiff_channels(levels, cfg)
    vol = transforms.vol_channels(ret, cfg)
    scaled = {"returns": transforms.robust_scale(ret, cfg), "fracdiff": transforms.robust_scale(fd, cfg),
              "vol": transforms.robust_scale(vol, cfg)}

    w = cfg.window
    wins = {k: sliding_window_view(v.to_numpy(dtype=np.float32), w, axis=0) for k, v in scaled.items()}  # (n-w+1, C, w)
    ok = np.ones(len(cal) - w + 1, bool)
    for a in wins.values():
        ok &= ~np.isnan(a).any(axis=(1, 2))
    ends_all = np.arange(w - 1, len(cal))
    ok &= ends_all + cfg.horizon < len(cal)
    first = np.flatnonzero(ok)[0]
    sel = np.arange(first, len(ok), cfg.stride)
    sel = sel[ok[sel]]
    ends = ends_all[sel]
    X = {k: np.ascontiguousarray(a[sel]) for k, a in wins.items()}

    labels, t1, sigma, fwd = make_labels(levels["MAG7"], ends, cfg)
    return dict(cfg=cfg, raw=raw, levels=levels, cal=cal, align=align_rep, quality=qrep, fracdiff=fd_rep,
                X=X, ends=ends, labels=labels, t1=t1, sigma=sigma.to_numpy(), fwd=fwd,
                staleness=A.staleness(levels, cfg))


def summarise(b):
    cfg, cal, ends = b["cfg"], b["cal"], b["ends"]
    dates = cal[ends]
    out = {}
    for k in LABELS:
        y = b["labels"][k].to_numpy()
        m = ~np.isnan(y)
        u = weights.average_uniqueness(ends[m], b["t1"][k].to_numpy()[m])
        out[k] = dict(labelled=int(m.sum()), coverage=float(m.mean()), share_1=float(np.nanmean(y)),
                      mean_uniqueness=float(u.mean()), mean_label_days=float((b["t1"][k].to_numpy()[m] - ends[m]).mean()))
    folds = cv.walk_forward(dates, ends, b["t1"]["up"].to_numpy(), cfg)
    return out, folds


def write(b, out_dir):
    cfg, cal, ends = b["cfg"], b["cal"], b["ends"]
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = cal[ends]
    arrays = {f"X_{k}": v for k, v in b["X"].items()}
    for k in LABELS:
        arrays[f"y_{k}"] = b["labels"][k].to_numpy(dtype=np.float32)
        arrays[f"t1_{k}"] = b["t1"][k].to_numpy(dtype=np.int64)
    np.savez_compressed(out_dir / "dataset.npz", t=ends.astype(np.int64), sigma=b["sigma"].astype(np.float32),
                        fwd_logret=b["fwd"].astype(np.float32), channels=np.array(cfg.channels, dtype="U8"),
                        calendar=np.array(cal.strftime("%Y-%m-%d"), dtype="U10"), **arrays)

    samples = pd.DataFrame({"window_start": cal[ends - cfg.window + 1].strftime("%Y-%m-%d"),
                            "decision_date": dates.strftime("%Y-%m-%d"), "fwd_logret_h": b["fwd"],
                            "sigma_daily": b["sigma"]})
    for k in LABELS:
        samples[f"y_{k}"] = b["labels"][k]
        samples[f"label_end_{k}"] = cal[np.minimum(b["t1"][k].to_numpy(), len(cal) - 1)].strftime("%Y-%m-%d")
    samples.to_csv(out_dir / "samples.csv", index=False)

    label_stats, folds = summarise(b)
    libs = {m: version(m) for m in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "torch")}
    manifest = dict(
        dataset=out_dir.name, created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), config_hash=cfg.hash(),
        config=cfg.to_dict(), git_commit=_git_commit(), python=sys.version.split()[0], libraries=libs,
        raw_files=sources.raw_manifest(), calendar=dict(first=str(cal[0].date()), last=str(cal[-1].date()),
                                                         trading_days=int(len(cal))),
        samples=dict(n=int(len(ends)), first_decision=str(dates[0].date()), last_decision=str(dates[-1].date())),
        labels=label_stats, alignment=b["align"], longest_identical_run=b["staleness"],
        fracdiff={c: dict(d=r["d"], width=r["width"], adf_p_full_sample=r.get("adf_p_full_sample"))
                  for c, r in b["fracdiff"].items()},
        walk_forward_folds=[dict(name=f["name"], train=int(len(f["train"])), val=int(len(f["val"])),
                                 test=int(len(f["test"]))) for f in folds],
        embargo_samples=cv.embargo_size(len(ends), cfg),
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (out_dir / "quality_report.json").write_text(json.dumps(b["quality"], indent=2, default=str))
    (out_dir / "DATA_CARD.md").write_text(data_card(b, manifest))
    return manifest


def data_card(b, man):
    cfg = b["cfg"]
    L = [f"# Data card: {man['dataset']}", "",
         f"Built {man['created']} from git commit `{(man['git_commit'] or 'unknown')[:10]}`, config hash "
         f"`{man['config_hash']}`. {man['samples']['n']:,} samples, decision days {man['samples']['first_decision']} "
         f"to {man['samples']['last_decision']}, on a calendar of {man['calendar']['trading_days']:,} trading days "
         f"({man['calendar']['first']} to {man['calendar']['last']}).", "",
         "## Sources", "", "| File | SHA-256 (first 16) | Bytes |", "|---|---|---|"]
    for f, v in man["raw_files"].items():
        L.append(f"| `{f}` | `{v['sha256'][:16]}` | {v['bytes']:,} |")
    L += ["", "Prices are Yahoo Finance daily bars (adjusted close for stocks and HYG; close for VIX, ^TNX, ^IRX and "
          "the dollar index). Insider sentiment is Finnhub's monthly MSPR.", "",
          "## Calendar and point-in-time alignment", "",
          f"- Master calendar: days on which all seven stocks have an adjusted close.",
          f"- Daily macro series are forward-filled across at most {cfg.max_ffill_days} missing days; longer gaps stay "
          "missing and remove the affected windows.",
          f"- MSPR for month M is first used on the first trading day of month M + {1 + cfg.mspr_release_lag_months}, "
          "so a full month passes after the period ends before it can influence a feature.",
          "- The Mag 7 index is recomputed from the stock prices (daily-rebalanced equal weight). Maximum relative "
          f"difference from the stored index file: {b['quality']['mag7_index_recomputed_max_rel_diff']:.1e}.", "",
          "| Series | Missing on calendar | Forward-filled | Still missing | Extra dates dropped |", "|---|---|---|---|---|"]
    for k, v in b["align"].items():
        if "missing_on_calendar" in v:
            L.append(f"| {k} | {v['missing_on_calendar']} | {v['forward_filled']} | {v['still_missing']} | "
                     f"{v['extra_dates_dropped']} |")
    flags = quality.flags(b["quality"])
    L += ["", "## Data quality", "", "Checks: duplicate dates, missing values, non-positive prices, close outside the "
          "high-low range, dates off the calendar, runs of identical closes, adjusted-close factor changes "
          f"(dividends and splits), and extreme moves (|r - median| > {cfg.outlier_mad_k:g} x 1.4826 x MAD). "
          "Extreme moves are reported and kept: they are real market events, and the robust scaling below limits "
          "their influence. Full detail: `quality_report.json`.", ""]
    L += [f"- {f}" for f in flags] or ["- No issues found."]
    L += ["", "## Channels", "", "14 channels: the 7 stocks, the Mag 7 index, VIX, 10-year yield (TNX), yield curve "
          "(TNX - 3-month IRX), dollar index (DXY), high-yield bonds (HYG) and mean insider sentiment (MSPR).", "",
          "| Representation | Definition |", "|---|---|",
          "| `returns` | log returns of prices, log change of VIX, first differences of TNX and the curve, MSPR / 100 |",
          "| `fracdiff` | fractionally differenced log levels: smallest d making the series stationary (ADF p < "
          f"{cfg.adf_pvalue}), chosen on data up to {cfg.fracdiff_fit_end} only |",
          "| `vol` | ln(\\|returns channel\\| + eps), eps = 0.1 x median of the non-zero absolute values |", "",
          f"Scaling, for every representation: trailing {cfg.scale_lookback}-day robust z-score "
          f"z = (x - median) / (1.4826 MAD) (rolling std where MAD = 0; at least {cfg.scale_min_periods} days of "
          f"history), clipped to +-{cfg.winsor_z:g}, then x' = tanh(z / 2) in (-1, 1). Windows: {cfg.window} trading "
          f"days, a new one every {cfg.stride} day(s). A window is kept only if all three representations are complete.",
          "", "### Fractional differencing orders", "",
          "| Channel | d | Window width | ADF p, fit period | ADF p, full sample (diagnostic) | Correlation with the level |",
          "|---|---|---|---|---|---|"]
    weak = []
    for c, r in b["fracdiff"].items():
        row = next((x for x in r["table"] if x["d"] == r["d"]), {})
        full = r.get("adf_p_full_sample")
        if full is not None and full >= cfg.adf_pvalue:
            weak.append(c)
        L.append(f"| {c} | {r['d']:.2f} | {r['width']} | {row.get('adf_p', '—')} | {full if full is not None else '—'} | "
                 f"{row.get('corr', '—')} |")
    L += ["", "A d near 0 means the level is already stationary; d = 1 is an ordinary difference. Intermediate d "
          "keeps more memory of the level than returns do (higher correlation with the level). d is chosen on the "
          f"fit period (to {cfg.fracdiff_fit_end}) so that no test-period data influences it; the full-sample "
          "p-value is shown only to check whether stationarity held afterwards."
          + (f" It did not for: {', '.join(weak)}. The robust trailing scaling still bounds these series, but "
             "they drift over the sample, so `fracdiff` inputs should be treated as less stationary than `returns`."
             if weak else " It held for every channel."), "",
          "## Labels", "", "All labels are for the equal-weight Mag 7 index, decided at the close of day t. "
          f"h = {cfg.horizon} trading days; sigma_t is an EWMA (span {cfg.ewma_vol_span}) of daily log-return "
          "volatility using data up to t.", "",
          "| Label | Definition | Labelled | Share = 1 | Mean uniqueness | Mean label length (days) |",
          "|---|---|---|---|---|---|"]
    defs = {"up": "ln(P_{t+h}/P_t) > 0",
            "up_deadzone": f"same, unlabelled when \\|return\\| < {cfg.deadzone_k} sigma_t sqrt(h)",
            "triple_barrier": f"first touch of +-{cfg.barrier_k} sigma_t sqrt(h) within h days (closes); "
                              "unlabelled if neither is touched",
            "vol_high": f"std(r_t+1..t+h) > trailing {cfg.vol_median_lookback}-day median of past h-day std"}
    for k, v in man["labels"].items():
        L.append(f"| `{k}` | {defs[k]} | {v['labelled']:,} ({v['coverage']:.0%}) | {v['share_1']:.1%} | "
                 f"{v['mean_uniqueness']:.3f} | {v['mean_label_days']:.2f} |")
    L += ["", "Mean uniqueness is the average share of a label's return days not shared with other labels "
          "(1 = no overlap). Daily windows with 5-day labels give about 0.2, which is why training uses "
          "uniqueness weights (`weights.training_weights`).", "",
          "## Splits", "",
          f"Walk-forward: expanding training window, {cfg.fold_months}-month test blocks from {cfg.first_test}, the "
          f"last {cfg.val_windows} samples before each block for validation. Training samples' labels end before "
          "the first validation decision; validation labels end before the first test decision (purging).", "",
          "| Fold | Train | Val | Test |", "|---|---|---|---|"]
    L += [f"| {f['name']} | {f['train']:,} | {f['val']} | {f['test']} |" for f in man["walk_forward_folds"]]
    L += ["", f"Combinatorial purged CV: {cfg.cpcv_groups} contiguous groups, {cfg.cpcv_test_groups} test groups per "
          f"split ({_comb(cfg.cpcv_groups, cfg.cpcv_test_groups)} splits, "
          f"{_comb(cfg.cpcv_groups - 1, cfg.cpcv_test_groups - 1)} backtest paths). Purging removes training "
          f"samples whose label overlaps a test group; an embargo of {man['embargo_samples']} samples after each "
          "test group (at least window + horizon) stops training windows from containing test-period returns.", "",
          "## Known limitations", "",
          "- **Selection bias.** The seven stocks are chosen with hindsight: they are the largest winners of the "
          "period. Results describe these stocks, not the market, and backtested returns would be inflated.",
          "- **Adjusted prices are revised.** Yahoo back-adjusts history for dividends and splits; returns are "
          "unaffected, but price levels (used by `fracdiff`) are rescaled after the fact.",
          "- **Closing times differ.** VIX closes at 4:15 pm ET and the dollar index trades nearly 24 hours, so "
          "their daily closes are not perfectly simultaneous with stock closes.",
          "- **Barriers use closes only.** The index has no intraday high/low, so the triple barrier can miss "
          "intraday touches.",
          "- **MSPR revisions.** Finnhub may revise past sentiment values; the snapshot hash pins the version used.",
          "- **One market regime family.** 2017-2026 is a single, mostly bullish period for these stocks.", ""]
    return "\n".join(L)


def _comb(n, k):
    from math import comb
    return comb(n, k)


def load(path=None):
    """Load a built dataset. path: folder; default = the one named in data/processed/v2/LATEST."""
    folder = path or OUT_ROOT / (OUT_ROOT / "LATEST").read_text().strip()
    z = np.load(folder / "dataset.npz")
    d = {k: z[k] for k in z.files}
    d["dates"] = pd.DatetimeIndex(d["calendar"][d["t"]])
    d["manifest"] = json.loads((folder / "manifest.json").read_text())
    return d


def main():
    cfg = Config()
    t0 = time.time()
    b = build_arrays(cfg)
    out = OUT_ROOT / f"mv2_{cfg.hash()}"
    man = write(b, out)
    (OUT_ROOT / "LATEST").write_text(out.name)
    print(f"built {out.relative_to(ROOT)} in {time.time() - t0:.0f}s: {man['samples']['n']:,} samples")
    for k, v in man["labels"].items():
        print(f"  {k:15s} labelled {v['labelled']:5d} ({v['coverage']:.0%})  share=1 {v['share_1']:.1%}  "
              f"uniqueness {v['mean_uniqueness']:.3f}")
    print("  fracdiff d:", {c: v["d"] for c, v in man["fracdiff"].items()})


if __name__ == "__main__":
    main()
