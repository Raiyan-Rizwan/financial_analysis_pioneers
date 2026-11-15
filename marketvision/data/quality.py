"""Data-quality audit of the raw files. Problems are reported, never silently fixed: the report goes into the dataset
folder and the data card summarises it."""

import numpy as np
import pandas as pd

from .align import mag7_index


RATES = ("TNX", "IRX")  # yields can be zero or negative: use differences, and don't flag non-positive values


def _ohlcv_checks(name, df, cfg, cal):
    c = df["Adj Close"] if "Adj Close" in df else df["Close"]
    r = (c.diff() if name in RATES else np.log(c).diff()).dropna()
    med = r.median()
    mad = 1.4826 * (r - med).abs().median()
    outl = r[(r - med).abs() > cfg.outlier_mad_k * mad] if mad > 0 else r.iloc[:0]
    same = c.diff().eq(0)
    runs = same.groupby((~same).cumsum()).sum()
    hl_bad = int(((df["High"] < df["Low"]) | (df["Close"] > df["High"] * 1.0001) |
                  (df["Close"] < df["Low"] * 0.9999)).sum()) if {"High", "Low", "Close"} <= set(df) else None
    # Ratio Adj Close / Close changes on dividend and split dates; count the days it moves
    ratio_moves = None
    if {"Adj Close", "Close"} <= set(df):
        ratio = (df["Adj Close"] / df["Close"]).dropna()
        ratio_moves = int((ratio.pct_change().abs() > 1e-4).sum())
    return dict(
        rows=int(len(df)), first=str(df.index.min().date()), last=str(df.index.max().date()),
        duplicate_dates=int(df.index.duplicated().sum()), missing_values=int(df.isna().sum().sum()),
        non_positive_prices=0 if name in RATES else int((c <= 0).sum()),
        days_not_on_calendar=int(len(df.index.difference(cal))), calendar_days_missing=int(len(cal.difference(df.index))),
        high_low_inconsistent=hl_bad, adj_factor_changes=ratio_moves,
        longest_identical_run=int(runs.max() + 1) if len(runs) else 0,
        robust_outliers=[dict(date=str(d.date()), log_return=round(float(v), 4)) for d, v in outl.items()],
        max_abs_log_return=round(float(r.abs().max()), 4), max_abs_date=str(r.abs().idxmax().date()),
    )


def audit(raw, cfg, cal):
    rep = {"files": {}}
    for name in [*cfg.tickers, "VIX", "TNX", "IRX", "DXY", "HYG"]:
        rep["files"][name] = _ohlcv_checks(name, raw[name], cfg, cal)

    # The derived index file vs a fresh recomputation from the stock prices
    adj = pd.concat({t: raw[t]["Adj Close"] for t in cfg.tickers}, axis=1).reindex(cal)
    mine = mag7_index(adj)
    theirs = raw["MAG7_INDEX_FILE"]["index_level"].reindex(cal)
    both = pd.concat([mine / mine.iloc[1], theirs / theirs.iloc[1]], axis=1).dropna()
    rep["mag7_index_recomputed_max_rel_diff"] = float((both.iloc[:, 0] / both.iloc[:, 1] - 1).abs().max())

    s = raw["MSPR"]
    rep["mspr"] = dict(rows=int(len(s)), duplicate_symbol_months=int(s.duplicated(["symbol", "period"]).sum()),
                       months_with_all_7=int(s.groupby("period").symbol.nunique().eq(len(cfg.tickers)).sum()),
                       out_of_range=int(((s.mspr < -100) | (s.mspr > 100)).sum()))
    return rep


def flags(rep):
    """Plain-language list of everything a reader should know about."""
    out = []
    for name, f in rep["files"].items():
        if f["duplicate_dates"]:
            out.append(f"{name}: {f['duplicate_dates']} duplicate dates")
        if f["non_positive_prices"]:
            out.append(f"{name}: {f['non_positive_prices']} non-positive prices")
        if f["high_low_inconsistent"]:
            out.append(f"{name}: {f['high_low_inconsistent']} rows where close is outside the high-low range")
        if f["longest_identical_run"] >= 5:
            out.append(f"{name}: {f['longest_identical_run']} identical closes in a row (possible stale feed)")
        if f["robust_outliers"]:
            days = ", ".join(f"{o['date']} ({o['log_return']:+.1%})" for o in f["robust_outliers"][:4])
            more = len(f["robust_outliers"]) - 4
            unit = "change" if name in RATES else "move"
            days = ", ".join(f"{o['date']} ({o['log_return']:+.2f})" if name in RATES else
                             f"{o['date']} ({o['log_return']:+.1%})" for o in f["robust_outliers"][:4])
            n_o = len(f["robust_outliers"])
            out.append(f"{name}: {n_o} extreme daily {unit}{'s' if n_o != 1 else ''} kept as real: {days}"
                       + (f" and {more} more" if more > 0 else ""))
        if f["days_not_on_calendar"]:
            out.append(f"{name}: {f['days_not_on_calendar']} dates outside the stock calendar, dropped")
    if rep["mag7_index_recomputed_max_rel_diff"] > 1e-6:
        out.append(f"MAG7 index file differs from recomputation by up to {rep['mag7_index_recomputed_max_rel_diff']:.2e}")
    if rep["mspr"]["duplicate_symbol_months"]:
        out.append(f"MSPR: {rep['mspr']['duplicate_symbol_months']} duplicate symbol-months")
    return out
