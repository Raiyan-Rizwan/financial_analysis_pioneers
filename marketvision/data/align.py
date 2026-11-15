"""Put every source on one trading calendar without letting any value be used before it was public.

Master calendar: days on which all seven stocks have an adjusted close. Daily macro series are reindexed to it and
forward-filled across at most `max_ffill_days` missing days; longer gaps stay missing and are reported. Monthly
insider sentiment (MSPR) for month M is first usable on the first trading day of month M + 1 + release lag.
"""

import numpy as np
import pandas as pd


def master_calendar(raw, cfg):
    closes = pd.concat({t: raw[t]["Adj Close"] for t in cfg.tickers}, axis=1)
    return closes.dropna().index


def mag7_index(adj):
    """Equal-weight Mag 7 index, rebalanced daily: level_t = 100 * prod(1 + mean_i r_i,t). Same definition as
    notebook 01, recomputed here so the pipeline does not depend on a derived file."""
    r = adj.pct_change().mean(axis=1)
    r.iloc[0] = 0.0
    return 100 * (1 + r).cumprod()


def align(raw, cfg):
    cal = master_calendar(raw, cfg)
    adj = pd.concat({t: raw[t]["Adj Close"] for t in cfg.tickers}, axis=1).reindex(cal)
    report = {}
    macro = {}
    for name, col in [("VIX", "Close"), ("TNX", "Close"), ("IRX", "Close"), ("DXY", "Close"), ("HYG", "Adj Close")]:
        s = raw[name][col]
        on_cal = s.reindex(cal)
        filled = on_cal.ffill(limit=cfg.max_ffill_days)
        report[name] = dict(missing_on_calendar=int(on_cal.isna().sum()),
                            forward_filled=int(filled.notna().sum() - on_cal.notna().sum()),
                            still_missing=int(filled.isna().sum()),
                            extra_dates_dropped=int(len(s.index.difference(cal))))
        macro[name] = filled

    # Point-in-time insider sentiment: mean MSPR of the 7 companies, usable from month M + 1 + lag
    m = raw["MSPR"]
    mspr = m.pivot(index="period", columns="symbol", values="mspr")[list(cfg.tickers)].dropna().mean(axis=1)
    usable_from = mspr.index + pd.offsets.MonthBegin(1 + cfg.mspr_release_lag_months)
    mspr = pd.Series(mspr.to_numpy(), index=usable_from)
    mspr_daily = mspr.reindex(cal.union(mspr.index)).ffill().reindex(cal)
    report["MSPR"] = dict(months=int(len(mspr)), first_usable=str(usable_from.min().date()),
                          release_lag_months=cfg.mspr_release_lag_months)

    levels = pd.DataFrame({**{t: adj[t] for t in cfg.tickers}, "MAG7": mag7_index(adj), **macro,
                           "MSPR": mspr_daily}, index=cal)
    return levels, report


def staleness(levels, cfg):
    """Longest run of identical consecutive values per column (a stale feed shows up as a long run)."""
    out = {}
    for c in levels:
        s = levels[c].dropna()
        same = s.diff().eq(0)
        runs = same.groupby((~same).cumsum()).sum()
        out[c] = int(runs.max() + 1) if len(runs) else 0
    return out


def log_return(s):
    return np.log(s).diff()
