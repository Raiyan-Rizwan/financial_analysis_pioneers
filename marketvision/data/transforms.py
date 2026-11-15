"""Turn aligned levels into the 14 model channels, in three representations, and scale them to [-1, 1] for GAF.

Representations
  returns   log returns of prices; log change of VIX; first differences of the 10-year yield and the curve; MSPR level
  fracdiff  fractionally differenced log levels (Lopez de Prado 2018, ch. 5): the smallest order d that makes each
            series stationary, so more of its memory survives than with plain returns
  vol       ln(|returns channel| + eps): a volatility-aware version of each channel

Scaling: a trailing robust z-score (rolling median and MAD over 252 days), winsorised at +-5, then tanh(z / 2) so
values lie in (-1, 1) as the Gramian Angular Field requires. Every statistic uses only data up to its own day.
"""

import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def returns_channels(levels, cfg):
    lv = levels
    out = {t: np.log(lv[t]).diff() for t in [*cfg.tickers, "MAG7"]}
    out["VIX"] = np.log(lv["VIX"]).diff()
    out["TNX"] = lv["TNX"].diff()
    out["CURVE"] = (lv["TNX"] - lv["IRX"]).diff()
    out["DXY"] = np.log(lv["DXY"]).diff()
    out["HYG"] = np.log(lv["HYG"]).diff()
    out["MSPR"] = lv["MSPR"] / 100.0
    return pd.DataFrame(out)[list(cfg.channels)]


def level_channels(levels, cfg):
    """The undifferenced counterpart of each channel, for fractional differencing."""
    lv = levels
    out = {t: np.log(lv[t]) for t in [*cfg.tickers, "MAG7"]}
    out["VIX"] = np.log(lv["VIX"])
    out["TNX"] = lv["TNX"]
    out["CURVE"] = lv["TNX"] - lv["IRX"]
    out["DXY"] = np.log(lv["DXY"])
    out["HYG"] = np.log(lv["HYG"])
    out["MSPR"] = lv["MSPR"] / 100.0
    return pd.DataFrame(out)[list(cfg.channels)]


# ---------------------------------------------------------------- fractional differentiation

def ffd_weights(d, threshold, max_width):
    """w_0 = 1, w_k = -w_{k-1} (d - k + 1) / k, truncated when |w_k| < threshold or at max_width terms."""
    w = [1.0]
    k = 1
    while k < max_width:
        wk = -w[-1] * (d - k + 1) / k
        if abs(wk) < threshold:
            break
        w.append(wk)
        k += 1
    return np.array(w)


def ffd(series, d, threshold, max_width):
    """Fixed-width-window fractional difference: x~_t = sum_k w_k x_{t-k}. Trailing only; the first len(w)-1 values
    are NaN."""
    w = ffd_weights(d, threshold, max_width)
    x = series.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    if len(x) >= len(w):
        win = sliding_window_view(x, len(w))  # win[i] = x[i .. i+len(w)-1]
        out[len(w) - 1:] = win[:, ::-1] @ w
    return pd.Series(out, index=series.index)


def choose_d(series, cfg):
    """Smallest d on the grid whose FFD series passes the ADF test (p < cfg.adf_pvalue), using only data up to
    cfg.fracdiff_fit_end. Returns (d, table of d -> p-value and correlation with the original)."""
    from statsmodels.tsa.stattools import adfuller

    fit = series.loc[:cfg.fracdiff_fit_end].dropna()
    rows = []
    chosen = None
    for d in cfg.fracdiff_d_grid:
        x = ffd(fit, d, cfg.fracdiff_threshold, cfg.fracdiff_max_width).dropna()
        if len(x) < 60 or x.std() == 0:
            rows.append(dict(d=d, adf_p=None, corr=None))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = float(adfuller(x, maxlag=1, regression="c", autolag=None)[1])
        corr = float(np.corrcoef(x, fit.loc[x.index])[0, 1])
        rows.append(dict(d=d, adf_p=round(p, 4), corr=round(corr, 3)))
        if chosen is None and p < cfg.adf_pvalue:
            chosen = d
    return (1.0 if chosen is None else chosen), rows


def _adf_p(x):
    """Diagnostic only (never used to choose d): ADF p-value of the transformed series over the full sample."""
    from statsmodels.tsa.stattools import adfuller
    if len(x) < 60 or x.std() == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return round(float(adfuller(x, maxlag=1, regression="c", autolag=None)[1]), 4)


def fracdiff_channels(levels, cfg):
    lv = level_channels(levels, cfg)
    out, report = {}, {}
    for c in lv:
        d, table = choose_d(lv[c], cfg)
        out[c] = ffd(lv[c], d, cfg.fracdiff_threshold, cfg.fracdiff_max_width)
        width = len(ffd_weights(d, cfg.fracdiff_threshold, cfg.fracdiff_max_width))
        report[c] = dict(d=d, width=width, table=table, adf_p_full_sample=_adf_p(out[c].dropna()))
    return pd.DataFrame(out)[list(cfg.channels)], report


def vol_channels(ret, cfg):
    absr = ret.abs()
    eps = 0.1 * absr[absr > 0].median()
    return np.log(absr + eps)


# ---------------------------------------------------------------- scaling

def robust_scale(df, cfg):
    """Trailing robust z-score -> winsorise -> tanh(z/2). Rolling median / MAD over cfg.scale_lookback days,
    requiring cfg.scale_min_periods observations; where MAD is 0 (a flat stretch) the rolling std is used."""
    L, m = cfg.scale_lookback, cfg.scale_min_periods
    out = {}
    for c in df:
        x = df[c].to_numpy(dtype=float)
        n = len(x)
        med = np.full(n, np.nan)
        mad = np.full(n, np.nan)
        pad = np.concatenate([np.full(L - 1, np.nan), x])
        win = sliding_window_view(pad, L)  # win[i] = values for days i-L+1 .. i
        cnt = np.sum(~np.isnan(win), axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(win, axis=1)
            mad = 1.4826 * np.nanmedian(np.abs(win - med[:, None]), axis=1)
            sd = np.nanstd(win, axis=1, ddof=1)
        scale = np.where(mad > 0, mad, sd)
        z = (x - med) / np.where(scale > 0, scale, np.nan)
        z = np.where(np.isnan(z) & ~np.isnan(x), 0.0, z)  # zero spread (a flat stretch): treat as "typical"
        z[cnt < m] = np.nan                                 # not enough history yet
        z = np.clip(z, -cfg.winsor_z, cfg.winsor_z)
        out[c] = np.tanh(z / 2)
    return pd.DataFrame(out, index=df.index)
