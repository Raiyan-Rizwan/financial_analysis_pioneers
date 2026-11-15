"""Data for the accuracy experiments: stride-1 windows, labels, engineered features and walk-forward folds.

Everything is causal: a window ending on day t only uses data up to t; the label is the 5-day forward return
from t to t+5. Folds purge any training/validation window whose label is not known before the next block starts.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architectures"))
from run_ideas import YAHOO, FINNHUB, MAG7, WIN, HORIZON, build_features  # noqa: E402

TEST_START = "2019-07-01"  # first out-of-sample period
FOLD_MONTHS = 6
VAL_WINDOWS = 126  # ~6 months of daily windows held out (after purge) for model selection / early stopping


def _read(name):
    return pd.read_csv(YAHOO / f"{name}_ohlcv.csv", parse_dates=["date"], index_col="date")


def raw_frames(index):
    adj = pd.concat({t: _read(t)["Adj Close"] for t in MAG7}, axis=1).reindex(index)
    idx = pd.read_csv(YAHOO / "MAG7_equal_weight_index.csv", parse_dates=["date"], index_col="date")
    other = pd.concat({"VIX": _read("VIX")["Close"], "TNX": _read("TNX")["Close"], "IRX": _read("IRX")["Close"],
                       "DXY": _read("DXY")["Close"], "HYG": _read("HYG")["Adj Close"]}, axis=1, sort=True)
    other = other.reindex(index, method="ffill")
    s = pd.read_csv(FINNHUB / "MAG7_insider_sentiment_monthly.csv", parse_dates=["period"])
    mspr = s.pivot(index="period", columns="symbol", values="mspr")[MAG7].dropna().mean(axis=1)
    mspr.index = mspr.index + pd.offsets.MonthBegin(2)
    return adj, idx["index_level"].reindex(index), other, mspr.reindex(index, method="ffill")


def price_feats(level, prefix):
    r = level.pct_change()
    return pd.DataFrame({
        f"{prefix}_ret5": level.pct_change(5), f"{prefix}_ret20": level.pct_change(20),
        f"{prefix}_ret60": level.pct_change(60), f"{prefix}_vol20": r.rolling(20).std(),
        f"{prefix}_ma50gap": level / level.rolling(50, min_periods=40).mean() - 1,
        f"{prefix}_ma200gap": level / level.rolling(200, min_periods=100).mean() - 1,
    })


def market_features(adj, mag7, other, mspr):
    f = [price_feats(mag7, "mag7")]
    vix = other["VIX"]
    curve = other["TNX"] - other["IRX"]
    above50 = (adj > adj.rolling(50, min_periods=40).mean()).mean(axis=1)
    f.append(pd.DataFrame({
        "vix_level": vix, "vix_vs_20d": np.log(vix / vix.rolling(20).mean()), "vix_chg5": vix.diff(5),
        "tnx_level": other["TNX"], "tnx_chg20": other["TNX"].diff(20),
        "curve_level": curve, "curve_chg20": curve.diff(20),
        "dxy_ret20": other["DXY"].pct_change(20),
        "hyg_ret5": other["HYG"].pct_change(5), "hyg_ret20": other["HYG"].pct_change(20),
        "mspr": mspr, "breadth_above50": above50,
        "dispersion20": adj.pct_change(20).std(axis=1),
    }))
    return pd.concat(f, axis=1)


TARGETS = ("up", "vol_up", "vol_high")


def vol_scaled(raw):
    """Volatility-aware version of the 14 series: a_t = ln(|f_t| + eps_c), eps_c = 0.1 x median|f_c|, then the same
    trailing-252-day z-score and tanh(z/2) squash as notebook 02."""
    absf = raw.abs()
    eps = 0.1 * absf[absf > 0].median()
    a = np.log(absf + eps)
    roll = a.rolling(252, min_periods=126)
    z = (a - roll.mean()) / roll.std()
    return np.tanh(z / 2)


def load(horizon=HORIZON, target="up"):
    """target: "up"       index return over the next `horizon` days > 0
               "vol_up"   realised vol of the next `horizon` daily returns > that of the last `horizon`
               "vol_high" realised vol of the next `horizon` daily returns > trailing 252-day median of past vol"""
    assert target in TARGETS, target
    scaled, level, raw = build_features(raw=True)  # notebook 02 scaling; index starts after the 126-day warm-up
    scaled_vol = vol_scaled(raw).reindex(scaled.index).fillna(0)
    full_index = pd.read_csv(YAHOO / "AAPL_ohlcv.csv", parse_dates=["date"], index_col="date").index
    full_index = full_index[full_index <= scaled.index[-1]]
    adj, mag7, other, mspr = raw_frames(full_index)
    market = market_features(adj, mag7, other, mspr).reindex(scaled.index)
    stock = {t: price_feats(adj[t], "own").reindex(scaled.index) for t in MAG7}
    adj = adj.reindex(scaled.index)

    x = scaled.to_numpy()
    n = len(x) - WIN + 1 - horizon  # windows with a known label
    starts = np.arange(n)
    ends = starts + WIN - 1
    dates = scaled.index
    lv = level.to_numpy()
    fwd = lv[ends + horizon] / lv[ends] - 1
    a = adj.to_numpy()
    fwd_stock = a[ends + horizon] / a[ends] - 1  # (n, 7)

    from numpy.lib.stride_tricks import sliding_window_view
    windows = sliding_window_view(x, WIN, axis=0)[:n]  # (n, 14, 48)
    windows_vol = sliding_window_view(scaled_vol.to_numpy(), WIN, axis=0)[:n]
    meta = pd.DataFrame({"window_start": dates[starts], "window_end": dates[ends],
                         "target_date": dates[ends + horizon], "fwd_return": fwd})

    # Realised volatility of the index's daily returns: past = days t-h+1..t, future = days t+1..t+h
    # (computed on the full price history so the trailing median has no warm-up gap, then aligned to window ends)
    r_full = mag7.pct_change()
    rv_past = r_full.rolling(horizon).std()
    vol = pd.DataFrame({"rv_past": rv_past, "rv_fut": rv_past.shift(-horizon),
                        "rv_med": rv_past.rolling(252, min_periods=126).median()}).reindex(dates)
    r = r_full.reindex(dates)
    vol = vol.iloc[ends].reset_index(drop=True)
    y = {"up": fwd > 0, "vol_up": vol.rv_fut > vol.rv_past, "vol_high": vol.rv_fut > vol.rv_med}[target]
    y = np.asarray(y, dtype=np.int64)
    market = market.iloc[ends].reset_index(drop=True)
    if target != "up":  # extra short-horizon volatility features for the volatility targets
        market["rv_past"] = vol.rv_past
        market["rv_past_vs_med"] = np.log(vol.rv_past / vol.rv_med)
        market["rv_past_vs_vol20"] = np.log(vol.rv_past / market.mag7_vol20)
        market["absret1"] = r.abs().to_numpy()[ends]
        # HAR-style features (Corsi 2009): log realised vol at 1, 5, 22 and 66 days and VIX-implied daily vol,
        # each relative to the trailing median so they are scale-free
        med = vol.rv_med.to_numpy()
        for k in (22, 66):
            market[f"log_rv{k}_med"] = np.log(r_full.rolling(k).std().reindex(dates).to_numpy()[ends] / med)
        market["log_rv5_med"] = np.log(vol.rv_past / med)
        market["log_abs1_med"] = np.log(np.maximum(r.abs().to_numpy()[ends], 1e-4) / med)
        market["log_vix_med"] = np.log(market.vix_level / 100 / np.sqrt(252) / med)
    return dict(
        series=windows.astype(np.float32),                       # scaled x in [-1, 1]
        phi=np.arccos(np.clip(windows, -1, 1)).astype(np.float32),
        series_vol=windows_vol.astype(np.float32),                # scaled ln|f| in [-1, 1]
        phi_vol=np.arccos(np.clip(windows_vol, -1, 1)).astype(np.float32),
        y=y, vol=vol, target=target,
        y_stock=(fwd_stock > 0).astype(np.int64),
        market=market,
        stock={t: f.iloc[ends].reset_index(drop=True) for t, f in stock.items()},
        meta=meta, feature_names=list(scaled.columns),
    )


def folds(meta, start=TEST_START, months=FOLD_MONTHS, val_windows=VAL_WINDOWS):
    """Expanding-window walk-forward. Each fold: train | purge | val | purge | test (6 months)."""
    ws, td = meta.window_start, meta.window_end
    target = meta.target_date
    out = []
    t0 = pd.Timestamp(start)
    last = meta.window_start.iloc[-1]
    while t0 <= last:
        t1 = t0 + pd.DateOffset(months=months)
        test = np.flatnonzero((ws >= t0) & (ws < t1))
        before = np.flatnonzero(target < t0)  # labels known before the test block starts
        val = before[-val_windows:]
        train = np.flatnonzero(target < ws.iloc[val[0]])
        assert target.iloc[train[-1]] < ws.iloc[val[0]] and target.iloc[val[-1]] < ws.iloc[test[0]]
        out.append(dict(name=f"{t0:%Y-%m}", train=train, val=val, test=test))
        t0 = t1
    return out


if __name__ == "__main__":
    d = load()
    print(f"{len(d['y'])} windows {d['meta'].window_end.iloc[0]:%Y-%m-%d} → {d['meta'].window_end.iloc[-1]:%Y-%m-%d}, "
          f"{d['y'].mean():.1%} up; market features {d['market'].shape[1]}, NaN rows "
          f"{d['market'].isna().any(axis=1).sum()}")
    for f in folds(d["meta"]):
        print(f"{f['name']}: train {len(f['train'])} val {len(f['val'])} test {len(f['test'])} "
              f"test up {d['y'][f['test']].mean():.0%}")
