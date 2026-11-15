"""Labels for a decision made at the close of day t, with each label's end time t1 (needed for purging).

  up             1[ln(P_{t+h} / P_t) > 0]                                    t1 = t + h
  up_deadzone    same, but no label when |ln(P_{t+h}/P_t)| < k_dz * sigma_t * sqrt(h)
  triple_barrier first of: upper barrier +k_b * sigma_t * sqrt(h) (label 1), lower barrier (label 0), or day t + h
                 (no label). Uses daily closes. t1 = day of first touch, or t + h.
  vol_high       1[std(r_{t+1..t+h}) > median over the last 252 days of std(r_{s-h+1..s})]   t1 = t + h

sigma_t is an EWMA estimate of daily log-return volatility using returns up to and including day t.
All labels are on the equal-weight Mag 7 index. NaN means "no label" and the sample is skipped for that target.
"""

import numpy as np
import pandas as pd


def make_labels(index_level, ends, cfg):
    """index_level: Series on the master calendar. ends: integer positions of decision days t.
    Returns (labels DataFrame, t1 positions DataFrame, sigma Series), one row per decision day."""
    h = cfg.horizon
    lp = np.log(index_level.to_numpy(dtype=float))
    r = np.diff(lp, prepend=np.nan)
    sigma = pd.Series(r).ewm(span=cfg.ewma_vol_span, min_periods=cfg.ewma_vol_span).std().to_numpy()
    n = len(lp)
    ends = np.asarray(ends)
    ok = ends + h < n
    lab = {k: np.full(len(ends), np.nan) for k in ("up", "up_deadzone", "triple_barrier", "vol_high")}
    t1 = {k: (ends + h).astype(np.int64) for k in lab}  # default label end; the triple barrier can end earlier
    fwd = np.full(len(ends), np.nan)

    rs = pd.Series(r)
    rv_past = rs.rolling(h).std().to_numpy()
    rv_med = pd.Series(rv_past).rolling(cfg.vol_median_lookback, min_periods=cfg.vol_median_lookback // 2).median()
    rv_med = rv_med.to_numpy()

    for i, t in enumerate(ends):
        if not ok[i]:
            continue
        R = lp[t + h] - lp[t]
        fwd[i] = R
        lab["up"][i] = float(R > 0)
        t1["up"][i] = t + h
        s = sigma[t]
        if np.isfinite(s):
            band = s * np.sqrt(h)
            if abs(R) >= cfg.deadzone_k * band:
                lab["up_deadzone"][i] = float(R > 0)
            t1["up_deadzone"][i] = t + h
            path = lp[t + 1:t + h + 1] - lp[t]
            u = cfg.barrier_k * band
            hit_up = np.flatnonzero(path >= u)
            hit_dn = np.flatnonzero(path <= -u)
            first_up = hit_up[0] if len(hit_up) else h
            first_dn = hit_dn[0] if len(hit_dn) else h
            if first_up < first_dn:
                lab["triple_barrier"][i], t1["triple_barrier"][i] = 1.0, t + 1 + first_up
            elif first_dn < first_up:
                lab["triple_barrier"][i], t1["triple_barrier"][i] = 0.0, t + 1 + first_dn
            else:
                t1["triple_barrier"][i] = t + h  # vertical barrier: no label
        if np.isfinite(rv_med[t]):
            fut = np.std(r[t + 1:t + h + 1], ddof=1)
            lab["vol_high"][i] = float(fut > rv_med[t])
            t1["vol_high"][i] = t + h
    return pd.DataFrame(lab), pd.DataFrame(t1), pd.Series(sigma[ends]), fwd
