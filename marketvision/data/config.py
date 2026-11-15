"""Every choice the pipeline makes, in one place. The config is hashed into the dataset manifest, so a dataset can
always be traced back to the exact settings that built it."""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_YAHOO = ROOT / "data" / "raw" / "yahoo"
RAW_FINNHUB = ROOT / "data" / "raw" / "finnhub"
OUT_ROOT = ROOT / "data" / "processed" / "v2"

MAG7 = ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA")


@dataclass(frozen=True)
class Config:
    # ---- universe and windows
    tickers: tuple = MAG7
    window: int = 48            # trading days per GAF image
    horizon: int = 5            # label horizon in trading days
    stride: int = 1             # a new window every trading day

    # ---- alignment (master calendar = days on which all 7 stocks traded)
    max_ffill_days: int = 3     # longest gap a daily macro series may be forward-filled across
    mspr_release_lag_months: int = 1  # MSPR for month M is first used on the first trading day of month M+2

    # ---- quality checks
    outlier_mad_k: float = 10.0     # flag |r - median| > k * 1.4826 * MAD over the full sample (reported, not removed)
    stale_run_days: int = 5         # flag runs of >= this many identical closes

    # ---- scaling (all trailing, so each value only uses data up to its own day)
    scale_lookback: int = 252
    scale_min_periods: int = 126
    winsor_z: float = 5.0           # clip robust z-scores to +-5 before the tanh squash

    # ---- fractional differentiation (fixed-width window, Lopez de Prado 2018 ch. 5)
    fracdiff_d_grid: tuple = tuple(round(0.05 * i, 2) for i in range(0, 21))
    fracdiff_threshold: float = 1e-3   # drop weights smaller than this
    fracdiff_max_width: int = 126      # cap on the window (documented truncation)
    adf_pvalue: float = 0.05           # pick the smallest d whose series passes ADF at this level
    fracdiff_fit_end: str = "2019-06-30"  # d is chosen on data up to here only (before the first test fold)

    # ---- labels
    ewma_vol_span: int = 20            # daily volatility estimate sigma_t (EWMA, trailing)
    deadzone_k: float = 0.25           # |r_h| < k * sigma_t * sqrt(h) -> no label
    barrier_k: float = 1.0             # triple-barrier width: +- k * sigma_t * sqrt(h)
    vol_median_lookback: int = 252     # vol_high: future realised vol vs trailing median of past realised vol

    # ---- evaluation splits
    first_test: str = "2019-07-01"
    fold_months: int = 6
    val_windows: int = 126
    embargo_pct: float = 0.01          # embargo after each test block, as a share of all samples
    cpcv_groups: int = 6
    cpcv_test_groups: int = 2

    # ---- channels (name -> how it is built from raw data; see transforms.build_channels)
    channels: tuple = field(default=(
        "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "MAG7",
        "VIX", "TNX", "CURVE", "DXY", "HYG", "MSPR"))

    def to_dict(self):
        return asdict(self)

    def hash(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, default=str).encode()).hexdigest()[:12]
