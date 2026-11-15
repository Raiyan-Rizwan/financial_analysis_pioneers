"""Load the raw files exactly as downloaded, and fingerprint them (SHA-256) so a dataset records which raw snapshot
it was built from."""

import hashlib

import pandas as pd

from .config import RAW_FINNHUB, RAW_YAHOO

YAHOO_FILES = ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "VIX", "TNX", "IRX", "DXY", "HYG")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_manifest():
    files = [RAW_YAHOO / f"{n}_ohlcv.csv" for n in YAHOO_FILES]
    files += [RAW_YAHOO / "MAG7_equal_weight_index.csv", RAW_FINNHUB / "MAG7_insider_sentiment_monthly.csv"]
    return {str(p.relative_to(p.parents[2])): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files}


def load_ohlcv(name):
    df = pd.read_csv(RAW_YAHOO / f"{name}_ohlcv.csv", parse_dates=["date"], index_col="date").sort_index()
    return df


def load_all():
    """Returns raw frames keyed by name, untouched apart from date parsing and sorting."""
    raw = {n: load_ohlcv(n) for n in YAHOO_FILES}
    raw["MAG7_INDEX_FILE"] = pd.read_csv(RAW_YAHOO / "MAG7_equal_weight_index.csv", parse_dates=["date"],
                                         index_col="date").sort_index()
    raw["MSPR"] = pd.read_csv(RAW_FINNHUB / "MAG7_insider_sentiment_monthly.csv", parse_dates=["period"])
    return raw
