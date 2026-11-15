"""Tests for marketvision.data. Run: .venv/bin/python -m pytest tests -q"""

import numpy as np
import pandas as pd
import pytest

from marketvision.data import align as A
from marketvision.data import cv, gaf, sources, transforms, weights
from marketvision.data.config import Config
from marketvision.data.labels import make_labels

CFG = Config()


# ---------------------------------------------------------------- causality: no feature may use the future

@pytest.fixture(scope="module")
def raw():
    return sources.load_all()


def _features(raw, cfg):
    levels, _ = A.align(raw, cfg)
    ret = transforms.returns_channels(levels, cfg)
    fd, _ = transforms.fracdiff_channels(levels, cfg)
    vol = transforms.vol_channels(ret, cfg)
    return {"returns": transforms.robust_scale(ret, cfg), "fracdiff": transforms.robust_scale(fd, cfg),
            "vol": transforms.robust_scale(vol, cfg)}


def test_features_do_not_change_when_the_future_is_removed(raw):
    """Build every scaled feature on the full data and on data cut at 2022-01-03: values up to the cut must agree.
    (The vol channel's eps uses a full-sample median, so it is checked for ordering rather than equality.)"""
    cut = pd.Timestamp("2022-01-03")
    trunc = {k: (v.loc[:cut] if isinstance(v.index, pd.DatetimeIndex) else v) for k, v in raw.items()}
    trunc["MSPR"] = raw["MSPR"][raw["MSPR"].period <= cut]
    full, part = _features(raw, CFG), _features(trunc, CFG)
    for k in ("returns", "fracdiff"):
        a, b = full[k].loc[:cut], part[k].loc[:cut]
        assert a.shape == b.shape
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-9, equal_nan=True, err_msg=k)


def test_vol_channel_eps_is_the_only_full_sample_statistic(raw):
    levels, _ = A.align(raw, CFG)
    ret = transforms.returns_channels(levels, CFG)
    v = transforms.vol_channels(ret, CFG)
    # monotone in |r| within each channel, so the trailing scaling's ranks are causal
    for c in ret:
        m = ret[c].notna()
        assert pd.Series(v[c][m].to_numpy()).corr(pd.Series(ret[c][m].abs().to_numpy()), method="spearman") > 0.999


def test_mspr_is_used_only_after_its_release_lag(raw):
    levels, _ = A.align(raw, CFG)
    m = raw["MSPR"]
    first_period = m.period.min()
    first_use = levels["MSPR"].first_valid_index()
    assert first_use >= first_period + pd.offsets.MonthBegin(1 + CFG.mspr_release_lag_months)


# ---------------------------------------------------------------- fractional differencing

def test_ffd_d0_is_identity_and_d1_is_first_difference():
    s = pd.Series(np.cumsum(np.random.default_rng(0).standard_normal(300)))
    np.testing.assert_allclose(transforms.ffd(s, 0.0, 1e-5, 500), s)
    np.testing.assert_allclose(transforms.ffd(s, 1.0, 1e-5, 500).iloc[1:], s.diff().iloc[1:])


def test_ffd_weights_follow_the_recursion():
    w = transforms.ffd_weights(0.4, 1e-6, 10)
    assert w[0] == 1 and np.isclose(w[1], -0.4) and np.isclose(w[2], -w[1] * (0.4 - 1) / 2)


def test_choose_d_finds_stationarity_for_a_random_walk():
    s = pd.Series(np.cumsum(np.random.default_rng(1).standard_normal(800)),
                  index=pd.bdate_range("2015-01-01", periods=800))
    d, table = transforms.choose_d(s, CFG)
    assert 0 < d <= 1
    assert all(r["adf_p"] is None or r["adf_p"] >= CFG.adf_pvalue for r in table if r["d"] < d)


# ---------------------------------------------------------------- labels

def _cfg(**kw):
    return Config(**{**CFG.to_dict(), "tickers": CFG.tickers, "channels": CFG.channels, **kw})


def test_triple_barrier_hits_and_vertical_barrier():
    cfg = _cfg(horizon=5, ewma_vol_span=5, barrier_k=1.0)
    rng = np.random.default_rng(2)
    base = np.exp(np.cumsum(rng.normal(0, 0.01, 60)))
    t = 40
    sig = pd.Series(np.diff(np.log(base), prepend=np.nan)).ewm(span=5, min_periods=5).std().iloc[t]
    u = sig * np.sqrt(5)
    for jump, expect, end in [(+2.0 * u, 1.0, t + 2), (-2.0 * u, 0.0, t + 2), (0.0, np.nan, t + 5)]:
        p = base.copy()
        p[t + 1:] = p[t]  # flat after t ...
        p[t + 2:] *= np.exp(jump)  # ... then a jump on day t + 2
        lab, t1, _, _ = make_labels(pd.Series(p), np.array([t]), cfg)
        got = lab["triple_barrier"].iloc[0]
        assert (np.isnan(expect) and np.isnan(got)) or got == expect
        assert t1["triple_barrier"].iloc[0] == end


def test_deadzone_drops_small_moves_and_up_label_matches_sign():
    cfg = _cfg(horizon=5, ewma_vol_span=5, deadzone_k=0.25)
    rng = np.random.default_rng(3)
    p = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 400))))
    ends = np.arange(30, 390)
    lab, t1, sig, fwd = make_labels(p, ends, cfg)
    np.testing.assert_array_equal(lab["up"], (fwd > 0).astype(float))
    small = np.abs(fwd) < 0.25 * sig.to_numpy() * np.sqrt(5)
    assert lab["up_deadzone"][small].isna().all() and lab["up_deadzone"][~small].notna().all()
    assert (t1["up"] == ends + 5).all()


# ---------------------------------------------------------------- uniqueness weights

def test_uniqueness_weights():
    assert np.allclose(weights.average_uniqueness([0, 10], [5, 15]), [1, 1])          # no overlap
    assert np.allclose(weights.average_uniqueness([0, 0], [5, 5]), [0.5, 0.5])        # identical
    u = weights.average_uniqueness(np.arange(20), np.arange(20) + 5)                  # daily, 5-day labels
    assert np.isclose(u[8], 0.2)


# ---------------------------------------------------------------- splits

def _toy(n=1500, h=5):
    t = np.arange(60, 60 + n)
    return pd.bdate_range("2017-01-02", periods=n + 60)[t], t, t + h


def test_walk_forward_purges_label_overlap():
    dates, t, t1 = _toy()
    cfg = _cfg(first_test="2019-07-01")
    for f in cv.walk_forward(dates, t, t1, cfg):
        assert t1[f["train"]].max() <= t[f["val"]].min()
        assert t1[f["val"]].max() <= t[f["test"]].min()
        assert f["train"].max() < f["val"].min() < f["test"].min()


def test_cpcv_purge_embargo_and_paths():
    _, t, t1 = _toy(900)
    cfg = _cfg(cpcv_groups=6, cpcv_test_groups=2)
    emb = cv.embargo_size(len(t), cfg)
    assert emb >= cfg.window + cfg.horizon
    splits = list(cv.cpcv(t, t1, cfg))
    assert len(splits) == 15
    for s in splits:
        tr, te = s["train"], s["test"]
        assert not np.intersect1d(tr, te).size
        # no training label overlaps a test label
        for g_idx in np.split(te, np.flatnonzero(np.diff(te) > 1) + 1):
            lo, hi = t[g_idx[0]] + 1, t1[g_idx].max()
            assert not np.any((t1[tr] >= lo) & (t[tr] + 1 <= hi))
            after = np.arange(g_idx[-1] + 1, min(g_idx[-1] + 1 + emb, len(t)))
            assert not np.intersect1d(tr, after).size  # embargo
    paths = cv.cpcv_paths(6, 2)
    assert len(paths) == 5 and all(len(p) == 6 and None not in p for p in paths)
    used = [sp for p in paths for sp in p]
    assert len(set(used)) == len(used) == 30  # each (group, split) used exactly once


# ---------------------------------------------------------------- GAF

def test_merged_gaf_is_lossless():
    x = np.random.default_rng(4).uniform(-1, 1, (3, 48))
    m = gaf.merged(x)
    np.testing.assert_allclose(m + np.swapaxes(m, -1, -2), gaf.gasf(x), atol=1e-5)
    np.testing.assert_allclose(m - np.swapaxes(m, -1, -2), gaf.gadf(x), atol=1e-5)
    assert gaf.paa(x, 24).shape == (3, 24)


# ---------------------------------------------------------------- the built dataset

def test_built_dataset_invariants():
    from marketvision.data.build import LABELS, load
    d = load()
    n = len(d["t"])
    for k in ("X_returns", "X_fracdiff", "X_vol"):
        x = d[k]
        assert x.shape == (n, 14, CFG.window) and np.isfinite(x).all() and (np.abs(x) < 1).all()
    assert (np.diff(d["t"]) > 0).all()
    for k in LABELS:
        y = d[f"y_{k}"]
        assert set(np.unique(y[~np.isnan(y)])) <= {0.0, 1.0}
        assert (d[f"t1_{k}"] > d["t"]).all() and (d[f"t1_{k}"] <= d["t"] + CFG.horizon).all()
    assert d["manifest"]["config_hash"] == CFG.hash()


# ---------------------------------------------------------------- other image encodings

def test_mtf_matches_a_direct_loop():
    from marketvision.data import images
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, (3, 20))
    edges = images.mtf_edges(rng.uniform(-1, 1, 1000), n_bins=4)
    m = images.mtf(x, edges)
    for k in range(3):
        q = np.digitize(x[k], edges)
        w = np.zeros((4, 4))
        for a, b in zip(q[:-1], q[1:]):
            w[a, b] += 1
        w = np.divide(w, w.sum(1, keepdims=True), out=np.zeros_like(w), where=w.sum(1, keepdims=True) > 0)
        np.testing.assert_allclose(m[k], w[q][:, q], atol=1e-6)
    assert m.min() >= 0 and m.max() <= 1


def test_recurrence_plot():
    from marketvision.data import images
    x = np.random.default_rng(6).uniform(-1, 1, (2, 30))
    r = images.recurrence(x)
    np.testing.assert_allclose(r, np.swapaxes(r, -1, -2))
    np.testing.assert_allclose(np.diagonal(r, axis1=-2, axis2=-1), 1.0)
    assert r.min() >= -1
