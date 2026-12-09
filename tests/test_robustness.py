"""Tests for the pure helpers in experiments/v3/robustness.py. Need no data on disk.
Run: .venv/bin/python -m pytest tests -q"""

import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "v3"))
import robustness as R  # noqa: E402


def test_backtest_matches_hand_computation():
    r = np.array([0.10, -0.20, 0.05, 0.05])
    expo = np.array([1.0, 0.5, 0.5, 1.0])
    # exposure changes from a start of 1.0: 0, 0.5, 0, 0.5; cost 1% per unit of change
    s = [0.10, -0.10 - 0.005, 0.025, 0.05 - 0.005]
    ann = 4
    b = R.backtest(r, expo, cost=0.01, ann=ann)
    mean, sd = sum(s) / 4, statistics.pstdev(s)
    assert b["sharpe"] == pytest.approx(mean / sd * math.sqrt(ann), rel=1e-12)
    assert b["ann_vol"] == pytest.approx(sd * math.sqrt(ann), rel=1e-12)
    assert b["ann_return"] == pytest.approx(math.exp(mean * ann) - 1, rel=1e-12)
    # equity peaks after step 1 (e^0.10) and bottoms after step 2 (e^-0.005)
    assert b["max_dd"] == pytest.approx(math.exp(-0.105) - 1, rel=1e-12)
    assert b["turnover"] == pytest.approx(1.0 / 4 * ann)
    assert b["mean_exposure"] == pytest.approx(0.75)


def test_constant_exposure_keeps_sharpe_and_shrinks_drawdown():
    rng = np.random.default_rng(0)
    r = rng.normal(0.002, 0.03, 300)
    full = R.backtest(r, 1.0, cost=0.0)
    for c in (0.25, 0.5, 0.776):
        part = R.backtest(r, c, cost=0.0, start=c)
        assert part["sharpe"] == pytest.approx(full["sharpe"], rel=1e-12)
        assert part["max_dd"] > full["max_dd"]          # shallower (less negative)
        assert part["ann_vol"] == pytest.approx(c * full["ann_vol"], rel=1e-12)
        assert part["turnover"] == 0.0


def test_circular_shift_keeps_risk_off_count():
    rng = np.random.default_rng(1)
    expo = np.where(rng.random(57) < 0.3, 0.5, 1.0)
    shifts = R.circular_shifts(expo)
    assert shifts.shape == (57, 57)
    assert np.array_equal(shifts[0], expo)
    assert np.all((shifts < 1).sum(axis=1) == (expo < 1).sum())


def test_block_permutation_keeps_risk_off_count():
    rng = np.random.default_rng(2)
    expo = np.where(rng.random(101) < 0.4, 0.5, 1.0)
    for _ in range(20):
        e = R.block_permutation(expo, 8, rng)
        assert len(e) == len(expo) and (e < 1).sum() == (expo < 1).sum()


def test_p_value_conversion():
    assert R.boot_p_conservative(0.0, n=1000) == pytest.approx(1 / 1001)
    assert R.boot_p_conservative(0.045, n=1000) == pytest.approx(46 / 1001)
    assert R.boot_p_conservative(1.0, n=1000) == pytest.approx(1.0)


def test_holm_and_bh_match_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.01, 0.04, 0.03, 0.005])
    holm, bh = R.adjust(p)
    # by hand: sorted 0.005*4, 0.01*3, 0.03*2, 0.04*1 -> 0.02, 0.03, 0.06, max(0.06, 0.04)
    assert np.allclose(holm, [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(holm, multipletests(p, method="holm")[1])
    assert np.allclose(bh, multipletests(p, method="fdr_bh")[1])


def test_null_p_values():
    assert R.p_upper([0.1, 0.2, 0.3, 0.4], 0.3) == pytest.approx(0.5)
    assert R.p_upper_plus_one([0.1, 0.2, 0.3], 0.5) == pytest.approx(1 / 4)


def test_rank_auc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 400)
    p = np.round(rng.random(400) * 0.5 + 0.3 * y, 2)   # rounding creates many ties
    assert R.rank_auc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert R.rank_auc(y, np.full(400, 0.7)) == 0.5


def test_block_indices_shape_and_range():
    idx = R.block_indices(50, 8, np.random.default_rng(3))
    assert len(idx) == 50 and idx.min() >= 0 and idx.max() < 50
