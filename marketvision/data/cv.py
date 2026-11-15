"""Leakage-safe splits for overlapping, time-ordered samples.

Every sample has a decision day t (the window's last day), a feature span [t - window + 1, t] and a label span
(t, t1]. Two kinds of leakage are removed:
  purge    a training sample whose label span overlaps a test sample's label span
  embargo  a training sample that comes right after a test block, whose feature window still contains test-period
           returns. The embargo is max(embargo_pct * n, window + horizon) samples, so a 48-day window can never
           see a test label.

walk_forward       expanding window, 6-month test blocks (what the experiments use)
cpcv               combinatorial purged cross-validation (Lopez de Prado 2018, ch. 12): N groups, k test groups per
                   split, C(N, k) splits that assemble into C(N-1, k-1) full backtest paths
"""

from itertools import combinations

import numpy as np
import pandas as pd


def _overlaps(t, t1, lo, hi):
    """Samples whose label span (t, t1] intersects the day range [lo, hi]."""
    return (t1 >= lo) & (t + 1 <= hi)


def walk_forward(dates, t, t1, cfg):
    """dates: decision dates (DatetimeIndex) of the samples; t, t1: day positions. Each fold:
    train | purge | val | purge | test. Validation is the last cfg.val_windows samples whose labels end before the
    test block starts; training samples' labels end before the first validation decision day."""
    dates = pd.DatetimeIndex(dates)
    t, t1 = np.asarray(t), np.asarray(t1)
    folds = []
    start = pd.Timestamp(cfg.first_test)
    while start <= dates[-1]:
        end = start + pd.DateOffset(months=cfg.fold_months)
        test = np.flatnonzero((dates >= start) & (dates < end))
        if len(test) == 0:
            break
        first_test_day = t[test[0]]
        before = np.flatnonzero(t1 < first_test_day + 1)  # label fully known by the test block's first decision
        before = before[before < test[0]]
        val = before[-cfg.val_windows:]
        train = np.flatnonzero((t1 < t[val[0]] + 1) & (np.arange(len(t)) < val[0]))
        folds.append(dict(name=f"{start:%Y-%m}", train=train, val=val, test=test))
        start = end
    return folds


def embargo_size(n, cfg):
    return max(int(np.ceil(cfg.embargo_pct * n)), cfg.window + cfg.horizon)


def cpcv(t, t1, cfg, n_groups=None, k=None):
    """Yields dict(train, test, test_groups). Groups are contiguous blocks of samples in time."""
    t, t1 = np.asarray(t), np.asarray(t1)
    n = len(t)
    N, k = n_groups or cfg.cpcv_groups, k or cfg.cpcv_test_groups
    bounds = np.linspace(0, n, N + 1).astype(int)
    groups = [np.arange(bounds[g], bounds[g + 1]) for g in range(N)]
    emb = embargo_size(n, cfg)
    for test_groups in combinations(range(N), k):
        test = np.concatenate([groups[g] for g in test_groups])
        keep = np.ones(n, bool)
        keep[test] = False
        for g in test_groups:
            idx = groups[g]
            lo, hi = t[idx[0]] + 1, t1[idx].max()  # label days covered by this test group
            keep &= ~_overlaps(t, t1, lo, hi)
            keep[idx[-1] + 1: idx[-1] + 1 + emb] = False
        yield dict(train=np.flatnonzero(keep), test=test, test_groups=test_groups)


def cpcv_paths(n_groups, k):
    """For each of the C(N-1, k-1) backtest paths, which split supplies each group's predictions.
    Returns a list of paths; each path is a list of (group, split_index)."""
    splits = list(combinations(range(n_groups), k))
    n_paths = len([s for s in splits if 0 in s])
    used = {g: 0 for g in range(n_groups)}
    paths = [[None] * n_groups for _ in range(n_paths)]
    for si, s in enumerate(splits):
        for g in s:
            paths[used[g]][g] = (g, si)
            used[g] += 1
    return paths
