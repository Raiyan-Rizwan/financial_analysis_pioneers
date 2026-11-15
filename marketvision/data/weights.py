"""Sample weights for overlapping labels (Lopez de Prado 2018, ch. 4).

Daily windows with 5-day labels overlap, so the same future returns are counted in several labels. Each label i
spans the return days (t_i, t1_i]. With c_d the number of labels spanning day d, label i's average uniqueness is

    u_i = mean over d in (t_i, t1_i] of 1 / c_d

Training with weights proportional to u_i stops a model from over-counting crowded stretches. Weights are computed
within whatever set of samples is being trained on, so they never depend on test data.
"""

import numpy as np


def average_uniqueness(t0, t1, n_days=None):
    """t0, t1: integer day positions (label covers days t0+1 .. t1). Returns u_i in (0, 1]."""
    t0, t1 = np.asarray(t0), np.asarray(t1)
    n_days = n_days or int(t1.max()) + 2
    conc = np.zeros(n_days + 1)
    np.add.at(conc, t0 + 1, 1)
    np.add.at(conc, t1 + 1, -1)
    conc = np.cumsum(conc)[:n_days]  # conc[d] = labels spanning day d
    inv = np.where(conc > 0, 1.0 / np.maximum(conc, 1), 0.0)
    csum = np.concatenate([[0.0], np.cumsum(inv)])
    return (csum[t1 + 1] - csum[t0 + 1]) / (t1 - t0)


def training_weights(t0, t1, idx):
    """Uniqueness weights for the samples `idx`, computed among those samples only, normalised to mean 1."""
    u = average_uniqueness(np.asarray(t0)[idx], np.asarray(t1)[idx])
    return u / u.mean()
