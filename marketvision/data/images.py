"""Other time-series-to-image encodings, alongside the GAF in gaf.py. All take windows already scaled to (-1, 1),
shape (..., T), and return (..., T, T) float32 images.

Markov Transition Field (Wang & Oates 2015)
    Each value x_t is assigned a quantile bin q_t in {0..Q-1}. Within the window, W[a, b] = P(q_{t+1} = b | q_t = a)
    is estimated from the window's own consecutive steps. The image is MTF_ij = W[q_i, q_j]: how likely the state at
    time i is to be followed by the state at time j. Values lie in [0, 1].
    Bin edges are FIXED across windows (quantiles of all scaled values before the first test period), so a bin means
    the same magnitude in every window and no test data sets them.

Recurrence plot, unthresholded (Eckmann et al. 1987)
    RP_ij = 1 - |x_i - x_j|, in [-1, 1]: 1 where the series revisits the same value, lower the further apart the
    values are. Unthresholded so no information is lost to a cut-off.
"""

import numpy as np


def mtf_edges(train_values, n_bins=8):
    """Interior bin edges from the (pre-test) scaled values."""
    v = np.asarray(train_values).ravel()
    v = v[np.isfinite(v)]
    return np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1])


def mtf(x, edges, batch=4096):
    """x: (..., T). Returns (..., T, T) Markov transition field."""
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    q_n = len(edges) + 1
    out = np.empty((len(flat), shape[-1], shape[-1]), dtype=np.float32)
    eye = np.eye(q_n, dtype=np.float32)
    for s in range(0, len(flat), batch):
        q = np.digitize(flat[s:s + batch], edges)          # (B, T) bin index
        o = eye[q]                                         # (B, T, Q) one-hot
        counts = np.einsum("bta,btc->bac", o[:, :-1], o[:, 1:])  # transitions a -> c
        rows = counts.sum(-1, keepdims=True)
        w = np.divide(counts, rows, out=np.zeros_like(counts), where=rows > 0)
        out[s:s + batch] = np.einsum("bia,bac,bjc->bij", o, w, o)
    return out.reshape(*shape, shape[-1])


def recurrence(x):
    return (1.0 - np.abs(x[..., :, None] - x[..., None, :])).astype(np.float32)
