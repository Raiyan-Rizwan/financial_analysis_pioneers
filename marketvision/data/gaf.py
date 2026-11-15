"""Gramian Angular Fields from series already scaled into [-1, 1].

    phi_i = arccos(x_i)
    GASF_ij = cos(phi_i + phi_j)        GADF_ij = sin(phi_i - phi_j)
    M_ij = (GASF_ij + GADF_ij) / 2 = cos(phi_i - pi/4) cos(phi_j + pi/4)     (lossless: GASF = M + M^T, GADF = M - M^T)

Optional piecewise aggregate approximation (PAA) shortens a window before encoding (Wang & Oates 2015), e.g. 48
days -> 24 points gives 24 x 24 images. Images are computed on demand rather than stored: a 2,200 x 14 x 48 x 48
float32 stack is 280 MB per encoding.
"""

import numpy as np


def paa(x, size):
    """Mean over `size` equal segments of the last axis (length must be divisible by size)."""
    n = x.shape[-1]
    assert n % size == 0, (n, size)
    return x.reshape(*x.shape[:-1], size, n // size).mean(-1)


def angles(x):
    return np.arccos(np.clip(x, -1, 1)).astype(np.float32)


def gasf(x):
    p = angles(x)
    return np.cos(p[..., :, None] + p[..., None, :]).astype(np.float32)


def gadf(x):
    p = angles(x)
    return np.sin(p[..., :, None] - p[..., None, :]).astype(np.float32)


def merged(x):
    p = angles(x)
    return (np.cos(p[..., :, None] - np.pi / 4) * np.cos(p[..., None, :] + np.pi / 4)).astype(np.float32)
