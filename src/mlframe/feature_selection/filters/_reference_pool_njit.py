"""Compiled permutation nulls of the reference and conditioner pools (``_ordinal_pattern_fe.significant_reference_pool`` / ``significant_conditioner_pool``).

Both pools test plug-in MI on 10-bin codes against a maximum-over-columns permutation null of 199 shuffles. The NumPy form built, per shuffle, one ``bincount`` over a
code array of every (row, column) or (row, pair) cell: for the conditioner pool an ``(m, |sig|, |rest|)`` int64 joint-code array a shuffle (4.5 s at 20000 rows, 3 x 22
pairs; the NumPy form at 100000 x 25: 4.53 s, compiled 0.64 s, the same columns kept). Here each shuffle is one parallel iteration that fills a small count table per column or pair and reads the MI off it; the shuffles are the caller's, drawn from
the same generator in the same order, so the null is the same data. The MI is the plug-in formula the NumPy form used (cells over ``m``, ``p log(p / (px py))``).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit(cache=True, nogil=True)
def _mi_of_counts(cnt: np.ndarray, m: int) -> float:
    """Plug-in MI (nats) of the ``(n_x, n_y)`` count table ``cnt`` of ``m`` rows."""
    n_x, n_y = cnt.shape
    px = np.zeros(n_x)
    py = np.zeros(n_y)
    for a in range(n_x):
        for b in range(n_y):
            px[a] += cnt[a, b]
            py[b] += cnt[a, b]
    total = 0.0
    for a in range(n_x):
        if px[a] == 0.0:
            continue
        for b in range(n_y):
            c = cnt[a, b]
            if c > 0.0:
                p = c / m
                total += p * math.log(p / ((px[a] / m) * (py[b] / m)))
    return total


@njit(cache=True, nogil=True)
def _column_mis(codes: np.ndarray, y: np.ndarray, perm: np.ndarray, n_codes: int, n_y: int, out: np.ndarray) -> None:
    """``out[j] = I(codes[:, j]; y[perm])`` for every column ``j``."""
    m, p = codes.shape
    cnt = np.zeros((n_codes, n_y))
    for j in range(p):
        cnt[:, :] = 0.0
        for i in range(m):
            cnt[codes[i, j], y[perm[i]]] += 1.0
        out[j] = _mi_of_counts(cnt, m)


@njit(cache=True, parallel=True, nogil=True)
def column_mi_null_max(codes: np.ndarray, y: np.ndarray, perms: np.ndarray, n_codes: int, n_y: int) -> np.ndarray:
    """``max_j I(codes[:, j]; y[perms[b]])`` for every shuffle ``b``, the shuffles in parallel."""
    B = perms.shape[0]
    p = codes.shape[1]
    out = np.empty(B)
    for b in prange(B):
        mis = np.empty(p)
        _column_mis(codes, y, perms[b], n_codes, n_y, mis)
        out[b] = mis.max()
    return out


def column_mis(codes: np.ndarray, y: np.ndarray, n_codes: int, n_y: int) -> np.ndarray:
    """``I(codes[:, j]; y)`` for every column, with the arithmetic of the null."""
    out = np.empty(codes.shape[1])
    _column_mis(codes, y, np.arange(codes.shape[0], dtype=np.int64), n_codes, n_y, out)
    return out


@njit(cache=True, nogil=True)
def _pair_gains(s_codes: np.ndarray, c_codes: np.ndarray, y: np.ndarray, perm: np.ndarray, base: np.ndarray, n_codes: int, n_y: int, out: np.ndarray) -> None:
    """``out[si, ci] = I(y; s, c[perm]) - base[si]`` for every pair of a column of ``s_codes`` and a column of ``c_codes`` (the rows of c moved by ``perm``)."""
    m = s_codes.shape[0]
    cnt = np.zeros((n_codes * n_codes, n_y))
    for si in range(s_codes.shape[1]):
        for ci in range(c_codes.shape[1]):
            cnt[:, :] = 0.0
            for i in range(m):
                cnt[s_codes[i, si] * n_codes + c_codes[perm[i], ci], y[i]] += 1.0
            out[si, ci] = _mi_of_counts(cnt, m) - base[si]


@njit(cache=True, parallel=True, nogil=True)
def pair_gain_null_max(s_codes: np.ndarray, c_codes: np.ndarray, y: np.ndarray, perms: np.ndarray, base: np.ndarray, n_codes: int, n_y: int) -> np.ndarray:
    """``max over pairs of I(y; s, c[perms[b]]) - base[s]`` for every shuffle ``b``, the shuffles in parallel."""
    B = perms.shape[0]
    out = np.empty(B)
    for b in prange(B):
        g = np.empty((s_codes.shape[1], c_codes.shape[1]))
        _pair_gains(s_codes, c_codes, y, perms[b], base, n_codes, n_y, g)
        out[b] = g.max()
    return out


def pair_gains(s_codes: np.ndarray, c_codes: np.ndarray, y: np.ndarray, base: np.ndarray, n_codes: int, n_y: int) -> np.ndarray:
    """``I(y; s, c) - base[s]`` for every (s, c) pair, ``(s columns, c columns)``, with the arithmetic of the null."""
    out = np.empty((s_codes.shape[1], c_codes.shape[1]))
    _pair_gains(s_codes, c_codes, y, np.arange(s_codes.shape[0], dtype=np.int64), base, n_codes, n_y, out)
    return out


__all__ = ["column_mi_null_max", "column_mis", "pair_gain_null_max", "pair_gains"]
