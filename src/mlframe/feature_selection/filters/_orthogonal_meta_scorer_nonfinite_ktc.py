"""Kernel-tuning entry of the per-column loop of ``_dcor_proxy`` for columns with a missing value (pairwise-complete Spearman and Pearson of ``|x - mean(x)|`` against the target):
pandas host loop against the device twin, swept in every placement. The columns travel as an ``(n, C)`` matrix, so the key is the row count."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from ._ktc_entry import column_entry
from ._orthogonal_meta_scorer_nonfinite_twin_gpu import nonfinite_column_scores_dev as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [2_000, 20_000, 200_000]
_SWEEP_COLS = 8


@njit(cache=True, nogil=True)
def _avg_ranks(v):
    """Average ranks (ties share the mean of their positions), as pandas ``rank`` does."""
    n = v.shape[0]
    order = np.argsort(v, kind="mergesort")
    r = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and v[order[j + 1]] == v[order[i]]:
            j += 1
        m = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            r[order[t]] = m
        i = j + 1
    return r


@njit(cache=True, nogil=True)
def _pearson(a, b):
    """Pearson correlation, NaN for fewer than two rows or a constant side."""
    n = a.shape[0]
    if n < 2:
        return np.nan
    ma = 0.0
    mb = 0.0
    for i in range(n):
        ma += a[i]
        mb += b[i]
    ma /= n
    mb /= n
    saa = 0.0
    sbb = 0.0
    sab = 0.0
    for i in range(n):
        da = a[i] - ma
        db = b[i] - mb
        saa += da * da
        sbb += db * db
        sab += da * db
    if saa == 0.0 or sbb == 0.0:
        return np.nan
    return sab / np.sqrt(saa * sbb)


@njit(cache=True, nogil=True, parallel=True)
def _scores_njit(cols, y):
    """``(C, 2)`` ``[spearman(x, y), pearson(|x - mean(x)|, y)]`` per column on the rows where the column and y are finite (the mean over all finite values of the column), parallel over columns."""
    n, C = cols.shape
    out = np.full((C, 2), np.nan)
    for j in prange(C):
        mean = 0.0
        cnt = 0
        for i in range(n):
            if np.isfinite(cols[i, j]):
                mean += cols[i, j]
                cnt += 1
        if cnt == 0:
            continue
        mean /= cnt
        m = 0
        for i in range(n):
            if np.isfinite(cols[i, j]) and np.isfinite(y[i]):
                m += 1
        xs = np.empty(m)
        ys = np.empty(m)
        ax = np.empty(m)
        k = 0
        for i in range(n):
            if np.isfinite(cols[i, j]) and np.isfinite(y[i]):
                xs[k] = cols[i, j]
                ys[k] = y[i]
                ax[k] = abs(cols[i, j] - mean)
                k += 1
        out[j, 0] = _pearson(_avg_ranks(xs), _avg_ranks(ys))
        out[j, 1] = _pearson(ax, ys)
    return out


def _host(cols: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``(C, 2)`` signed scores of the ``(n, C)`` columns by the parallel njit loop."""
    f = np.float64  # Intentional float64: correlation sums run in double precision
    return _scores_njit(np.ascontiguousarray(cols, dtype=f), np.ascontiguousarray(y, dtype=f).ravel())  # type: ignore[no-any-return]


def _dev(cols, y):
    """The device scores of the ``(n, C)`` columns (the twin takes a list of columns)."""
    import cupy as cp

    m = cp.asarray(cols)
    return _dev_fn([m[:, j] for j in range(m.shape[1])], y)


def _sweep_inputs(dims: dict) -> tuple:
    """``_SWEEP_COLS`` columns with about 2% missing values and a target (fixed seed)."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    y = rng.standard_normal(n)
    cols = rng.standard_normal((n, _SWEEP_COLS)) + 0.3 * y[:, None] ** 2
    cols[rng.random((n, _SWEEP_COLS)) < 0.02] = np.nan
    return cols, y


_SPEC, _auto = column_entry(__name__, "nonfinite_column_scores_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-9, atol=1e-9, salt=2)


def nonfinite_column_scores_auto(cols: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``(C, 2)`` signed scores of the ``(n, C)`` columns on the side the cache picks for ``n``."""
    return np.asarray(_auto(cols, y), dtype=np.float64)  # Intentional float64: statistic output


__all__ = ["_SPEC", "_SWEEP_ROWS", "nonfinite_column_scores_auto"]
