"""The ``bounded?`` verdict of the trig auto-application in one compiled pass per column, and for every column of a single-block frame in one parallel pass.

A column is bounded when it has at least 8 finite values, a positive standard deviation, a finite range of at most 100 and a range of at most 5 standard deviations. The numpy
form (cast, finite mask, gather, max, min, std: six passes and two temporaries per column, under the GIL) took 0.39 s for 1000 columns of 100000 rows, a whole raw pool per greedy
stage; the parallel pass over a single-block frame takes 0.06 s.
The moments are accumulated in double precision (the numpy form summed in the column's own dtype), so a verdict can differ from it only for a ratio within rounding of a bound.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numba import njit, prange

#: the fewest finite values of a column the verdict reads as bounded
MIN_FINITE = 8
#: the widest finite range of a bounded column (an angle in degrees, read as radians, is not one)
MAX_RANGE = 100.0
#: the widest range of a bounded column in standard deviations (uniform 3.46, a bimodal mixture about 4, a normal sample with an outlier about 6)
MAX_RANGE_IN_SD = 5.0


@njit(nogil=True, cache=True)
def _bounded_of(a: np.ndarray, min_finite: int, max_range: float, max_range_in_sd: float) -> bool:  # pragma: no cover - numba-compiled
    """The verdict of one column: two passes (count, sum and range; then the squared deviations about the mean)."""
    n = 0
    s = 0.0
    lo = np.inf
    hi = -np.inf
    for i in range(a.shape[0]):
        v = float(a[i])
        if np.isfinite(v):
            n += 1
            s += v
            if v < lo:
                lo = v
            if v > hi:
                hi = v
    if n < min_finite:
        return False
    mean = s / n
    ss = 0.0
    for i in range(a.shape[0]):
        v = float(a[i])
        if np.isfinite(v):
            d = v - mean
            ss += d * d
    sd = np.sqrt(ss / n)
    rng = hi - lo
    if sd <= 0.0 or not np.isfinite(rng) or rng > max_range:
        return False
    return bool(rng / sd <= max_range_in_sd)


@njit(nogil=True, cache=True, parallel=True)
def _bounded_columns_njit(M: np.ndarray, cols: np.ndarray, min_finite: int, max_range: float, max_range_in_sd: float, out: np.ndarray) -> None:  # pragma: no cover - numba-compiled
    """``out[k]`` = the verdict of column ``cols[k]`` of ``M``, the columns in parallel."""
    for k in prange(cols.shape[0]):
        out[k] = _bounded_of(M[:, cols[k]], min_finite, max_range, max_range_in_sd)


def is_bounded_values(x: Any, dtype: Any) -> bool:
    """The verdict of one column, its values cast to ``dtype`` first (the dtype the candidates are scored in)."""
    a = np.asarray(x, dtype=dtype)
    if a.ndim != 1:
        a = a.reshape(-1)
    return bool(_bounded_of(a, MIN_FINITE, MAX_RANGE, MAX_RANGE_IN_SD))


def bounded_columns(X: Any, cols: Sequence[Any], dtype: Any) -> "list[bool]":
    """The verdict of each column ``cols`` of the pandas frame ``X``: one parallel pass over the matrix of a single-block frame of ``dtype``, else one compiled pass per column."""
    cols = list(cols)
    if not cols:
        return []
    from ._mrmr_fingerprints import _single_block_matrix

    M = _single_block_matrix(X)
    if M is not None and M.dtype == np.dtype(dtype):
        pos = X.columns.get_indexer(cols)
        if (pos >= 0).all():
            from mlframe._numba_parallel_guard import parallel_kernel_entry

            out = np.zeros(len(cols), dtype=np.bool_)
            with parallel_kernel_entry():
                _bounded_columns_njit(M, pos.astype(np.int64), MIN_FINITE, MAX_RANGE, MAX_RANGE_IN_SD, out)
            return [bool(v) for v in out.tolist()]
    return [is_bounded_values(X[c].to_numpy(), dtype) for c in cols]
