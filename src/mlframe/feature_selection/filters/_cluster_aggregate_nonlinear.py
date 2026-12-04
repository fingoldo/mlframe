"""Host row reducers of the non-linear cluster aggregators (row median, signed max-abs, signed l2 sum) as one parallel numba kernel over the rows."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from mlframe._numba_parallel_guard import parallel_kernel_entry

NONLINEAR_CODES = {"median": 0, "median_z": 0, "signed_max_abs": 1, "signed_l2_sum": 2}


@njit(cache=True, nogil=True)
def _row_median(z, i):
    """Median of row ``i``; NaN when the row holds a NaN or is empty."""
    k = z.shape[1]
    if k == 0:
        return np.nan
    buf = np.empty(k, dtype=z.dtype)
    for j in range(k):
        v = z[i, j]
        if v != v:
            return np.nan
        buf[j] = v
    buf.sort()
    h = k // 2
    if k % 2 == 1:
        return buf[h]
    return (buf[h - 1] + buf[h]) / 2.0


@njit(cache=True, nogil=True)
def _row_signed_max_abs(z, i):
    """``sign(z_j*) * |z_j*|`` for the first arg-max of ``|z_j|`` in row ``i`` (a NaN wins, zero counts as positive)."""
    best = -1.0
    idx = 0
    for j in range(z.shape[1]):
        a = abs(z[i, j])
        if a != a:
            idx = j
            break
        if a > best:
            best = a
            idx = j
    v = z[i, idx] if z.shape[1] > 0 else np.nan
    if v != v:
        return np.nan
    return abs(v) if v >= 0.0 else -abs(v)


@njit(cache=True, nogil=True)
def _row_signed_l2_sum(z, i):
    """``sum_j sign(z_j) * z_j**2`` over row ``i``."""
    acc = 0.0
    for j in range(z.shape[1]):
        v = z[i, j]
        if v != v:
            return np.nan
        acc += v * v if v > 0.0 else -(v * v)
    return acc


@njit(cache=True, nogil=True, parallel=True)
def _nonlinear_rows_njit(z, code):
    """Reduce every row of ``z`` with the aggregator ``code`` (0 median, 1 signed max-abs, 2 signed l2 sum)."""
    out = np.empty(z.shape[0], dtype=z.dtype)
    for i in prange(z.shape[0]):
        if code == 0:
            out[i] = _row_median(z, i)
        elif code == 1:
            out[i] = _row_signed_max_abs(z, i)
        else:
            out[i] = _row_signed_l2_sum(z, i)
    return out


def apply_method_nonlinear_host(Z: np.ndarray, method: str) -> np.ndarray:
    """Row-reduce ``Z`` with the non-linear aggregator ``method`` (median, median_z, signed_max_abs, signed_l2_sum) on the host."""
    if method not in NONLINEAR_CODES:
        raise ValueError(f"unknown non-linear cluster-aggregate method {method!r}")
    z = np.asarray(Z)
    if z.dtype.kind != "f":
        z = z.astype(np.float64)  # Intentional float64: integer input is reduced at double precision, as the numpy reducers do
    with parallel_kernel_entry():
        return _nonlinear_rows_njit(z, NONLINEAR_CODES[method])  # type: ignore[no-any-return]


__all__ = ["NONLINEAR_CODES", "apply_method_nonlinear_host"]
