"""Device twin of the dense |Pearson| matrix of ``_orth_scoring_memo.cached_dense_finite_corr_matrix`` (the column universe of the cluster-basis and diff-basis families).

The host build casts every column, fills its non-finite values with the mean of its finite ones, drops the columns without a finite value or without spread and
runs ``np.corrcoef`` in double over all of them: 1.6 s of host BLAS at 100000 x 1000 while the card waits. Here the columns come from the frame store's device copy, the
fill and the unit columns are made on the card (moments in double) and one single-precision GEMM gives every pair.

Exactness: the callers compare the matrix with a correlation threshold and with ``1 - 1e-12`` (the literal-duplicate guard) and rank cluster members by their mean
|corr|, all of which need double precision. Every column that has a single-precision |corr| within ``_MARGIN`` of the caller's threshold is collected, and the block
of those columns is recomputed with the host recipe itself (the same fill and ``np.corrcoef`` on those columns only). A pair outside that block is below the
threshold by at least ``_MARGIN`` in single precision, far beyond its rounding (about 1e-6 for 100000 rows), so it is below it in double as well. Every value a caller
reads is therefore the host's.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from mlframe.utils.numeric_floors import SD_FLOOR

logger = logging.getLogger(__name__)

_MARGIN = 1e-3  # single-precision |corr| this close to the threshold is recomputed in double
_MAX_EXACT_SHARE = 0.5  # past this share of the columns in the exact block the host build is cheaper than the device pass plus the block


def host_filled(X: Any, c: Any, dtype: Any) -> "np.ndarray | None":
    """The host recipe for one column: cast to ``dtype``, non-finite values set to the mean of the finite ones; ``None`` for a column without a finite value or
    without spread (those are dropped)."""
    from ._fe_frame_ops import fe_column_values

    arr = np.asarray(fe_column_values(X, c), dtype=dtype)
    finite = np.isfinite(arr)
    if not finite.any():
        return None
    if not finite.all():
        arr = np.where(finite, arr, float(np.nanmean(arr[finite])))
    if float(arr.std()) <= SD_FLOOR:
        return None
    return arr


def _device_unit_corr(X: Any, cols: Sequence[Any]) -> "tuple[np.ndarray, np.ndarray] | None":
    """``(single-precision |corr| of the kept columns, kept mask over cols)`` from the frame store's device copy; ``None`` when the store does not hold the frame."""
    import cupy as cp

    from ._fe_frame_device_store import frame_matrix
    from ._mrmr_degenerate import _gram_of_finite_device_matrix

    n = len(X)
    M = frame_matrix(X, list(cols), np.float32)
    if M is None:
        return None
    M = cp.ascontiguousarray(M)
    fin = cp.isfinite(M)
    cnt = fin.sum(axis=0)
    bad = cp.flatnonzero(cnt < n)
    if int(bad.size):
        sub, f = M[:, bad], fin[:, bad]
        # Intentional float64: the fill is the mean of the finite values, summed in double
        fill = cp.where(f, sub, 0.0).sum(axis=0, dtype=cp.float64) / cp.maximum(cnt[bad], 1)
        M[:, bad] = cp.where(f, sub, fill.astype(cp.float32)[None, :])
        del sub, f
    del fin
    from ._column_moments_fused_gpu import column_moments

    _mean, sd, _mn, _mx = column_moments(cp, M)
    keep = (cnt > 0) & (sd > SD_FLOOR)
    keep_h = cp.asnumpy(keep)
    if int(keep_h.sum()) < 2:
        return np.zeros((0, 0)), keep_h
    if not keep_h.all():
        M = cp.ascontiguousarray(M[:, cp.asarray(np.flatnonzero(keep_h))])
    corr, _good = _gram_of_finite_device_matrix(cp, M, n)
    del M
    return np.abs(corr), keep_h


def dense_abs_corr_device(X: Any, cols: Sequence[Any], dtype: Any, exact_above: float) -> "tuple[list, np.ndarray] | None":
    """``(dense names, |corr|)`` equal to the host build for every value at or above ``exact_above`` and in the block of the columns that have one, or ``None`` when
    the device does not apply (no card, a double-precision request, the kernel-tuning cache picking the host for the product, the frame store declining, or an
    exact block too large to pay off)."""
    if np.dtype(dtype) != np.float32 or len(cols) < 2:
        return None
    from ._gram_ktc import use_device_gram

    if not use_device_gram(len(cols), len(X), np.float32):
        return None
    try:
        got = _device_unit_corr(X, cols)
    except Exception as exc:  # cupy missing / driver error / OOM: the host build runs  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("dense |corr| on the device not used (%s: %s)", type(exc).__name__, exc)
        return None
    if got is None:
        return None
    corr, keep = got
    if any(host_filled(X, c, dtype) is not None for c, k in zip(cols, keep) if not k):
        return None  # the host keeps a column the device drops (a float32 spread at the 1e-12 edge): the host decides the whole matrix
    names = [c for c, k in zip(cols, keep) if k]
    p = len(names)
    if p < 2:
        return names, np.zeros((0, 0), dtype=np.float64)  # Intentional float64: the host build's matrix dtype
    out = corr.astype(np.float64)  # Intentional float64: the host build's matrix dtype
    np.fill_diagonal(out, 0.0)
    near = np.flatnonzero((out >= float(exact_above) - _MARGIN).any(axis=0))
    if near.size > _MAX_EXACT_SHARE * p:
        return None
    if near.size:
        filled = [host_filled(X, names[i], dtype) for i in near]
        arrays = [a for a in filled if a is not None]
        if len(arrays) < len(filled):
            return None  # the device keeps a column the host drops: the host decides the whole matrix
        out[np.ix_(near, near)] = np.abs(np.corrcoef(np.vstack(arrays)))
    np.fill_diagonal(out, 1.0)
    return names, out


__all__ = ["dense_abs_corr_device", "host_filled"]
