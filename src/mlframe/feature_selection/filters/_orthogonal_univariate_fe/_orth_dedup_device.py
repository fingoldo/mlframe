"""Device route of the source dedup's classify-and-correlate passes (``_orth_dedup._classify_dedup_columns`` and ``_dense_abs_corr``) for a block without NaN.

When the pairwise-correlation backend of the call resolves to cupy, the host pass cast every column, took the sampled rows, checked finiteness and spread one
column at a time, stacked and centred the dense block in double precision and only then uploaded it (0.8 s of idle card at the start of a 100000 x 1000 fit).
Here the columns come from the frame store, the sampled rows are gathered on the card, the finite counts, the spread and the centring (double-precision means)
are computed there, and one GEMM of the centred rows gives every |corr|: for a block without NaN the masked products of ``_pc_corr_cupy_arrays`` reduce to it.

A column with some NaN sends the call back to the host passes unchanged (the pairwise-complete route). A column whose double-precision spread is under
``_SPREAD_RECHECK`` has its constant check redone with the host recipe (the float32 ``std`` against 1e-12), so the classification is the host's.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional, Sequence

import numpy as np

from mlframe.utils.numeric_floors import SD_FLOOR

from .._fe_frame_ops import fe_column_is_numeric, fe_column_values
from .._fe_usability_signal import _crit_np_dtype

logger = logging.getLogger(__name__)

_SPREAD_RECHECK = 1e-6  # a column this flat has its constant check redone on the host in the host's precision


def _host_is_constant(X: Any, c: Any, sample_idx: Optional[np.ndarray]) -> bool:
    """The host pass's constant test of one fully finite column."""
    arr = np.asarray(fe_column_values(X, c), dtype=_crit_np_dtype())
    if sample_idx is not None:
        arr = arr[sample_idx]
    return bool(arr.std() <= SD_FLOOR)


def _device_block(X: Any, names: list, sample_idx: Optional[np.ndarray]) -> Any:
    """The ``(k, m)`` device block of the columns ``names`` on the sampled rows, in the dedup's dtype; ``None`` when the frame store does not take them."""
    import cupy as cp

    from .._fe_frame_device_store import frame_columns, frame_tags

    cols = frame_columns([fe_column_values(X, c) for c in names], _crit_np_dtype(), frame_tags(X, names))
    if cols is None:
        return None
    M = cp.stack(cols)
    if sample_idx is not None:
        M = M[:, cp.asarray(np.asarray(sample_idx, dtype=np.int64))]
    return cp.ascontiguousarray(M)


def dedup_classes_on_device(X: Any, cols: Sequence[Any], sample_idx: Optional[np.ndarray]) -> "tuple[list, list, np.ndarray] | None":
    """``(classes, dense_idx, |corr| of the dense block)`` of the host passes for a block without NaN, computed on the card; ``None`` when the route does not apply
    (no card, a column with some NaN, a frame the store does not take, the backend picking the host for this size) and the host passes run."""
    from ._orth_dedup import _resolve_pc_backend

    numeric = [i for i, c in enumerate(cols) if fe_column_is_numeric(X, c)]
    n_rows = len(X) if sample_idx is None else len(sample_idx)
    if len(numeric) < 2 or _resolve_pc_backend(len(numeric), len(numeric), n_rows) != "cupy":
        return None
    try:
        import cupy as cp

        names = [cols[i] for i in numeric]
        M = _device_block(X, names, sample_idx)
        if M is None:
            return None
        fin_h = cp.asnumpy(cp.isfinite(M).sum(axis=1))
        if bool(((fin_h > 0) & (fin_h < n_rows)).any()):
            return None  # a column with some NaN: the pairwise-complete host route
        live = np.flatnonzero(fin_h > 0)  # an all-NaN column passes through
        if live.size < len(numeric):
            M = cp.ascontiguousarray(M[cp.asarray(live)])
        # Intentional float64: the row means in double precision, as the host centring
        mean = M.mean(axis=1, dtype=cp.float64)
        Mc = _center_kernel(cp)(M, mean, np.int64(n_rows))
        del M
        G = Mc @ Mc.T
        del Mc
        sq = cp.asnumpy(cp.diag(G))
    except Exception as exc:  # cupy missing / driver error: the host passes run  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from .._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("source dedup on the device not used (%s: %s)", type(exc).__name__, exc)
        return None
    sd = np.sqrt(np.maximum(sq.astype(np.float64), 0.0) / max(1, n_rows))  # Intentional float64: the spread compared with the recheck floor
    classes = ["pass_through"] * len(cols)
    dense_g: list = []  # rows of G of the dense columns, in column order
    for g, r in enumerate(live):
        i = numeric[r]
        if not (sd[g] < _SPREAD_RECHECK and _host_is_constant(X, cols[i], sample_idx)):
            classes[i] = "dense"
            dense_g.append(g)
    dense_idx = list(range(len(dense_g)))
    if not dense_g:
        return classes, dense_idx, np.zeros((0, 0))
    sel = cp.asarray(np.asarray(dense_g, dtype=np.int64))
    Gd = G if len(dense_g) == G.shape[0] else G[sel][:, sel]
    norm = cp.sqrt(cp.diag(Gd))
    abs_corr = cp.asnumpy(cp.abs(Gd / cp.outer(norm, norm)))
    return classes, dense_idx, abs_corr


_CENTER: dict = {}
_CENTER_LOCK = threading.Lock()


def _center_kernel(cp: Any) -> Any:
    """``y = x - mean[row]`` of a C-contiguous ``(k, m)`` block, the subtraction in double precision and the result in the block's dtype."""
    with _CENTER_LOCK:
        kern = _CENTER.get("k")
        if kern is None:
            kern = _CENTER["k"] = cp.ElementwiseKernel(
                "T x, raw float64 mean, int64 m",  # Intentional float64: double-precision row means
                "T y",
                "y = (T)((double)x - mean[i / m])",
                "mlframe_orth_dedup_center_rows",
            )
    return kern


__all__ = ["dedup_classes_on_device"]
