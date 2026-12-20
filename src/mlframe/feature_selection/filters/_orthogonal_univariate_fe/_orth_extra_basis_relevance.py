"""Relevance ranking of the columns the adaptive and chirp Fourier detectors may scan under ``max_adaptive_cols``.

The score of a column is the between-bin variance of the centred target over 64 quantile bins; the block of columns is scored on the device when the swept verdict
says so (resident columns first), else on the edge-jobs pool. Split out of ``_orth_extra_basis_fe_generate`` (module size budget); that module re-exports the names.
"""

from __future__ import annotations

import logging

import numpy as np
from mlframe._finite import all_finite
import pandas as pd

from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from .._oom_retry import oom_resilient, reraise_oom

logger = logging.getLogger(__name__)

def _adaptive_cols_by_relevance(X, cols, y, max_adaptive_cols):
    """Columns allowed to run the expensive adaptive/chirp detector under ``max_adaptive_cols``: the top ones by a cheap shape-agnostic dependence score
    (between-bin variance of y over 64 quantile bins of the column, on at most 50k rows), not the first ones by position. None = no restriction."""
    if max_adaptive_cols is None or y is None or len(cols) <= int(max_adaptive_cols):
        return None
    n = len(y)
    rows = np.arange(n) if n <= 50_000 else np.random.default_rng(0).choice(n, 50_000, replace=False)
    yy = np.asarray(y, dtype=_crit_np_dtype())[rows]
    yy = yy - yy.mean()
    from .._edge_pool import map_on_edge_pool

    # the columns are independent (a sort of 50k rows each: 5 s for 1000 columns on one thread), so they are scored on the edge-jobs pool and folded in column order
    scored = _device_relevance_scores(X, cols, rows, yy)
    if scored is None:
        scored = map_on_edge_pool(lambda c: _relevance_score(X, c, rows, yy), list(cols))
    scores = {c: score for c, score in zip(cols, scored) if score is not None}
    ranked = sorted(scores, key=lambda c: -scores[c])
    return set(ranked[: int(max_adaptive_cols)])


def _device_relevance_scores(X, cols, rows, yy) -> "list | None":
    """The scores of ``cols`` in column order (``None`` for a column the host skips), computed together on the device when the swept verdict says so; ``None`` when the host scores them."""
    if np.dtype(_crit_np_dtype()) != np.float32:
        return None
    from ._relevance_rank_gpu import relevance_scores, use_device_relevance

    if not use_device_relevance(len(rows), len(cols)):
        return None
    from .._edge_pool import map_on_edge_pool

    resident = _resident_relevance_scores(X, cols, rows, yy)
    if resident is not None:
        return resident

    def gather(c):
        """The column on ``rows``, or ``None`` for an absent, non-numeric or non-finite column (the host skips these)."""
        if c not in X.columns or not pd.api.types.is_numeric_dtype(X[c]):
            return None
        x = np.asarray(X[c].to_numpy(), dtype=np.float32)[rows]
        return x if all_finite(x) else None

    xs = map_on_edge_pool(gather, list(cols))
    live = [i for i, x in enumerate(xs) if x is not None]
    got = relevance_scores([xs[i] for i in live], yy) if live else np.empty(0)
    if got is None:
        return None
    out: list = [None] * len(xs)
    for i, v in zip(live, got):
        out[i] = float(v)
    return out


@oom_resilient
def _resident_relevance_scores(X, cols, rows, yy) -> "list | None":
    """:func:`_device_relevance_scores` for a frame whose columns the device store holds (a tagged copy of the fit's subsample): the rows are cut and the finiteness is read on the device, so no column is
    gathered or tested on the host; ``None`` when the store does not hold them (the host gather runs)."""
    try:
        import cupy as cp

        from .._fe_frame_device_store import frame_columns, frame_tags
        from ._relevance_rank_gpu import relevance_scores_resident

        names = [c for c in cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
        tags = frame_tags(X, names)
        if tags is None or not names:
            return None
        from .._fe_frame_ops import fe_column_values

        stored = frame_columns([fe_column_values(X, c) for c in names], np.float32, tags)
        if stored is None:
            return None
        rows_d = cp.asarray(np.ascontiguousarray(rows, dtype=np.int64))
        from .._device_blocks import gather_rows

        cut = gather_rows(cp, stored, rows_d)
        got = relevance_scores_resident(list(cut), yy)
        if got is None:
            return None
        by_name = dict(zip(names, got))
        return [by_name.get(c) for c in cols]
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("resident relevance scoring failed (%s: %s); the columns are gathered on the host", type(exc).__name__, exc)
        return None


def _relevance_score(X, c, rows, yy) -> "float | None":
    """The dependence score of column ``c`` for :func:`_adaptive_cols_by_relevance` (between-bin variance of ``yy`` over 64 quantile bins of the column at ``rows``), ``None`` for a column that is
    absent, not numeric or not finite on the sample."""
    if c not in X.columns or not pd.api.types.is_numeric_dtype(X[c]):
        return None
    x = np.asarray(X[c].to_numpy(), dtype=_crit_np_dtype())[rows]
    if not all_finite(x):
        return None
    from ._orth_extra_basis_fe_helpers import cached_stable_argsort

    order = cached_stable_argsort(x)  # shared with the held-out smoothness gate, which sorts the same column
    rank = np.empty(len(x), dtype=np.int64)
    rank[order] = np.arange(len(x))  # the inverse permutation is the rank vector (what a second argsort would return), in O(n)
    bins = np.minimum(rank * 64 // len(x), 63)
    cnt = np.bincount(bins, minlength=64)
    sm = np.bincount(bins, weights=yy, minlength=64)
    return float(np.sum(np.where(cnt > 0, sm * sm / np.maximum(cnt, 1), 0.0)))
