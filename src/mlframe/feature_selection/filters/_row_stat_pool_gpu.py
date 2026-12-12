"""Device form of the pool ranking of ``_row_stat_fe._pool_columns``: the finite and distinct-value screens, the median fill, the distance from the median and the plug-in MI of both, for every
column at once.

The host form runs, per column, a gather of the sampled rows, ``isfinite``, a distinct-count early exit, two ``np.median`` partitions and two list passes, then uploads the columns again for the MI:
3.5 s for 1000 columns of 20000 rows inside ``fit_transfers.py 100000 1000``, on the main thread with the card idle. Here the sampled rows of the columns go up once as a ``(columns, rows)`` block; one
row sort gives the finite count, the number of distinct finite values and the median, a second sort of the filled block's distances gives the second median, and the codes and MI of the even rows
come from ``_gain_stats_codes_gpu`` without leaving the card.

The medians are the numpy ones: the middle element, or ``(a + b) * 0.5`` of the two middle elements in the column's dtype (``np.median`` takes the mean of the same pair in that dtype, and halving is
exact), so the filled values and the distances are the host's bit for bit.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["pool_scores_device"]

_BLOCK_COLUMNS = 256


def _sorted_median(cp: Any, s: Any, cnt: Any) -> Any:
    """Median of the first ``cnt[i]`` entries of each sorted row of ``s`` (the numpy median: the middle entry, or the halved sum of the two middle entries in the row dtype)."""
    rows = cp.arange(s.shape[0])
    lo = cp.maximum((cnt - 1) // 2, 0)
    hi = cp.maximum(cnt // 2, 0)
    a = s[rows, lo]
    b = s[rows, hi]
    return cp.where(lo == hi, a, (a + b) * s.dtype.type(0.5))


def pool_scores_device(X: Any, cols: Sequence[str], rows: np.ndarray, codes: np.ndarray, ky: int, *, min_rows: int, few_cap: int, n_bins: int, dtype: Any) -> "Optional[tuple]":
    """``(kept, mi_value, mi_spread)`` as ``_pool_columns`` computes them before its ranking: the columns with at least ``min_rows`` finite sampled values and more than ``few_cap`` distinct ones, and the
    even-row plug-in MI of each kept column (median-filled) and of its distance from its median. ``None`` when the device cannot take the call (no cupy, a fault), so the host form runs.
    """
    try:
        import cupy as cp

        from ._cuda_probe import cuda_ok
        from ._gain_stats_codes_gpu import _codes_of_block, _plugin_mi_of_device_codes

        if not cuda_ok(cp) or not len(cols):
            return None
        k, n = len(cols), len(rows)
        host = np.empty((k, n), dtype=dtype)
        for j, c in enumerate(cols):
            host[j] = np.asarray(X[c].to_numpy(), dtype=dtype)[rows]
        from ._device_blocks import run_column_blocks
        from ._device_sort_safe import device_sort
        from ._fe_gpu_vram import pool_column_block

        y_even = cp.asarray(np.asarray(codes[::2], dtype=np.int64))  # the even rows: the pool is ranked on them only
        kept: list = []
        mi_value: list = []
        mi_spread: list = []

        def block_work(lo: int, hi: int) -> None:
            """Screens, fills and scores the columns ``lo:hi``; appends only once the whole block succeeded, so a block retried at half width after running out of memory is not counted twice."""
            x = cp.asarray(host[lo:hi])
            finite = cp.isfinite(x)
            cnt = finite.sum(axis=1)
            s = device_sort(cp.where(finite, x, cp.inf), axis=1)  # the finite values first, in order; non-finite entries after them
            step = (s[:, 1:] != s[:, :-1]) & (cp.arange(1, n)[None, :] < cnt[:, None])
            distinct = cp.where(cnt > 0, 1 + step.sum(axis=1), 0)
            del step
            ok_h = cp.asnumpy((cnt >= int(min_rows)) & (distinct > int(few_cap)))
            if not ok_h.any():
                return
            sel = cp.asarray(np.flatnonzero(ok_h))
            med = _sorted_median(cp, s[sel], cnt[sel])
            del s
            filled = cp.where(finite[sel], x[sel], med[:, None])
            del x, finite
            dist = cp.abs(filled - _sorted_median(cp, device_sort(filled, axis=1), cp.full(int(sel.shape[0]), n, dtype=cnt.dtype))[:, None])
            scores = []
            for block in (filled, dist):
                q = _codes_of_block(cp, cp.ascontiguousarray(block[:, ::2]), [int(n_bins)], on_device=True)[0]
                scores.append(cp.asnumpy(_plugin_mi_of_device_codes(cp, q, int(n_bins), y_even, int(ky))))
            mi_value.append(scores[0])
            mi_spread.append(scores[1])
            kept.extend(cols[lo + int(j)] for j in np.flatnonzero(ok_h))

        # the block, its sorted copy (with the sort's int64 index), the filled values, the distances and their sort, and the byte codes: about 48 bytes a cell in the row dtype of 4 bytes
        width = min(_BLOCK_COLUMNS, pool_column_block(cp, n, bytes_per_column_row=12 * int(np.dtype(dtype).itemsize), min_block=1, fallback=16, what="row-stat pool ranking", slack=4.0))
        run_column_blocks(cp, k, width, block_work)
        if not kept:
            return [], np.empty(0), np.empty(0)
        return kept, np.concatenate(mi_value), np.concatenate(mi_spread)
    except Exception as exc:  # no device / a fault: the host form ranks the pool
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.warning("row-stat pool: device ranking failed (%s: %s); host form", type(exc).__name__, exc)
        return None
