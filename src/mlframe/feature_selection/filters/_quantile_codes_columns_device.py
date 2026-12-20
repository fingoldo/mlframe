"""Device twin of ``_orthogonal_triplet_fe._quantile_codes`` for many columns of a frame at once.

The host coder sorts each column (100000 float32 values: about 6 ms, 1000 columns per triplet scoring pass of a 100000 x 1000 fit). The codes need only a few order
statistics per column (the two neighbours of each interior quantile), so here the columns come from the frame store, the order statistics of every column are taken
in one radix-select pass (``_quantile_codes_gpu._order_statistics_f32``), the edges are formed on the host by the host's own interpolation
(``_sorted_linear_quantiles`` over the selected values, so they are the host's bit for bit), and one launch counts the edges at or below each value.

A column with a non-finite value, or a frame the store does not hold, is coded by the host function; a column with at most ``nbins`` distinct values takes the host's
exact-level rule (its rank among the levels), the levels found by the early-exit host scan. The codes equal the host's.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class _RankedValues:
    """The order statistics a quantile reads, indexed by rank, standing in for the sorted column in ``_sorted_linear_quantiles`` (it reads ``size`` and the two ranks around each quantile).

    Built from ``n``, the column length, and ``by_rank``, the selected values by rank."""

    __slots__ = ("_by_rank", "size")

    def __init__(self, n: int, by_rank: dict) -> None:
        self.size = n
        self._by_rank = by_rank

    def __getitem__(self, rank: int) -> Any:
        """The value of rank ``rank``."""
        return self._by_rank[rank]


def _quantile_ranks(n: int, qs: Sequence[float]) -> np.ndarray:
    """The distinct ranks ``_sorted_linear_quantiles`` reads for the quantiles ``qs`` of ``n`` sorted values."""
    want: set[int] = set()
    for q in qs:
        lo = int(np.floor(q * (n - 1)))
        want.update((lo, min(lo + 1, n - 1)))
    return np.asarray(sorted(want), dtype=np.int64)


_COUNT: dict = {}
_COUNT_LOCK = threading.Lock()


def _count_kernel(cp: Any) -> Any:
    """``code = number of thresholds of the value's column below it (mode 0) or at or below it (mode 1)``; the table rows are padded with +inf."""
    with _COUNT_LOCK:
        kern = _COUNT.get("k")
        if kern is None:
            kern = _COUNT["k"] = cp.ElementwiseKernel(
                "float32 v, raw float64 table, raw int8 mode, int64 n, int32 w",  # Intentional float64: the host compares the values with double-precision edges
                "int8 code",
                """
                const long long j = i / n;
                const double x = (double)v;
                const double* t = &table[j * w];
                int c = 0;
                if (mode[j]) { for (int b = 0; b < w; ++b) c += (t[b] <= x); }
                else { for (int b = 0; b < w; ++b) c += (t[b] < x); }
                code = (signed char)c;
                """,
                "mlframe_quantile_codes_count",
            )
    return kern


def quantile_codes_columns(X: Any, names: Sequence[Any], nbins: int) -> "dict | None":
    """``{name: _quantile_codes(X[name] in the criterion dtype, nbins)}`` for the columns ``names`` of the pandas frame ``X``, computed on the device; ``None`` when the
    device does not apply (the criterion dtype is not float32, the measured crossover picks the host, no card, the frame store declines) and the caller codes on the host.
    """
    from ._fe_usability_signal import _crit_np_dtype
    from ._quantile_codes_gpu import _device_wanted

    names = list(names)
    if not names or int(nbins) > 127 or np.dtype(_crit_np_dtype()) != np.float32:
        return None
    n = len(X)
    if n < 2 or not _device_wanted(np.float32, n * len(names), host_consumer=True):
        return None
    try:
        return _codes_on_device(X, names, int(nbins), n)
    except Exception as exc:  # cupy missing / driver error: the host coder runs  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("quantile codes on the device not used (%s: %s)", type(exc).__name__, exc)
        return None


def _uploaded_rows(cp: Any, X: Any, names: list, n: int) -> Any:
    """The ``(len(names), n)`` single-precision rows of the columns ``names`` uploaded from the host, or ``None`` when the card has no room for them and their codes.

    The frame store serves a frame only when the whole frame fits its budget: a block of 1100 columns of a 10000-column frame was declined, so the triplet
    family coded every column on the host (a sort per column on the edge pool, 2.8% of the GPU-idle samples of the 100000 x 10000 fit)."""
    from ._fast_host_ops import rows_of_columns
    from ._fe_frame_ops import fe_column_values
    from ._fe_gpu_vram import fe_gpu_has_vram_cushion

    if not fe_gpu_has_vram_cushion(len(names) * int(n) * (4 + 8 + 1), sizing=True):  # the rows, the int64 codes and their byte copy
        return None
    # cast in the tiled transpose: no strided float32 copy of each column
    host = rows_of_columns([np.asarray(fe_column_values(X, c)) for c in names], dtype=np.float32)
    return cp.asarray(host)


def _codes_on_device(X: Any, names: list, nbins: int, n: int) -> "dict | None":
    """The body of :func:`quantile_codes_columns` once the device is chosen."""
    import cupy as cp

    from ._fe_frame_device_store import frame_matrix
    from ._fe_frame_ops import fe_column_values
    from ._grouped_quantile_ranks import _sorted_linear_quantiles
    from ._numba_utils_cross_module import _few_distinct_levels
    from ._orthogonal_triplet_fe import _quantile_codes
    from ._quantile_codes_gpu import _RADIX_MAX_RANKS, _order_statistics_f32

    M = frame_matrix(X, names, np.float32, rows=True)
    if M is None:
        M = _uploaded_rows(cp, X, names, n)
    if M is None:
        return None
    M = cp.ascontiguousarray(M)
    bad = cp.asnumpy((~cp.isfinite(M)).any(axis=1))
    qs = np.linspace(0.0, 1.0, nbins + 1)[1:-1].tolist()
    ranks = _quantile_ranks(n, qs)
    if ranks.size > _RADIX_MAX_RANKS:
        return None
    out: dict = {}
    table = np.full((len(names), max(1, nbins)), np.inf)  # Intentional float64: the host's edges are double precision
    mode = np.zeros(len(names), dtype=np.int8)
    dense: list = []
    for j, c in enumerate(names):
        if bad[j]:
            out[c] = None  # a non-finite value: the host coder, below
            continue
        levels = _few_distinct_levels(np.ascontiguousarray(fe_column_values(X, c), dtype=np.float32), nbins)
        if levels.size:
            table[j, : levels.size] = levels  # rank among the levels: the thresholds below the value
        else:
            dense.append(j)
            mode[j] = 1
    if dense:
        sel = cp.asarray(np.asarray(dense, dtype=np.int64))
        stats = cp.asnumpy(_order_statistics_f32(cp, cp.ascontiguousarray(M[sel]) if len(dense) < len(names) else M, ranks))
        for r, j in enumerate(dense):
            edges = np.unique(_sorted_linear_quantiles(_RankedValues(n, dict(zip(ranks.tolist(), stats[r]))), qs))
            table[j, : edges.size] = edges
    codes = _count_kernel(cp)(M, cp.asarray(table), cp.asarray(mode), np.int64(n), np.int32(table.shape[1]))
    del M
    codes_h = cp.asnumpy(codes.astype(cp.int8))  # a code is below nbins <= 127: one byte a cell crosses the bus, not eight
    del codes
    for j, c in enumerate(names):
        if c in out:
            out[c] = _quantile_codes(fe_column_values(X, c).astype(np.float32), nbins)
        else:
            out[c] = codes_h[j].astype(np.int64)
    return out


__all__ = ["quantile_codes_columns"]
