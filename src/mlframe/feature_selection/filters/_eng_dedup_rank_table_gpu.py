"""|Spearman| table of a batch of fully finite columns, for the engineered-column dedup scan.

Spearman's rho of two fully finite columns is the Pearson correlation of their average ranks. With every rank row centred and scaled to unit
length, the whole table is one Gram product, ``|Z @ Z.T|``. The scan compared each candidate with every kept column through a host kernel
over the kept rank rows (``one_vs_many_abs_corr_masked``), a pass of ``kept x n`` per candidate while the device waited. The table needs the
ranks once and one product, and the scan reads its decisions from it; the pairs are the same pairs, so the kept and dropped sets are the
scan's own (to the rounding of the product: the value decides only against the 0.99 threshold).

``rank_abs_corr_table_dev`` ranks on the device (the bitonic rank rows of ``_gpu_bitonic_rank``), keeps the unit rows there and returns only
the ``(k, k)`` table; ``rank_abs_corr_table_host`` is its host twin (the parallel radix ranks of ``average_ranks_many`` and a BLAS product).
Both take the product in the criterion dtype; the scaling runs in double.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled

logger = logging.getLogger(__name__)


def _unit_rows_host(ranks: np.ndarray) -> np.ndarray:
    """Rows of ``ranks`` centred and scaled to unit length, in the criterion dtype (a row without spread stays zero)."""
    centred = ranks - ranks.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.einsum("ij,ij->i", centred, centred))
    scale = np.divide(1.0, norm, out=np.zeros_like(norm), where=norm > 0.0)
    return np.ascontiguousarray((centred * scale[:, None]).astype(_crit_np_dtype()))


def rank_abs_corr_table_host(cols: Sequence[np.ndarray]) -> np.ndarray:
    """``(k, k)`` |Spearman rho| of every pair of the fully finite columns ``cols`` (the diagonal is 1 for a column with spread), on the host."""
    from ._eng_dedup_batch_corr_ktc import _host_rows

    if len(cols) == 0:
        return np.zeros((0, 0), dtype=np.float64)  # Intentional float64: the table is compared with the 0.99 threshold as double
    z = _unit_rows_host(_host_rows(list(cols)))
    return np.asarray(np.abs(z @ z.T), dtype=np.float64)  # Intentional float64: the table is compared with the 0.99 threshold as double


def rank_abs_corr_table_dev(cols: Sequence[Any]) -> "np.ndarray | None":
    """Device twin of :func:`rank_abs_corr_table_host`: the ranks and the unit rows stay on the device, only the ``(k, k)`` table comes back; ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    from ._device_budget import fit_items
    from ._device_sort_safe import device_room
    from ._gpu_bitonic_rank import rank_rows, sort_rows

    k = len(cols)
    if k == 0:
        return np.zeros((0, 0), dtype=np.float64)  # Intentional float64: the table is compared with the 0.99 threshold as double
    n = int(cols[0].shape[0])
    N = 2
    while N < n:
        N *= 2
    crit = _crit_np_dtype()
    z = cp.empty((k, n), dtype=crit)
    # a block holds the padded double values, their sorted copy and the double ranks (24 bytes a padded cell); the bitonic network sorts in place
    width = fit_items(device_room(cp) - z.nbytes, 24 * N, k, slack=1.0)
    for c0 in range(0, k, width):
        part = cols[c0 : c0 + width]
        rows = len(part)
        # Intentional float64: values enter the bitonic sort at double precision, as the host ranks them
        m = cp.full((rows, N), cp.inf, dtype=cp.float64)
        m[:, :n] = cp.asarray(np.stack([np.asarray(c) for c in part]))  # one upload a block, in the columns' own dtype
        orig = m.copy()
        sort_rows(cp, m, N)
        r = rank_rows(cp, m, orig, cp.full(rows, n, dtype=cp.int32), N)[:, :n]
        del m, orig
        r -= r.mean(axis=1, keepdims=True)
        norm = cp.sqrt((r * r).sum(axis=1))
        scale = cp.where(norm > 0.0, 1.0 / cp.where(norm > 0.0, norm, 1.0), 0.0)
        z[c0 : c0 + rows] = (r * scale[:, None]).astype(crit)
        del r
    return np.asarray(np.abs(cp.asnumpy(z @ z.T)), dtype=np.float64)  # Intentional float64: the table is compared with the 0.99 threshold as double


__all__ = ["rank_abs_corr_table_dev", "rank_abs_corr_table_host"]
