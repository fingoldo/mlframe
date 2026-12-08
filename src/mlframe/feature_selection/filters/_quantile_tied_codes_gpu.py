"""Bin codes of the columns whose quantile edges are tied, built on the device.

``quantile_bin_batched`` codes the columns with ``nbins + 1`` distinct edges in the compiled (device) quantile-codes block and left the others, the columns with ties, to numpy: the edges
of all of them in one ``np.quantile`` over a double-precision copy, then a ``np.unique`` and a ``np.searchsorted`` per column (1.4 s of the 2.4 s a 100000 x 500 fit spends in that function,
469 tied columns of 30000 rows, with the device idle). Here the edges come from ``cupy.quantile`` of the column block and the codes from a count of the inner edges each value reaches
(``side='right'`` of the numpy path), the inner edges of every column padded with +inf to one width, so a block is a handful of launches instead of a loop over its columns.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["tied_quantile_codes_device", "inner_edges_padded"]


def inner_edges_padded(edges: np.ndarray) -> np.ndarray:
    """``(nbins - 1, k)`` inner edges of the columns of ``edges`` (``(nbins + 1, k)`` quantiles) as the numpy path takes them, padded with +inf: the distinct edges without the lowest and
    highest one, except that a column with exactly two distinct edges keeps the highest (its code is ``x >= edge``) and a constant column has none."""
    nb1, k = edges.shape
    inner = np.full((max(nb1 - 2, 1), k), np.inf, dtype=edges.dtype)
    for j in range(k):
        ce = np.unique(edges[:, j])
        if ce.size == 2:
            inner[0, j] = ce[1]
        elif ce.size > 2:
            inner[: ce.size - 2, j] = ce[1:-1]
    return inner


def tied_quantile_codes_device(arr: np.ndarray, nbins: int, dtype: Any) -> "np.ndarray | None":
    """The ``(n, k)`` codes of the double-precision columns ``arr`` by the numpy path's rule, computed on the device in column blocks; ``None`` when the device is not usable."""
    try:
        import cupy as cp

        from ._device_blocks import first_block, run_column_blocks

        n, k = arr.shape
        out = np.zeros((n, k), dtype=dtype)
        qs = cp.asarray(np.linspace(0.0, 1.0, int(nbins) + 1))

        def block_work(lo: int, hi: int) -> int:
            """Codes of the columns ``lo:hi`` into ``out``."""
            dev = cp.asarray(np.ascontiguousarray(arr[:, lo:hi]))
            edges = cp.asnumpy(cp.quantile(dev, qs, axis=0))
            inner = cp.asarray(inner_edges_padded(edges))
            codes = cp.zeros(dev.shape, dtype=cp.int32)
            for e in range(inner.shape[0]):
                codes += dev >= inner[e][None, :]
            out[:, lo:hi] = cp.asnumpy(codes).astype(dtype)
            return hi - lo

        run_column_blocks(cp, k, first_block(cp, n, k, 8, 4), block_work)
        return out
    except Exception as exc:  # the numpy path answers
        logger.warning("tied quantile codes: device build failed (%s: %s); numpy builds them", type(exc).__name__, exc)
        return None
