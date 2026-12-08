"""Validity statistics of a block of candidate cells on the device.

A column is usable when all its values are finite and its population standard deviation exceeds a floor. The statistics are one reduction over the whole
row-major block (a finiteness test, a mean and a variance, each a single device reduction over axis 0), so the number of launches does not grow with the
row count. The earlier form merged per-chunk Welford partials in a Python loop over ``ceil(n / 8192)`` chunks; the merge of floating-point partials is not
associative, so the result depended on the chunking, and the loop launched several cupy calls per chunk. The reductions are accumulated in double precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def cell_validity_device(cp: Any, cand: Any, min_std: float = 1e-12) -> "tuple[Any, Any]":
    """``(usable (m,) bool, mean (m,) double)`` of every column of the row-major ``(n, m)`` device block ``cand``, both left on the device (no read).

    A column is usable when all its values are finite and its population standard deviation exceeds ``min_std`` (the host filter ``isfinite().all() and std() > 1e-12``).
    ``cp`` is the cupy module, or numpy for a host reference run of the same expressions.
    """
    n, m = int(cand.shape[0]), int(cand.shape[1])
    if n == 0 or m == 0:
        return cp.zeros(m, dtype=cp.bool_), cp.zeros(m, dtype=cp.float64)  # Intentional float64: statistic vector
    block = cp.ascontiguousarray(cand)
    finite = cp.isfinite(block).all(axis=0)
    # Intentional float64: device accumulator for the per-column moments
    mean = cp.mean(block, axis=0, dtype=cp.float64)
    std = cp.sqrt(cp.var(block, axis=0, dtype=cp.float64))  # Intentional float64: device accumulator for the per-column std
    usable = finite & cp.isfinite(std) & (std > min_std)
    return usable, mean


def cell_validity_gpu(cp: Any, cand: Any, min_std: float = 1e-12) -> "tuple[np.ndarray, np.ndarray]":
    """``(usable (m,) bool, mean (m,) double)`` of every column of the row-major ``(n, m)`` device block ``cand`` on the host (one read of both vectors); see :func:`cell_validity_device`."""
    usable, mean = cell_validity_device(cp, cand, min_std)
    m = int(usable.shape[0])
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)  # Intentional float64: statistic vector
    both = cp.asnumpy(cp.concatenate([mean, usable.astype(cp.float64)]))  # Intentional float64: the flags ride the double buffer, exact
    return both[m:].astype(bool), both[:m]


__all__ = ["cell_validity_device", "cell_validity_gpu"]
