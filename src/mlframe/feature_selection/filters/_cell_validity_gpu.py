"""Validity statistics of a block of candidate cells on the device.

A column is usable when all its values are finite and its population standard deviation exceeds a floor. The statistics are one reduction over the whole
row-major block (a finiteness test, a mean and a variance, each a single device reduction over axis 0), so the number of launches does not grow with the
row count. The earlier form merged per-chunk Welford partials in a Python loop over ``ceil(n / 8192)`` chunks; the merge of floating-point partials is not
associative, so the result depended on the chunking, and the loop launched several cupy calls per chunk. The reductions are accumulated in double precision.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np

from ._kernel_types import render
from mlframe.utils.log_throttle import log_throttle

# Two kernels replace the ~20 cupy launches of the reduction chain (finite test, mean, variance, sqrt, compares): ``cell_validity_partials`` gives every (row chunk, column) its shifted sums, ``cell_validity_finish`` adds
# the chunks of a column in a fixed order (deterministic, no atomics) and forms the mean, the population std and the usable flag. The shift is the column's first value, so a constant column has an exact zero variance
# and a column on a large offset keeps its variance.
_SRC = render(r"""
// coalescing-ok: the 32 lanes of a warp are 32 adjacent columns of one row (a[i * m + col]); the row step between the 8 lane rows is the algorithm
extern "C" __global__
void cell_validity_partials(const {REAL}* __restrict__ a, const long long n, const int m, const long long rows_per_chunk,
                            {ACC}* __restrict__ s1, {ACC}* __restrict__ s2, {ACC}* __restrict__ nf) {
    __shared__ {ACC} sh[3][8][32];
    const int cj = threadIdx.x, rl = threadIdx.y;
    const long long col = (long long)blockIdx.x * 32 + cj;
    {ACC} a1 = 0.0, a2 = 0.0, bad = 0.0;
    if (col < m) {
        {ACC} shift = ({ACC})a[col];
        if (!isfinite(shift)) shift = 0.0;
        const long long r0 = (long long)blockIdx.y * rows_per_chunk;
        const long long r1 = min(n, r0 + rows_per_chunk);
        for (long long i = r0 + rl; i < r1; i += 8) {
            const {ACC} v = ({ACC})a[i * (long long)m + col];
            if (!isfinite(v)) { bad += 1.0; }
            else { const {ACC} d = v - shift; a1 += d; a2 += d * d; }
        }
    }
    sh[0][rl][cj] = a1; sh[1][rl][cj] = a2; sh[2][rl][cj] = bad;
    __syncthreads();
    if (rl == 0 && col < m) {
        {ACC} t1 = 0.0, t2 = 0.0, tb = 0.0;
        for (int r = 0; r < 8; ++r) { t1 += sh[0][r][cj]; t2 += sh[1][r][cj]; tb += sh[2][r][cj]; }
        const long long o = (long long)blockIdx.y * m + col;
        s1[o] = t1; s2[o] = t2; nf[o] = tb;
    }
}

extern "C" __global__
void cell_validity_finish(const {REAL}* __restrict__ a, const long long n, const int m, const int chunks, const {ACC} min_std,
                          const {ACC}* __restrict__ s1, const {ACC}* __restrict__ s2, const {ACC}* __restrict__ nf,
                          {ACC}* __restrict__ mean_out, unsigned char* __restrict__ usable_out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= m) return;
    {ACC} t1 = 0.0, t2 = 0.0, tb = 0.0;
    for (int c = 0; c < chunks; ++c) { t1 += s1[(long long)c * m + col]; t2 += s2[(long long)c * m + col]; tb += nf[(long long)c * m + col]; }
    {ACC} shift = ({ACC})a[col];
    if (!isfinite(shift)) shift = 0.0;
    const {ACC} dm = t1 / ({ACC})n;
    {ACC} var = t2 / ({ACC})n - dm * dm;
    if (var < 0.0) var = 0.0;
    const {ACC} sd = sqrt(var);
    mean_out[col] = tb > 0.0 ? nan("") : shift + dm;
    usable_out[col] = (tb == 0.0 && isfinite(sd) && sd > min_std) ? 1 : 0;
}
""")

logger = logging.getLogger(__name__)

_ROWS_PER_CHUNK = 4096
_KERNELS: dict = {}
_KERNELS_LOCK = threading.Lock()


def kernel(cp: Any, real: Any = None) -> Any:
    """``cell_validity_partials`` for the value type ``real`` (float32 or double precision); registry factory."""
    # Intentional float64: dispatch on the two value types the kernel is rendered for, not a cast
    return cp.RawModule(code=render(_SRC, real=real or np.float64)).get_function("cell_validity_partials")


def kernel_finish(cp: Any, real: Any = None) -> Any:
    """``cell_validity_finish`` for the value type ``real``; registry factory."""
    # Intentional float64: dispatch on the two value types the kernel is rendered for, not a cast
    return cp.RawModule(code=render(_SRC, real=real or np.float64)).get_function("cell_validity_finish")


def _fused(cp: Any, block: Any, min_std: float) -> "tuple[Any, Any] | None":
    """``(usable, mean)`` by the two kernels, or ``None`` for a block they do not take (not cupy, not a float type) or a fault."""
    # Intentional float64: dispatch on the two value types the kernel is rendered for, not a cast
    if not hasattr(cp, "RawModule") or block.dtype not in (np.float32, np.float64):
        return None
    try:
        n, m = int(block.shape[0]), int(block.shape[1])
        key = block.dtype
        with _KERNELS_LOCK:
            if key not in _KERNELS:
                _KERNELS[key] = (kernel(cp, key), kernel_finish(cp, key))
            k1, k2 = _KERNELS[key]
        chunks = max(1, -(-n // _ROWS_PER_CHUNK))
        s1 = cp.empty((chunks, m), dtype=cp.float64)  # Intentional float64: the shifted sums are double accumulators
        s2 = cp.empty((chunks, m), dtype=cp.float64)  # Intentional float64: the shifted sums are double accumulators
        nf = cp.empty((chunks, m), dtype=cp.float64)  # Intentional float64: the non-finite counts ride the double buffers
        mean = cp.empty(m, dtype=cp.float64)  # Intentional float64: statistic vector
        usable = cp.empty(m, dtype=cp.uint8)
        k1(((m + 31) // 32, chunks), (32, 8), (block, np.int64(n), np.int32(m), np.int64(_ROWS_PER_CHUNK), s1, s2, nf))  # launch-ok: a 32 x 8 block over a 32-column tile, a chunk of rows a block row
        threads = 128
        k2(((m + threads - 1) // threads,), (threads,), (block, np.int64(n), np.int32(m), np.int32(chunks), np.float64(min_std), s1, s2, nf, mean, usable))  # launch-ok: 128 threads a column, chunks added in order  # Intentional float64: the floor is passed in the accumulator type
        return usable.astype(cp.bool_), mean
    except Exception as exc:  # the caller computes the same partials on the host
        log_throttle(logger, "cell_validity.device_failed", logging.WARNING, "device cell-validity pass failed (%s: %s); the host pass runs", type(exc).__name__, exc)
        return None


def cell_validity_device(cp: Any, cand: Any, min_std: float = 1e-12) -> "tuple[Any, Any]":
    """``(usable (m,) bool, mean (m,) double)`` of every column of the row-major ``(n, m)`` device block ``cand``, both left on the device (no read).

    A column is usable when all its values are finite and its population standard deviation exceeds ``min_std`` (the host filter ``isfinite().all() and std() > 1e-12``).
    ``cp`` is the cupy module, or numpy for a host reference run of the same expressions.
    """
    n, m = int(cand.shape[0]), int(cand.shape[1])
    if n == 0 or m == 0:
        return cp.zeros(m, dtype=cp.bool_), cp.zeros(m, dtype=cp.float64)  # Intentional float64: statistic vector
    block = cp.ascontiguousarray(cand)
    fused = _fused(cp, block, float(min_std))
    if fused is not None:
        return fused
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
