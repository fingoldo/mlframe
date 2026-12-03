"""GPU twin of ``_orthogonal_hsic_fe._hsic_biased_columns_njit``: the biased HSIC of every row of a ``(k, m)`` matrix against a centred y-side Gram matrix.

Two fused stages on the device. Kernel ``hsic_pair_distances_{REAL}`` writes the ``m(m-1)/2`` pairwise absolute differences of every row into a
``(k, N)`` matrix padded with +inf, and the device bitonic sort of ``_gpu_bitonic_rank`` orders each row. Kernel ``hsic_biased_columns_{REAL}`` (one
block per column) takes the median from the two middle sorted entries (the host rule: the middle value, or the mean of the two middle values for an
even count), uses 1 for a zero bandwidth, and sums ``exp(-d^2 / (2 s^2)) * Lc[a, b]`` over the upper triangle with the diagonal term
``trace(Lc)``, all in double precision. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device or for non-finite input.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void hsic_pair_distances(const {REAL}* __restrict__ xs, const long long k, const long long m, const long long N,
        {REAL}* __restrict__ D)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= k * m * m) return;
    const long long j = t / (m * m);
    const long long r = t - j * m * m;
    const long long a = r / m, b = r - a * m;
    if (a >= b) return;
    const long long idx = a * m - a * (a + 1) / 2 + (b - a - 1);
    D[j * N + idx] = fabs(xs[j * m + a] - xs[j * m + b]);
}

extern "C" __global__ void hsic_biased_columns(const {REAL}* __restrict__ xs, const {REAL}* __restrict__ Lc, const {REAL}* __restrict__ sorted,
        const long long k, const long long m, const long long N, const {REAL} diag, const {REAL} denom, {REAL}* __restrict__ out)
{
    extern __shared__ {REAL} partial[];
    const long long j = blockIdx.x;
    if (j >= k) return;
    const long long L = m * (m - 1) / 2;
    const long long mid = L / 2;
    const {REAL}* row = sorted + j * N;
    {REAL} sx = (L % 2 == 1) ? row[mid] : ({REAL})0.5 * (row[mid - 1] + row[mid]);
    const {REAL} s = sx > 0 ? sx : ({REAL})1;
    const {REAL} inv_two_s2 = ({REAL})1 / (({REAL})2 * s * s);
    {REAL} acc = 0;
    for (long long t = threadIdx.x; t < m * m; t += blockDim.x) {
        const long long a = t / m, b = t - a * m;
        if (a >= b) continue;
        const {REAL} d = xs[j * m + a] - xs[j * m + b];
        acc += exp(-d * d * inv_two_s2) * Lc[a * m + b];
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        {REAL} tot = 0;
        for (int q = 0; q < blockDim.x; ++q) tot += partial[q];
        {REAL} val = (diag + ({REAL})2 * tot) / denom;
        if (val < ({REAL})0 && val > ({REAL})-1e-12) val = 0;
        out[j] = val;
    }
}
"""

_MODULES: dict = {}


def _kernels(cp: Any, real: str) -> dict:
    """The two kernels compiled for ``real``, one module per type."""
    if real not in _MODULES:
        mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
        _MODULES[real] = {"pairs": mod.get_function("hsic_pair_distances"), "hsic": mod.get_function("hsic_biased_columns")}
    return _MODULES[real]


def hsic_biased_columns_dev(xs_rows: np.ndarray, lc: np.ndarray, denom: float) -> "np.ndarray | None":
    """Device twin of ``_hsic_biased_columns_njit``: the ``(k,)`` biased HSIC values of the rows of ``xs_rows`` against the centred Gram ``lc``, or ``None``
    without a usable device or for non-finite input."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the kernel is compiled for double precision, since the statistic is compared with a ceiling and the pairwise sums are long
    real = "double"
    X = np.ascontiguousarray(np.asarray(xs_rows, dtype=np.float64))
    L_h = np.ascontiguousarray(np.asarray(lc, dtype=np.float64))
    if not (np.isfinite(X).all() and np.isfinite(L_h).all()):
        return None
    k, m = X.shape
    if m < 2:
        return np.zeros(k, dtype=np.float64)
    pairs = m * (m - 1) // 2
    N = 2
    while N < pairs:
        N *= 2
    K = _kernels(cp, real)
    d_x = cp.asarray(X)
    d_lc = cp.asarray(L_h)
    D = cp.full((k, N), cp.inf, dtype=cp.float64)
    total = k * m * m
    t = threads_for(K["pairs"], total)
    K["pairs"](((total + t - 1) // t,), (t,), (d_x, cp.int64(k), cp.int64(m), cp.int64(N), D))
    sort_rows(cp, D, N)
    diag = float(np.trace(L_h))
    out = cp.empty(k, dtype=cp.float64)
    t = threads_for(K["hsic"], m)
    K["hsic"]((k,), (t,), (d_x, d_lc, D, cp.int64(k), cp.int64(m), cp.int64(N), cp.float64(diag), cp.float64(denom), out), shared_mem=t * 8)
    return out.get()
