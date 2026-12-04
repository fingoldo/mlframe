"""GPU twin of the two-sample KS statistic that ``_ks_stability`` takes from ``scipy.stats.ks_2samp``: ``D = max |F_a(v) - F_b(v)|`` over the pooled values.

The two samples are padded into one device matrix and sorted on the device by the bitonic network of ``_gpu_bitonic_rank``. Kernel ``ks_diff_{ACC}``:
one thread per pooled value binary-searches both sorted samples for the count of values at or below it, forms ``|F_a - F_b|`` in double precision and
folds it into the maximum with a 64-bit atomic (the values are non-negative, so their bit patterns order as integers). The host only drops non-finite
values. Block size from ``threads_for``. The p-value stays with scipy. Returns ``None`` without a usable CUDA device or for an empty sample.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
__device__ long long upper_bound(const {ACC}* s, long long m, {ACC} v)
{
    long long lo = 0, hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (s[mid] <= v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

extern "C" __global__ void ks_diff(const {ACC}* __restrict__ S, const long long N, const long long na, const long long nb,
        unsigned long long* __restrict__ best)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= na + nb) return;
    const {ACC}* a = S;
    const {ACC}* b = S + N;
    const {ACC} v = (i < na) ? a[i] : b[i - na];
    const {ACC} fa = ({ACC})upper_bound(a, na, v) / ({ACC})na;
    const {ACC} fb = ({ACC})upper_bound(b, nb, v) / ({ACC})nb;
    const {ACC} d = fabs(fa - fb);
    atomicMax(best, (unsigned long long)__double_as_longlong(d));
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The KS difference kernel, compiled once for double precision."""
    with _CACHE_LOCK:
        if "ks" not in _MODULES:
            # Intentional float64: the empirical CDFs are compared at double precision, as scipy does
            _MODULES["ks"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("ks_diff")
        return _MODULES["ks"]


def ks_statistic_dev(a: np.ndarray, b: np.ndarray) -> "float | None":
    """Device twin of the KS statistic of ``scipy.stats.ks_2samp(a, b)``, sorted on the device, or ``None`` without a usable device or for an empty sample."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    f = cp.float64  # Intentional float64: the samples are compared at double precision
    av = cp.asarray(a, dtype=f).ravel()
    bv = cp.asarray(b, dtype=f).ravel()
    av, bv = av[cp.isfinite(av)], bv[cp.isfinite(bv)]
    na, nb = int(av.size), int(bv.size)
    if na == 0 or nb == 0:
        return None
    N = 2
    while N < max(na, nb):
        N *= 2
    M = cp.full((2, N), cp.inf, dtype=f)
    M[0, :na] = av
    M[1, :nb] = bv
    S = sort_rows(cp, M, N)
    kern = _kernel(cp)
    best = cp.zeros(1, dtype=cp.uint64)
    total = na + nb
    t = threads_for(kern, total)
    kern(((total + t - 1) // t,), (t,), (S, cp.int64(N), cp.int64(na), cp.int64(nb), best))
    return float(np.array([int(best.get()[0])], dtype=np.uint64).view(np.float64)[0])  # Intentional float64: the twin's statistic is compared with the host at double precision
