"""GPU twin of ``_grouped_quantile_ranks._pct_rank_in_sorted``: the empirical CDF position of each query value in a sorted reference.

Kernel ``pct_rank_in_sorted``: one thread per query binary-searches the reference twice (lower bound and upper bound), giving the midpoint rank
``(lo + hi) / (2 m)``; a NaN query gets the neutral 0.5 and an empty reference gives 0.5 for every query, as on the host. The host sorts the
reference once, the search runs on the device. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void pct_rank_in_sorted(const {ACC}* __restrict__ sv, const long long m, const {ACC}* __restrict__ q, const long long nq,
        {ACC}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= nq) return;
    const {ACC} x = q[i];
    if (m == 0 || isnan(x)) {
        out[i] = ({ACC})0.5;
        return;
    }
    long long lo = 0, hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (sv[mid] < x) lo = mid + 1; else hi = mid;
    }
    const long long lower = lo;
    lo = lower; hi = m;
    while (lo < hi) {
        const long long mid = (lo + hi) / 2;
        if (sv[mid] <= x) lo = mid + 1; else hi = mid;
    }
    out[i] = ((({ACC})lower + ({ACC})lo) / (({ACC})2 * ({ACC})m));
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The search kernel, compiled once for double precision."""
    with _CACHE_LOCK:
        if "rank" not in _MODULES:
            # Intentional float64: rank positions are formed in double, as the host searchsorted midpoint is
            _MODULES["rank"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("pct_rank_in_sorted")
        return _MODULES["rank"]


def pct_rank_in_sorted_dev(sorted_vals: np.ndarray, x: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``_pct_rank_in_sorted``: the ``x``-shaped CDF positions at the policy dtype, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    out_dtype = _crit_np_dtype()
    xq = cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64).ravel())  # Intentional float64: the search compares double-precision values
    sv = cp.ascontiguousarray(cp.asarray(sorted_vals, dtype=cp.float64).ravel())  # Intentional float64: the reference is searched at double precision
    m, nq = int(sv.size), int(xq.size)
    kern = _kernel(cp)
    out = cp.empty(nq, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if nq:
        t = threads_for(kern, nq)
        kern(((nq + t - 1) // t,), (t,), (sv, cp.int64(m), xq, cp.int64(nq), out))
    return out.get().astype(out_dtype).reshape(np.shape(x))  # type: ignore[no-any-return]
