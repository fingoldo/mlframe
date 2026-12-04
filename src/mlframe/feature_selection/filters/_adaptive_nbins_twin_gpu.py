"""GPU twins of ``_edges_from_quantiles`` and ``_edges_from_uniform`` (``_adaptive_nbins``): the inner bin edges of one column.

The column is sorted once on the device with the bitonic network of ``_gpu_bitonic_rank``. ``quantile_edges`` gives one thread per inner edge: the percent of the
``linspace(0, 100, n_bins + 1)`` edge, divided by 100, indexes the sorted column with numpy's linear interpolation (the ``lerp`` form that switches at ``t = 0.5``).
``uniform_edges`` reads the minimum and maximum from the ends of the sorted column and writes ``start + i * step`` as numpy's ``linspace`` does. Both return the inner
edges before the host's ``np.unique`` de-duplication, which stays on the caller side: it only matters for a column with repeated quantiles, and the parity test uses
a continuous column. Non-finite input, a constant column and ``n_bins < 2`` return an empty edge vector, as the host does; no CUDA device returns ``None``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void quantile_edges(const {REAL}* __restrict__ s, const long long n, const int n_bins, {REAL}* __restrict__ out)
{
    const int i = (int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (i >= n_bins - 1) return;
    const {REAL} step = ({REAL})100 / ({REAL})n_bins;
    const {REAL} pct = ({REAL})(i + 1) * step;
    const {REAL} pos = (pct / ({REAL})100) * ({REAL})(n - 1);
    const long long lo = (long long)floor(pos);
    const {REAL} t = pos - ({REAL})lo;
    const {REAL} a = s[lo], b = s[lo + 1 < n ? lo + 1 : lo];
    const {REAL} diff = b - a;
    out[i] = (t >= ({REAL})0.5) ? b - diff * (({REAL})1 - t) : a + diff * t;
}

extern "C" __global__ void uniform_edges(const {REAL}* __restrict__ s, const long long n, const int n_bins, {REAL}* __restrict__ out)
{
    const int i = (int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (i >= n_bins - 1) return;
    const {REAL} xmin = s[0], xmax = s[n - 1];
    const {REAL} step = (xmax - xmin) / ({REAL})n_bins;
    out[i] = ({REAL})(i + 1) * step + xmin;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _mods(cp: Any) -> dict:
    """The edge kernels compiled once for double."""
    with _CACHE_LOCK:
        if not _MODULES:
            # Intentional float64: the edges are the float64 contract of the host builders, compared at full precision
            mod = cp.RawModule(code=_SRC.replace("{REAL}", "double"), options=("--std=c++14",))
            _MODULES["quantile"] = mod.get_function("quantile_edges")
            _MODULES["uniform"] = mod.get_function("uniform_edges")
        return dict(_MODULES)  # a copy: the cache itself is never handed out


def _sorted_column(cp: Any, x: Any):
    """The finite column (device or host array) as a device row sorted ascending, and its length; ``None`` for non-finite input."""
    # Intentional float64: the column is read at double precision, as the host builders do
    xd = cp.asarray(x, dtype=cp.float64).ravel()
    n = int(xd.size)
    if n == 0 or not bool(cp.isfinite(xd).all()):
        return None
    width = 2
    while width < n:
        width *= 2
    M = cp.full((1, width), cp.inf, dtype=cp.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    M[0, :n] = xd
    sort_rows(cp, M, width)
    return M[0], n


def quantile_edges_dev(x: np.ndarray, n_bins: int) -> "np.ndarray | None":
    """Device twin of ``_edges_from_quantiles``: the ``n_bins - 1`` inner quantile edges before de-duplication, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    if int(n_bins) < 2:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    got = _sorted_column(cp, x)
    if got is None:
        return None
    s, n = got
    K = _mods(cp)
    nb = int(n_bins)
    out = cp.empty(nb - 1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    t = threads_for(K["quantile"], nb)
    K["quantile"](((nb + t - 1) // t,), (t,), (s, cp.int64(n), cp.int32(nb), out))
    return out.get()  # type: ignore[no-any-return]


def uniform_edges_dev(x: np.ndarray, n_bins: int) -> "np.ndarray | None":
    """Device twin of ``_edges_from_uniform``: the ``n_bins - 1`` inner equal-width edges, empty for a constant column, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    if int(n_bins) < 2:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    got = _sorted_column(cp, x)
    if got is None:
        return None
    s, n = got
    if float(s[n - 1].get()) <= float(s[0].get()):
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    K = _mods(cp)
    nb = int(n_bins)
    out = cp.empty(nb - 1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    t = threads_for(K["uniform"], nb)
    K["uniform"](((nb + t - 1) // t,), (t,), (s, cp.int64(n), cp.int32(nb), out))
    return out.get()  # type: ignore[no-any-return]
