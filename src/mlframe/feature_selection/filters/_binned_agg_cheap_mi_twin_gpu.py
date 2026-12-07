"""GPU twin of ``_binned_agg_cheap_mi._mi_from_joint_counts``: the plug-in mutual information of a joint count table and its marginals, in one fused launch.

Every cell of the ``(K_x, K_y)`` table is one thread's term ``(n_xy / n) * (log n_xy + log n - log h_x - log h_y)``; empty cells and empty
marginals contribute zero, as on the host. A block reduction sums the terms and the result is clipped at zero. Block size comes from ``threads_for``.

Type-generic source: ``{ACC}`` is the accumulator of the sum, kept at double precision because the MI is compared with the selection threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void mi_joint_counts_{REAL}(const long long* __restrict__ hxy, const long long* __restrict__ hx,
                                                 const long long* __restrict__ hy, const int Kx, const int Ky,
                                                 const {ACC} n, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int KK = Kx * Ky;
    const {ACC} log_n = log(n);
    {ACC} acc = 0.0;
    for (int idx = tid; idx < KK; idx += bd) {
        const int b = idx / Ky;
        const int c = idx % Ky;
        const long long nxy = hxy[idx];
        if (nxy == 0 || hx[b] == 0 || hy[c] == 0) continue;
        const {ACC} v = ({ACC})nxy;
        acc += (v / n) * (log(v) + log_n - log(({ACC})hx[b]) - log(({ACC})hy[c]));
    }
    red[tid] = acc;
    __syncthreads();
    int p = 1;
        while (p * 2 <= blockDim.x) p *= 2;
        if (tid + p < blockDim.x) red[tid] += red[tid + p];
        __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    if (tid == 0) out[0] = red[0] > 0.0 ? red[0] : 0.0;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The fused kernel, compiled once; the accumulator is double on every device."""
    with _CACHE_LOCK:
        if "double" not in _MODULES:
            _MODULES["double"] = cp.RawModule(code=_SRC.replace("{ACC}", "double").replace("{REAL}", "double"), options=("--std=c++14",)).get_function(
                "mi_joint_counts_double"
            )
        return _MODULES["double"]


def mi_from_joint_counts_dev(hist_xy: np.ndarray, hist_x: np.ndarray, hist_y: np.ndarray, n: int) -> "float | None":
    """Plug-in MI in nats of a ``(K_x, K_y)`` joint table over ``n`` rows, equal to ``_binned_agg_cheap_mi._mi_from_joint_counts``.

    Returns ``None`` when no CUDA device is usable, so the host path stays in charge.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            return None
    except Exception as exc:  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        logger.debug("mi_from_joint_counts_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    hxy = np.ascontiguousarray(hist_xy, dtype=np.int64)
    kx, ky = int(hxy.shape[0]), int(hxy.shape[1])
    if kx < 1 or ky < 1 or int(n) <= 0:
        return 0.0
    dxy = cp.asarray(hxy.ravel())
    dx = cp.asarray(np.ascontiguousarray(hist_x, dtype=np.int64))
    dy = cp.asarray(np.ascontiguousarray(hist_y, dtype=np.int64))
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp)
    threads = threads_for(kernel, kx * ky)
    kernel((1,), (threads,), (dxy, dx, dy, cp.int32(kx), cp.int32(ky), cp.float64(float(n)), out), shared_mem=threads * 8)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return float(out.get()[0])


__all__ = ["mi_from_joint_counts_dev"]
