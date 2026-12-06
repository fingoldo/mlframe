"""GPU twin of ``_cmi_perm_stop._cmi_plugin_njit``: the plug-in conditional mutual information I(X; Y | Z) of three integer code vectors, in one fused launch.

One block walks the rows and counts the ``(K_x, K_y, K_z)`` joint table with integer atomics, then forms the three marginals with atomics
over the cells, and finally sums ``(v / n) * log((v * p_z) / (p_xz * p_yz))`` over the non-empty cells with a block reduction. Counts stay
integer; the sum is ``{ACC}``. The kernel is a single block, so the row walk is serial in the block; that is the shape the permutation stop calls.

Type-generic source: ``{REAL}`` is the per-cell term type and ``{ACC}`` the sum; both are double because the sum is compared with a null quantile.
Block size comes from ``threads_for``; the reduction buffer is dynamic shared memory of that size.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void cmi_plugin_{REAL}(const long long* __restrict__ x, const long long* __restrict__ y, const long long* __restrict__ z,
                                            const long long n, const int Kx, const int Ky, const int Kz,
                                            long long* joint, long long* pz, long long* pxz, long long* pyz, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int KK = Kx * Ky * Kz;
    for (int idx = tid; idx < KK; idx += bd) joint[idx] = 0;
    __syncthreads();
    for (long long i = tid; i < n; i += bd) {
        const long long flat = (x[i] * Ky + y[i]) * Kz + z[i];
        atomicAdd((unsigned long long*)&joint[flat], 1ULL);
    }
    __syncthreads();
    for (int idx = tid; idx < KK; idx += bd) {
        const long long v = joint[idx];
        if (v == 0) continue;
        const int k = idx % Kz;
        const int j = (idx / Kz) % Ky;
        const int i = idx / (Kz * Ky);
        atomicAdd((unsigned long long*)&pz[k], (unsigned long long)v);
        atomicAdd((unsigned long long*)&pxz[i * Kz + k], (unsigned long long)v);
        atomicAdd((unsigned long long*)&pyz[j * Kz + k], (unsigned long long)v);
    }
    __syncthreads();
    const {ACC} n_f = ({ACC})n;
    {ACC} cmi = 0.0;
    for (int idx = tid; idx < KK; idx += bd) {
        const long long v = joint[idx];
        if (v <= 0) continue;
        const int k = idx % Kz;
        const int j = (idx / Kz) % Ky;
        const int i = idx / (Kz * Ky);
        const long long a = pxz[i * Kz + k];
        const long long b = pyz[j * Kz + k];
        const long long c = pz[k];
        if (a <= 0 || b <= 0 || c <= 0) continue;
        /* (p_xyz p_z) / (p_xz p_yz) with p = count / n: the n factors cancel */
        const {REAL} ratio = (({REAL})v * ({REAL})c) / (({REAL})a * ({REAL})b);
        cmi += (({REAL})v / ({REAL})n_f) * log(ratio);
    }
    red[tid] = cmi;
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
    """The fused kernel, compiled once; the term and the sum are double on every device."""
    with _CACHE_LOCK:
        if "double" not in _MODULES:
            _MODULES["double"] = cp.RawModule(code=_SRC.replace("{ACC}", "double").replace("{REAL}", "double"), options=("--std=c++14",)).get_function(
                "cmi_plugin_double"
            )
        return _MODULES["double"]


def cmi_plugin_dev(x: np.ndarray, y: np.ndarray, z_comp: np.ndarray, K_x: int, K_y: int, K_z: int) -> "float | None":
    """Plug-in I(X; Y | Z) on the device, equal to ``_cmi_perm_stop._cmi_plugin_njit(x, y, z_comp, K_x, K_y, K_z)``.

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
        logger.debug("cmi_plugin_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    n = int(x.shape[0])
    if n <= 0:
        return 0.0
    kx, ky, kz = int(K_x), int(K_y), int(K_z)
    dx = cp.ascontiguousarray(cp.asarray(x, dtype=cp.int64))
    dy = cp.ascontiguousarray(cp.asarray(y, dtype=cp.int64))
    dz = cp.ascontiguousarray(cp.asarray(z_comp, dtype=cp.int64))
    joint = cp.zeros(kx * ky * kz, dtype=cp.int64)
    pz = cp.zeros(kz, dtype=cp.int64)
    pxz = cp.zeros(kx * kz, dtype=cp.int64)
    pyz = cp.zeros(ky * kz, dtype=cp.int64)
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp)
    threads = threads_for(kernel, max(n, kx * ky * kz))
    kernel((1,), (threads,), (dx, dy, dz, cp.int64(n), cp.int32(kx), cp.int32(ky), cp.int32(kz), joint, pz, pxz, pyz, out), shared_mem=threads * 8)
    return float(out.get()[0])


__all__ = ["cmi_plugin_dev"]
