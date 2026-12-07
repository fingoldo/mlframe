"""GPU twin of ``_interaction_information._marginal_mi_codes``: the plug-in MI of two ordinal code arrays and the occupied X-bin count, in one fused kernel.

Kernel ``marginal_mi_codes``: one block builds the ``k_x x k_y`` joint count table in shared memory with integer atomics, then thread 0 reduces the
plug-in MI in double precision over the occupied cells in row-major order, as the host does. The table must fit in 48 KB of shared memory, otherwise
``None`` is returned. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void marginal_mi_codes(const int* __restrict__ xc, const int* __restrict__ yc, const long long n, const int k_x, const int k_y,
        const {ACC} inv_n, {ACC}* __restrict__ out_mi, int* __restrict__ out_occ)
{
    extern __shared__ int counts[];
    const int cells = k_x * k_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) counts[idx] = 0;
    __syncthreads();
    for (long long i = threadIdx.x; i < n; i += blockDim.x) atomicAdd(&counts[xc[i] * k_y + yc[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        {ACC} mi = 0;
        int occ = 0;
        for (int a = 0; a < k_x; ++a) {
            {ACC} rowsum = 0;
            for (int b = 0; b < k_y; ++b) rowsum += ({ACC})counts[a * k_y + b];
            if (rowsum * inv_n > 0) ++occ;
        }
        for (int a = 0; a < k_x; ++a) {
            {ACC} pxa = 0;
            for (int b = 0; b < k_y; ++b) pxa += ({ACC})counts[a * k_y + b];
            pxa *= inv_n;
            for (int b = 0; b < k_y; ++b) {
                const int c = counts[a * k_y + b];
                if (c == 0) continue;
                {ACC} pyb = 0;
                for (int a2 = 0; a2 < k_x; ++a2) pyb += ({ACC})counts[a2 * k_y + b];
                pyb *= inv_n;
                const {ACC} pj = ({ACC})c * inv_n;
                const {ACC} denom = pxa * pyb;
                if (denom > 0) mi += pj * log(pj / denom);
            }
        }
        out_mi[0] = mi;
        out_occ[0] = occ;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_SHARED_LIMIT = 48 * 1024


def _kernel(cp: Any) -> Any:
    """The marginal MI kernel, compiled once for double precision."""
    with _CACHE_LOCK:
        if "mi" not in _MODULES:
            # Intentional float64: the plug-in MI accumulator is double precision, as the host bincount path is
            _MODULES["mi"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("marginal_mi_codes")
        return _MODULES["mi"]


def marginal_mi_codes_dev(x_codes: np.ndarray, y_codes: np.ndarray, k_x: int, k_y: int, inv_n: float) -> "tuple[float, int] | None":
    """Device twin of ``_marginal_mi_codes``: ``(I(X;Y), occupied X bins)``, or ``None`` without a usable device or when the table exceeds shared memory."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    k_x, k_y = int(k_x), int(k_y)
    if k_x * k_y * 4 > _SHARED_LIMIT:
        return None
    xc = cp.ascontiguousarray(cp.asarray(x_codes, dtype=cp.int32))
    yc = cp.ascontiguousarray(cp.asarray(y_codes, dtype=cp.int32))
    n = int(xc.size)
    kern = _kernel(cp)
    out_mi = cp.zeros(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    out_occ = cp.zeros(1, dtype=cp.int32)
    t = threads_for(kern, n)
    kern((1,), (t,), (xc, yc, cp.int64(n), cp.int32(k_x), cp.int32(k_y), cp.float64(inv_n), out_mi, out_occ), shared_mem=k_x * k_y * 4)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return float(out_mi.get()[0]), int(out_occ.get()[0])
