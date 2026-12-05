"""GPU twin of ``_fallback_maxt._plain_null_maxima``: the maxT null of plug-in MI on the device.

The host function builds, for each of ``n_perm`` label permutations, the maximum plug-in MI over the rows of ``cand``. The permutations are
drawn on the host with ``seeded_permutation`` (so the label shuffles are the same bits as the host path); the device does the heavy part:
one CUDA block per (permutation, candidate) pair builds the joint contingency table in shared memory (one atomic increment per row) and
evaluates the plug-in MI with the same formula as ``_mi_codes_njit``. The per-permutation maximum is a ``cupy.max`` over candidates.

The source is integer-valued (codes in, MI out), so it has no ``{REAL}`` value type; the MI vector is double precision because the
permutation ties decide the floor. The joint table must fit in the dynamic shared memory of one block; larger tables are refused by the
caller, which keeps the host path.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pyutilz.performance.gpu_hw_launch import block_size_for

from .._mdlp_honest_bycol_njit import seeded_permutation
import threading

_SRC = r"""
extern "C" __global__ void plain_null_mi_maxt(
        const int* __restrict__ cand, const int* __restrict__ n_x, const int* __restrict__ perm, const int* __restrict__ y,
        const long long n, const long long k, const int n_y, const int n_x_max, const long long n_perm,
        {REAL}* __restrict__ mi_out)
{
    const long long job = blockIdx.x;
    if (job >= n_perm * k) return;
    const long long b = job / k;
    const long long j = job - b * k;
    const int nx = n_x[j];
    const int cells = nx * n_y;
    extern __shared__ int joint[];
    for (int c = threadIdx.x; c < n_x_max * n_y; c += blockDim.x) joint[c] = 0;
    __syncthreads();
    const int* pb = perm + b * n;
    const int* cj = cand + j * n;
    for (long long r = threadIdx.x; r < n; r += blockDim.x) {
        const int xv = cj[r];
        const int yv = y[pb[r]];
        atomicAdd(&joint[xv * n_y + yv], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double mi = 0.0;
        double nn = (double)n;
        int px[64];
        int py[64];
        for (int a = 0; a < nx && a < 64; ++a) {
            int s = 0;
            for (int v = 0; v < n_y; ++v) s += joint[a * n_y + v];
            px[a] = s;
        }
        for (int v = 0; v < n_y && v < 64; ++v) {
            int s = 0;
            for (int a = 0; a < nx; ++a) s += joint[a * n_y + v];
            py[v] = s;
        }
        for (int a = 0; a < nx; ++a) {
            if (px[a] == 0) continue;
            for (int v = 0; v < n_y; ++v) {
                const int nab = joint[a * n_y + v];
                if (nab == 0) continue;
                mi += ((double)nab / nn) * log(((double)nab * nn) / ((double)px[a] * (double)py[v]));
            }
        }
        mi_out[job] = mi;
    }
}
"""

_KERNEL: dict[str, Any] = {}
_CACHE_LOCK = threading.RLock()
#: Largest joint table (cells) one block holds in shared memory (48 KiB of int32).
_MAX_SHARED_CELLS = 12288


def _kernel(cp: Any, real: str = "double") -> Any:
    """Compile the permutation-MI kernel once per value type and cache it in _KERNEL."""
    with _CACHE_LOCK:
        if real not in _KERNEL:
            _KERNEL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real)).get_function("plain_null_mi_maxt")
        return _KERNEL[real]


def plain_null_maxima_dev(cand: np.ndarray, n_x: np.ndarray, y: np.ndarray, n_y: int, base_seed: int, n_perm: int) -> np.ndarray:
    """Device twin of ``_plain_null_maxima``: same arguments, same (n_perm,) double vector of per-permutation maxima.

    Raises ``ValueError`` when the joint table would not fit one block's shared memory; the caller then runs the host function.
    """
    import cupy as cp

    cand_d = cp.ascontiguousarray(cp.asarray(cand, dtype=cp.int32))
    n_x_d = cp.ascontiguousarray(cp.asarray(n_x, dtype=cp.int32).reshape(-1))
    y_d = cp.ascontiguousarray(cp.asarray(y, dtype=cp.int32))
    k, n = cand_d.shape
    n_x_max = int(n_x_d.max()) if k else 0
    if n_x_max * int(n_y) > _MAX_SHARED_CELLS or n_x_max > 64 or int(n_y) > 64:
        raise ValueError("joint table exceeds the per-block shared-memory budget")
    if n_perm == 0 or k == 0:
        # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
        return np.zeros(int(n_perm), dtype=np.float64)
    # Permutations are drawn on the host with the same seeds as the host path, so the label shuffles are bit-identical.
    perm = np.empty((int(n_perm), n), dtype=np.int32)
    for b in range(int(n_perm)):
        perm[b] = seeded_permutation(n, base_seed + b)
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    out = cp.zeros(int(n_perm) * k, dtype=cp.float64)
    kern = _kernel(cp)
    threads = block_size_for(kern, work_items=int(n_perm) * k)
    shared = n_x_max * int(n_y) * 4
    kern(
        (int(n_perm) * k,),
        (threads,),
        (cand_d, n_x_d, cp.asarray(perm), y_d, np.int64(n), np.int64(k), np.int32(n_y), np.int32(n_x_max), np.int64(n_perm), out),
        shared_mem=shared,
    )
    best = cp.max(out.reshape(int(n_perm), k), axis=1)
    # Intentional float64: statistic vector (MI / null max), exact permutation ties decide the floor
    return cp.asnumpy(cp.maximum(best, 0.0)).astype(np.float64)  # type: ignore[no-any-return]


__all__ = ["plain_null_maxima_dev"]
