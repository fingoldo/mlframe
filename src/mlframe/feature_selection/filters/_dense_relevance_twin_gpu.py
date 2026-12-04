"""GPU twin of ``info_theory._dense_relevance._relevance_from_dense``: the MI (or SU) of one densified column against the labels.

One block per call. The joint count table lives in shared memory and is filled by shared-memory atomics, so no joint table reaches global memory. The MI sum is a block reduction over the ``K_x * K_y`` cells, and the SU marginal entropies are block reductions as well. The sums are accumulated in double (``acc_t``), as the host sums them, and the SU numerator is floored at zero the same way.

Type-generic source: ``{REAL}`` is the type of the frequency vectors, one compiled module per type. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the MI and entropy sums are accumulated in double, as the host sums them

__device__ acc_t block_sum(acc_t v, acc_t* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const acc_t r = red[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void relevance_from_dense(const int* __restrict__ classes_dense, const long long n, const int ncols, const int k,
        const {REAL}* __restrict__ freqs_dense, const int fstride, const int K_x, const int* __restrict__ classes_y,
        const {REAL}* __restrict__ freqs_y, const int K_y, const int use_su, {ACC}* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, bd = blockDim.x;
    const int cells = K_x * K_y;
    int* joint = (int*)smem;
    acc_t* red = (acc_t*)(smem + ((((size_t)cells * sizeof(int)) + 7) / 8) * 8);
    for (int c = tid; c < cells; c += bd) joint[c] = 0;
    __syncthreads();
    for (long long r = tid; r < n; r += bd) atomicAdd(&joint[classes_dense[r * ncols + k] * K_y + classes_y[r]], 1);
    __syncthreads();
    const acc_t inv_n = (acc_t)1 / (acc_t)n;
    acc_t mi_part = 0;
    for (int c = tid; c < cells; c += bd) {
        const int jc = joint[c];
        if (jc != 0) {
            const int i = c / K_y, j = c - i * K_y;
            const acc_t jf = (acc_t)jc * inv_n;
            mi_part += jf * log(jf / ((acc_t)freqs_dense[k * fstride + i] * (acc_t)freqs_y[j]));
        }
    }
    const acc_t mi_xy = block_sum(mi_part, red);
    if (use_su == 0) {
        if (tid == 0) out[0] = mi_xy;
        return;
    }
    acc_t hx_part = 0, hy_part = 0;
    for (int i = tid; i < K_x; i += bd) {
        const acc_t p = (acc_t)freqs_dense[k * fstride + i];
        if (p > 0) hx_part -= p * log(p);
    }
    for (int j = tid; j < K_y; j += bd) {
        const acc_t p = (acc_t)freqs_y[j];
        if (p > 0) hy_part -= p * log(p);
    }
    const acc_t h_x = block_sum(hx_part, red);
    const acc_t h_y = block_sum(hy_part, red);
    if (tid == 0) {
        const acc_t denom = h_x + h_y;
        acc_t su = 0;
        if (denom > (acc_t)1e-12) {
            const acc_t m = mi_xy < 0 ? (acc_t)0 : mi_xy;
            su = (acc_t)2 * m / denom;
        }
        out[0] = su;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_NP_REAL = {"double": np.float64, "float": np.float32}  # Intentional float64: the double entry is the float64 criterion type
_SHARED_LIMIT = 48 * 1024


def _kernel(cp: Any, real: str) -> Any:
    """The relevance kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = mod.get_function("relevance_from_dense")
        return _MODULES[real]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def relevance_from_dense_dev(
    use_su: bool,
    classes_dense: np.ndarray,
    k: int,
    freqs_dense: np.ndarray,
    K_x: int,
    classes_y: np.ndarray,
    freqs_y: np.ndarray,
    real: str = "double",
) -> "float | None":
    """Device twin of ``_relevance_from_dense``: MI (or SU) of densified column ``k`` against ``classes_y``, or ``None`` without a usable device.

    ``None`` is also returned when the joint table does not fit the shared-memory budget, so the caller runs the host kernel.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    dt = _NP_REAL[real]
    cd = cp.asarray(np.ascontiguousarray(classes_dense, dtype=np.int32))
    fd = cp.asarray(np.ascontiguousarray(freqs_dense, dtype=dt))
    cy = cp.asarray(np.ascontiguousarray(classes_y, dtype=np.int32))
    fy = cp.asarray(np.ascontiguousarray(freqs_y, dtype=dt))
    n = int(cd.shape[0])
    K_y = int(fy.shape[0])
    cells = int(K_x) * K_y
    shared = ((cells * 4 + 7) // 8) * 8 + 8 * 256
    if shared > _SHARED_LIMIT or n == 0:
        return None
    kern = _kernel(cp, real)
    bd = _block(threads_for(kern, n))
    shared = ((cells * 4 + 7) // 8) * 8 + 8 * bd
    out = cp.zeros(1, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    kern(
        (1,),
        (bd,),
        (cd, cp.int64(n), cp.int32(cd.shape[1]), cp.int32(k), fd, cp.int32(fd.shape[1]), cp.int32(K_x), cy, fy, cp.int32(K_y), cp.int32(int(bool(use_su))), out),
        shared_mem=shared,
    )
    return float(out.get()[0])
