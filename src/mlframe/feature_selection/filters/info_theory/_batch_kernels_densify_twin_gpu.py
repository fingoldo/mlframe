"""GPU twin of ``_densify_and_relevance_fused`` (``info_theory._batch_kernels_densify``), the plain-MI path (``use_su`` false).

Two launches. ``densify_joint`` makes one pass over the rows: it writes the dense code ``lookup[col[r]]`` of column ``k`` and accumulates the ``(dense_x, y)`` joint
table with integer atomics, so the column is read once. ``relevance_reduce`` is one block that sums ``jf * log(jf / (p_x * p_y))`` over the joint cells in shared
memory, with the marginal ``p_x`` taken from the caller's ``freqs_dense[k]`` as the host does. The joint is an int32 table, exact for up to 2**31 - 1 rows. Returns
``None`` without a usable CUDA device, when the table exceeds 48 KB of shared memory, or when the rows exceed that bound.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from .._twin_launch import threads_for
import threading
from mlframe.utils.array_shape import length_of

_SHARED_LIMIT = 48 * 1024
_MAX_ROWS = (1 << 31) - 1

_SRC = r"""
extern "C" __global__ void densify_joint(const int* __restrict__ col, const int* __restrict__ lookup, const long long n, const int K_x, const int K_y,
        const int* __restrict__ classes_y, int* __restrict__ dense, int* __restrict__ joint)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    const int dc = lookup[col[r]];
    dense[r] = dc;
    atomicAdd(&joint[dc * K_y + classes_y[r]], 1);
}

extern "C" __global__ void relevance_reduce(const int* __restrict__ joint, const {ACC}* __restrict__ px, const {ACC}* __restrict__ py, const long long n,
        const int K_x, const int K_y, {ACC}* __restrict__ out)
{
    if (blockIdx.x != 0) return;
    extern __shared__ unsigned char smem[];
    {ACC}* part = ({ACC}*)smem;
    const int tid = threadIdx.x, bd = blockDim.x;
    const {ACC} inv_n = ({ACC})1 / ({ACC})n;
    {ACC} acc = 0;
    for (int c = tid; c < K_x * K_y; c += bd) {
        const int jc = joint[c];
        if (jc != 0) {
            const int i = c / K_y, j = c - i * K_y;
            const {ACC} jf = ({ACC})jc * inv_n;
            acc += jf * log(jf / (px[i] * py[j]));
        }
    }
    part[tid] = acc;
    __syncthreads();
    if (tid == 0) {
        {ACC} mi = 0;
        for (int t = 0; t < bd; ++t) mi += part[t];
        out[0] = mi;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _mods(cp: Any, acc: str) -> dict:
    """The two kernels compiled once per accumulator type."""
    with _CACHE_LOCK:
        if acc not in _MODULES:
            mod = cp.RawModule(code=_SRC.replace("{ACC}", acc), options=("--std=c++14",))
            _MODULES[acc] = {"densify": mod.get_function("densify_joint"), "reduce": mod.get_function("relevance_reduce")}
        return _MODULES[acc]  # type: ignore[no-any-return]


def densify_and_relevance_dev(col: np.ndarray, lookup: np.ndarray, freqs_dense_k: np.ndarray, K_x: int, classes_y: np.ndarray,
                              freqs_y: np.ndarray) -> "tuple[float, np.ndarray] | None":
    """Device twin of ``_densify_and_relevance_fused`` with ``use_su`` false: ``(mi_xy, dense_col)``, the MI in nats and the dense codes of column ``k``, or ``None``."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    n = int(length_of(col))
    K_y = len(freqs_y)
    if n == 0 or n > _MAX_ROWS or int(K_x) * K_y * 4 > _SHARED_LIMIT:
        return None
    # Intentional float64: the marginal and joint probabilities and the MI are compared at double precision, as the host path is
    K = _mods(cp, "double")
    d_col = cp.asarray(np.ascontiguousarray(col, dtype=np.int32))
    d_lookup = cp.asarray(np.ascontiguousarray(lookup, dtype=np.int32))
    d_cy = cp.asarray(np.ascontiguousarray(classes_y, dtype=np.int32))
    dense = cp.empty(n, dtype=cp.int32)
    joint = cp.zeros(int(K_x) * K_y, dtype=cp.int32)
    t = threads_for(K["densify"], n)
    K["densify"](((n + t - 1) // t,), (t,), (d_col, d_lookup, cp.int64(n), cp.int32(K_x), cp.int32(K_y), d_cy, dense, joint))
    px = cp.asarray(np.ascontiguousarray(freqs_dense_k, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    py = cp.asarray(np.ascontiguousarray(freqs_y, dtype=np.float64))
    out = cp.empty(1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    bd = threads_for(K["reduce"], int(K_x) * K_y)
    K["reduce"]((1,), (bd,), (joint, px, py, cp.int64(n), cp.int32(K_x), cp.int32(K_y), out), shared_mem=bd * 8)
    return float(out.get()[0]), dense.get()
