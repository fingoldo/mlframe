"""GPU twin of ``_jmim_scorer.jmim_score``: the JMIM score of one candidate, the minimum over the selected columns of ``I((X, Z); Y)``.

Kernel ``joint_mi_3d``: one block per (candidate, selected column) pair builds the ``K_x x K_z x K_y`` count cube in shared memory with integer
atomics, then thread 0 reduces the plug-in MI over the composite ``(x, z)`` against ``y`` in double precision, the host's ``_joint_mi_3d_njit``
arithmetic. The cube must fit in 48 KB of shared memory, otherwise ``None`` is returned. The host still validates codes and cardinalities first.
Block size from ``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void joint_mi_3d(const int* __restrict__ x, const int* __restrict__ z, const int* __restrict__ y, const long long n,
        const int K_x, const int K_z, const int K_y, {ACC}* __restrict__ out)
{
    extern __shared__ int cube[];
    const int cells = K_x * K_z * K_y;
    for (int idx = threadIdx.x; idx < cells; idx += blockDim.x) cube[idx] = 0;
    __syncthreads();
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const int comp = x[i] * K_z + z[i];
        atomicAdd(&cube[comp * K_y + y[i]], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int K_xz = K_x * K_z;
        const {ACC} inv_n = ({ACC})1 / ({ACC})n;
        {ACC} mi = 0;
        for (int c = 0; c < K_xz; ++c) {
            {ACC} pc = 0;
            for (int b = 0; b < K_y; ++b) pc += ({ACC})cube[c * K_y + b];
            if (pc == 0) continue;
            for (int b = 0; b < K_y; ++b) {
                const int cnt = cube[c * K_y + b];
                if (cnt == 0) continue;
                {ACC} py = 0;
                for (int c2 = 0; c2 < K_xz; ++c2) py += ({ACC})cube[c2 * K_y + b];
                const {ACC} pj = ({ACC})cnt * inv_n;
                const {ACC} denom = (pc * inv_n) * (py * inv_n);
                if (denom > 0) mi += pj * log(pj / denom);
            }
        }
        out[0] = mi;
    }
}
"""

_MODULES: dict = {}
_SHARED_LIMIT = 48 * 1024


def _kernel(cp: Any) -> Any:
    """The joint MI kernel, compiled once for double precision."""
    if "jmi" not in _MODULES:
        # Intentional float64: the plug-in MI accumulator is double precision, as the host njit path is
        _MODULES["jmi"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("joint_mi_3d")
    return _MODULES["jmi"]


def _joint_mi(cp: Any, kern: Any, x: np.ndarray, z: np.ndarray, y: np.ndarray, K_x: int, K_z: int, K_y: int) -> float:
    """``I((X, Z); Y)`` by one launch of the kernel for the given code arrays."""
    n = x.size
    out = cp.zeros(1, dtype=cp.float64)
    t = threads_for(kern, n)
    kern((1,), (t,), (cp.asarray(x), cp.asarray(z), cp.asarray(y), cp.int64(n), cp.int32(K_x), cp.int32(K_z), cp.int32(K_y), out),
         shared_mem=K_x * K_z * K_y * 4)
    return float(out.get()[0])


def jmim_score_dev(x_cand: np.ndarray, selected_cols: list, y: np.ndarray, nbins_x: int, nbins_selected: list, nbins_y: int) -> "float | None":
    """Device twin of ``jmim_score``: the JMIM score, or ``None`` without a usable device or when a cube exceeds shared memory."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    kern = _kernel(cp)
    x = np.ascontiguousarray(x_cand, dtype=np.int32)
    yi = np.ascontiguousarray(y, dtype=np.int32)
    K_x, K_y = int(nbins_x), int(nbins_y)
    if not selected_cols:
        if K_x * K_y * 4 > _SHARED_LIMIT:
            return None
        return max(0.0, _joint_mi(cp, kern, x, np.zeros(x.size, dtype=np.int32), yi, K_x, 1, K_y))
    best = float("inf")
    for col_j, nb in zip(selected_cols, nbins_selected):
        K_z = int(nb)
        if K_x * K_z * K_y * 4 > _SHARED_LIMIT:
            return None
        mi = _joint_mi(cp, kern, x, np.ascontiguousarray(col_j, dtype=np.int32), yi, K_x, K_z, K_y)
        best = min(best, mi)
    return max(0.0, best)
