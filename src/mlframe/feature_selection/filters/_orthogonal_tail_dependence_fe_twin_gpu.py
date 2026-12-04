"""GPU twin of ``_orthogonal_tail_dependence_fe._tail_dep_columns_njit``: the floored upper and lower tail-dependence of every column against the rank-uniformised target.

The column ranks and the target ranks come from ``_gpu_bitonic_rank`` (one sort and one average rank per row). ``tail_counts`` is one block per column. Each element carries its average rank over the ``n + 1`` denominator, which is the host's uniform ``u`` for every element of a tie run, so the tail indicators are element-wise. The block counts six quantities: the upper and lower tail counts of the column and of the target, and the co-exceedance counts in each tail. Thread 0 then forms the two floored rates, clamps the larger at zero, and writes the column score.

The accumulator and the ranks follow the crit dtype ``real`` (``float`` or ``double``). The rank helper produces double ranks; they are cast to the crit dtype before the kernel, so the comparisons run at that precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_bitonic_rank import pad_rows, rank_rows, sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the ranks, the uniform values and the tail rates are compared at full precision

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

extern "C" __global__ void tail_counts(const acc_t* __restrict__ R, const acc_t* __restrict__ Rv, const int n, const int N, const acc_t q,
        acc_t* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    acc_t* red = (acc_t*)smem;
    const int c = blockIdx.x, tid = threadIdx.x, bd = blockDim.x;
    const acc_t hi = q;
    const acc_t lo = (acc_t)1 - q;
    const acc_t denom = (acc_t)1 - q;
    const acc_t np1 = (acc_t)n + (acc_t)1;
    const acc_t* rc = R + (long long)c * N;
    acc_t n_v_hi = 0, n_v_lo = 0, n_u_hi = 0, n_u_lo = 0, both_hi = 0, both_lo = 0;
    for (int i = tid; i < n; i += bd) {
        const acc_t v = Rv[i] / np1;
        const acc_t u = rc[i] / np1;
        const acc_t vh = v > hi ? (acc_t)1 : (acc_t)0;
        const acc_t vl = v < lo ? (acc_t)1 : (acc_t)0;
        const acc_t uh = u > hi ? (acc_t)1 : (acc_t)0;
        const acc_t ul = u < lo ? (acc_t)1 : (acc_t)0;
        n_v_hi += vh;
        n_v_lo += vl;
        n_u_hi += uh;
        n_u_lo += ul;
        both_hi += uh * vh;
        both_lo += ul * vl;
    }
    n_v_hi = block_sum(n_v_hi, red);
    n_v_lo = block_sum(n_v_lo, red);
    n_u_hi = block_sum(n_u_hi, red);
    n_u_lo = block_sum(n_u_lo, red);
    both_hi = block_sum(both_hi, red);
    both_lo = block_sum(both_lo, red);
    if (tid == 0) {
        const acc_t nn = (acc_t)n;
        const acc_t up = both_hi / nn / denom - (n_u_hi / nn) * (n_v_hi / nn) / denom;
        const acc_t low = both_lo / nn / denom - (n_u_lo / nn) * (n_v_lo / nn) / denom;
        const acc_t best = up > low ? up : low;
        out[c] = best > (acc_t)0 ? best : (acc_t)0;
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The tail-count kernel for the crit dtype ``real``, compiled once per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            mod = cp.RawModule(code=_SRC.replace("{ACC}", real), options=("--std=c++14",))
            _MODULES[real] = mod.get_function("tail_counts")
        return _MODULES[real]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def tail_dep_columns_dev(cols_rows: np.ndarray, y: np.ndarray, q: float = 0.95, real: str = "double") -> "np.ndarray | None":
    """Device twin of ``_tail_dep_columns_njit`` with the target ranked on the device: the floored tail dependence of every row of ``cols_rows`` (k, n).

    Returns zeros for ``n < 2``, for ``q`` that leaves no tail, or for no columns, as the host does; ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    dt_np = np.float32 if real == "float" else np.float64  # Intentional float64: the twin's statistic is compared with the host at double precision
    cols = np.asarray(cols_rows, dtype=np.float64)  # Intentional float64: the rank helper sorts and ranks in double
    k = cols.shape[0]
    out = np.zeros(k, dtype=dt_np)
    if cols.ndim != 2 or cols.shape[1] < 2 or (1.0 - q) <= 0.0 or k == 0:
        return out
    n = cols.shape[1]
    M, lens, N = pad_rows(cp, list(cols))
    orig = M.copy()
    sort_rows(cp, M, N)
    R = rank_rows(cp, M, orig, lens, N)
    My, ly, Ny = pad_rows(cp, [np.asarray(y, dtype=np.float64).ravel()])  # Intentional float64: the rank helper sorts and ranks in double
    oy = My.copy()
    sort_rows(cp, My, Ny)
    Rv = rank_rows(cp, My, oy, ly, Ny)
    dt = cp.float32 if real == "float" else cp.float64  # Intentional float64: the twin's statistic is compared with the host at double precision
    R = R.astype(dt)
    Rv = Rv.astype(dt)
    K = _kernel(cp, real)
    bd = _block(threads_for(K, n))
    dev_out = cp.zeros(k, dtype=dt)
    K((k,), (bd,), (R, Rv[0], cp.int32(n), cp.int32(N), dt(q), dev_out), shared_mem=np.dtype(dt_np).itemsize * bd)
    return dev_out.get()  # type: ignore[no-any-return]
