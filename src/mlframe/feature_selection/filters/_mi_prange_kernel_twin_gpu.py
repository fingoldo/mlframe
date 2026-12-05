"""GPU twin of the per-permutation MI of ``_mi_prange_kernel.parallel_mi_prange``: one block per permutation, the same LCG Fisher-Yates on the
class array, the joint counts in shared memory and the MI (or SU) of the shuffled labels, all in one launch.

Grid over permutations: block ``b`` handles permutations ``b, b + G, b + 2G, ...`` (``G = min(npermutations, 64)``), each with its own row of a global
scratch matrix for the shuffled labels. The shuffle itself is the sequential recurrence of the host kernel (one thread per block, so the stream and
therefore the counts are bit-identical to the host generator); the copy, the histogram and the reduction are block-parallel. The test statistic is
compared with ``original_mi`` on the device and only the failure count and the per-permutation statistics come back.

Type-generic source: ``{REAL}`` is the value type; only ``"double"`` is compiled, because the statistic is compared with the observed value at double
precision. Block size comes from ``threads_for``, rounded down to a power of two for the tree reduction. The Miller-Madow and Chao-Shen corrections have no
device form here, so the entry point returns ``None`` for them. Returns ``None`` without a usable CUDA device, for empty inputs or for labels outside
their marginal ranges.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_MASK64 = (1 << 64) - 1
_MAX_GRID = 64
_SHARED_LIMIT = 48 * 1024

_SRC = r"""
extern "C" __global__ void parallel_mi_prange_perm(const int* __restrict__ cx, const {REAL}* __restrict__ px,
        const int* __restrict__ cy0, const {REAL}* __restrict__ py, const long long n, const int nx, const int ny,
        const unsigned long long base_seed, const int npermutations, const {REAL} original_mi, const int use_su,
        int* __restrict__ scratch, {REAL}* __restrict__ stat_out, int* __restrict__ nfailed)
{
    extern __shared__ unsigned char smem[];
    const int tid = threadIdx.x, bd = blockDim.x;
    const int cells = nx * ny;
    int* cnt = (int*)smem;
    {REAL}* red = ({REAL}*)(smem + (((size_t)cells * sizeof(int) + 7) / 8) * 8);
    int* row = scratch + (long long)blockIdx.x * n;
    // Intentional float64: the MI and SU sums are compared with original_mi at double precision, so the reduction is kept in double
    for (int p = blockIdx.x; p < npermutations; p += gridDim.x) {
        for (long long i = tid; i < n; i += bd) row[i] = cy0[i];
        for (int c = tid; c < cells; c += bd) cnt[c] = 0;
        __syncthreads();
        if (tid == 0) {
            unsigned long long state = base_seed * 2654435761ULL + (unsigned long long)(p + 1);
            for (long long j = n - 1; j > 0; --j) {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                const long long k = (long long)((state >> 33) % (unsigned long long)(j + 1));
                const int tmp = row[j];
                row[j] = row[k];
                row[k] = tmp;
            }
        }
        __syncthreads();
        for (long long i = tid; i < n; i += bd) atomicAdd(&cnt[cx[i] * ny + row[i]], 1);
        __syncthreads();
        const {REAL} inv_n = ({REAL})1 / ({REAL})n;
        {REAL} part = 0;
        for (int c = tid; c < cells; c += bd) {
            const int jc = cnt[c];
            if (jc != 0) {
                const int i = c / ny;
                const int j = c - i * ny;
                const {REAL} jf = ({REAL})jc * inv_n;
                part += jf * log(jf / (px[i] * py[j]));
            }
        }
        red[tid] = part;
        __syncthreads();
        for (int s = bd / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            {REAL} stat = red[0];
            if (use_su) {
                // Intentional float64: the marginal entropies and the SU ratio are kept in double, as the host computes them
                {REAL} h_x = 0, h_y = 0;
                for (int i = 0; i < nx; ++i) if (px[i] > 0) h_x -= px[i] * log(px[i]);
                for (int j = 0; j < ny; ++j) if (py[j] > 0) h_y -= py[j] * log(py[j]);
                const {REAL} denom = h_x + h_y;
                if (denom <= ({REAL})1e-12) stat = 0;
                else {
                    if (stat < 0) stat = 0;
                    stat = ({REAL})2 * stat / denom;
                }
            }
            stat_out[p] = stat;
            if (stat >= original_mi) atomicAdd(nfailed, 1);
        }
        __syncthreads();
    }
}
"""

_MODULE: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The fused permutation-MI kernel, compiled once (double only, see the module docstring)."""
    with _CACHE_LOCK:
        if "k" not in _MODULE:
            # Intentional float64: the only compiled type, since the statistic is compared at double precision
            mod = cp.RawModule(code=_SRC.replace("{REAL}", "double"), options=("--std=c++14",))
            _MODULE["k"] = mod.get_function("parallel_mi_prange_perm")
        return _MODULE["k"]


def _block(threads: int) -> int:
    """The largest power of two not above ``threads``."""
    b = 1
    while b * 2 <= max(1, threads):
        b *= 2
    return b


def parallel_mi_prange_dev(classes_x: np.ndarray, freqs_x: np.ndarray, classes_y: np.ndarray, freqs_y: np.ndarray, npermutations: int,
                           original_mi: float, base_seed: int, use_su: bool = False, use_mm: bool = False, use_cs: bool = False,
                           return_stats: bool = False) -> "tuple | None":
    """Device twin of ``parallel_mi_prange``: ``(nfailed, npermutations)``, plus the ``(npermutations,)`` statistics when ``return_stats``.

    ``None`` without a usable CUDA device, for the Miller-Madow and Chao-Shen branches, for empty inputs, for labels outside their marginal ranges, or when
    the joint table does not fit the shared-memory budget."""
    if use_mm or use_cs:
        return None
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    npermutations = int(npermutations)
    if npermutations == 0:
        return (0, 0, np.empty(0, dtype=np.float64)) if return_stats else (0, 0)  # Intentional float64: the twin's statistic is compared with the host at double precision
    import cupy as cp

    cx = cp.ascontiguousarray(cp.asarray(classes_x, dtype=cp.int32))
    cy = cp.ascontiguousarray(cp.asarray(classes_y, dtype=cp.int32))
    # Intentional float64: the statistic is compared with the observed value at double precision
    fx = cp.ascontiguousarray(cp.asarray(freqs_x, dtype=cp.float64))
    fy = cp.ascontiguousarray(cp.asarray(freqs_y, dtype=cp.float64))  # Intentional float64: same reason as fx
    n, nx, ny = int(cy.shape[0]), int(fx.shape[0]), int(fy.shape[0])
    if n == 0 or nx == 0 or ny == 0 or int(cx.shape[0]) != n:
        return None
    if int(cx.min()) < 0 or int(cx.max()) >= nx or int(cy.min()) < 0 or int(cy.max()) >= ny:
        return None
    cells = nx * ny
    k = _kernel(cp)
    bd = _block(threads_for(k, n))
    shared = ((cells * 4 + 7) // 8) * 8 + bd * 8
    if shared > _SHARED_LIMIT:
        return None
    G = min(npermutations, _MAX_GRID)
    scratch = cp.empty((G, n), dtype=cp.int32)
    stat_out = cp.zeros(npermutations, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    nfailed = cp.zeros(1, dtype=cp.int32)
    k((G,), (bd,), (cx, fx, cy, fy, cp.int64(n), cp.int32(nx), cp.int32(ny),
                    cp.uint64(int(base_seed) & _MASK64), cp.int32(npermutations), cp.float64(float(original_mi)),  # Intentional float64: the twin's statistic is compared with the host at double precision
                    cp.int32(1 if use_su else 0), scratch, stat_out, nfailed), shared_mem=shared)
    n_failed = int(nfailed.get()[0])
    if return_stats:
        return n_failed, npermutations, stat_out.get()
    return n_failed, npermutations


__all__ = ["parallel_mi_prange_dev"]
