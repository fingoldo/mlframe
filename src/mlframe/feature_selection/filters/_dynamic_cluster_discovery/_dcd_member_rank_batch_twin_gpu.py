"""GPU twin of ``_mi_loop_parallel`` (``_dcd_member_rank_batch``): the unconditional ``I(X_j; Y)`` of every candidate column, with ``Y`` a set of columns.

``factors_data`` is ``(n, F)``, ``y`` is a list of column indices merged as a mixed-radix class (entropy does not depend on the labelling, so the host merge and this
one agree). Two launches. ``mixed_radix_y`` writes the merged class of every row. ``mi_loop_blocks`` runs one block per candidate: the candidate's joint table
with the merged Y classes is built in shared memory with integer atomics, and the block reduces ``sum c/n log(c n / (mx my))`` into a single value. The shared
table is sized from the largest candidate bin count times the Y class count; above 48 KB, or when the merged Y classes exceed ``2**20``, the function returns
``None`` so the caller keeps the host loop. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from .._twin_launch import threads_for
import threading

_SHARED_LIMIT = 48 * 1024
_MAX_Y_CLASSES = 1 << 20

# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
_SRC = r"""
extern "C" __global__ void mixed_radix_y(const int* __restrict__ fd, const long long ld, const long long n, const int* __restrict__ ycols, const int ny,
        const long long* __restrict__ strides, int* __restrict__ ycode)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    long long c = 0;
    for (int j = 0; j < ny; ++j) c += (long long)fd[r * ld + ycols[j]] * strides[j];
    ycode[r] = (int)c;
}

// coalescing-ok: one block per column reading the row-major matrix; timed against a transposed copy (n = 1000000, K = 8: 1.46 ms strided against 4.84 ms with the copy; K = 64: 27.2 against 38.9 ms)
extern "C" __global__ void mi_loop_blocks(const int* __restrict__ fd, const long long ld, const long long n, const int* __restrict__ cand,
        const int* __restrict__ nbins, const int* __restrict__ ycode, const int ky, const int nx_max, {ACC}* __restrict__ out)
{
    const int i = blockIdx.x;
    extern __shared__ unsigned char smem[];
    int* joint = (int*)smem;
    int* mx = joint + nx_max * ky;
    int* my = mx + nx_max;
    const int ints = nx_max * ky + nx_max + ky;
    {ACC}* part = ({ACC}*)(smem + (((size_t)ints * 4 + 7) & ~(size_t)7));
    const int tid = threadIdx.x, bd = blockDim.x;
    for (int c = tid; c < ints; c += bd) joint[c] = 0;
    __syncthreads();
    const int xi = cand[i];
    const int nbx = nbins[xi];
    for (long long r = tid; r < n; r += bd) {
        const int x = fd[r * ld + xi];
        const int c = ycode[r];
        atomicAdd(&joint[x * ky + c], 1);
        atomicAdd(&mx[x], 1);
        atomicAdd(&my[c], 1);
    }
    __syncthreads();
    const {ACC} nf = ({ACC})n;
    {ACC} acc = 0;
    for (int c = tid; c < nbx * ky; c += bd) {
        const int jc = joint[c];
        if (jc != 0) {
            const int a = c / ky, b = c - a * ky;
            acc += ({ACC})jc / nf * log(({ACC})jc * nf / (({ACC})mx[a] * ({ACC})my[b]));
        }
    }
    part[tid] = acc;
    __syncthreads();
    if (tid == 0) {
        {ACC} mi = 0;
        for (int t = 0; t < bd; ++t) mi += part[t];
        out[i] = mi;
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
            _MODULES[acc] = {"radix": mod.get_function("mixed_radix_y"), "loop": mod.get_function("mi_loop_blocks")}
        return _MODULES[acc]  # type: ignore[no-any-return]


def mi_loop_parallel_dev(factors_data: np.ndarray, cand_indices: np.ndarray, y: Sequence[int], factors_nbins: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``_mi_loop_parallel``: ``I(X_j; Y)`` in nats for each candidate column ``j``, or ``None`` without a usable device or beyond the shared-memory and class limits."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    d_fd = cp.ascontiguousarray(cp.asarray(factors_data, dtype=cp.int32))
    n, F = (int(v) for v in d_fd.shape)
    cand = np.ascontiguousarray(cand_indices, dtype=np.int32).ravel()
    ycols = np.ascontiguousarray(np.asarray(y, dtype=np.int32).ravel())
    nbins = np.ascontiguousarray(factors_nbins, dtype=np.int32).ravel()
    if cand.size == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    strides = np.ones(ycols.size, dtype=np.int64)
    for j in range(1, ycols.size):
        strides[j] = strides[j - 1] * int(nbins[ycols[j - 1]])
    ky = int(np.prod([int(nbins[c]) for c in ycols], dtype=np.int64))
    nx_max = int(nbins[cand].max())
    if ky > _MAX_Y_CLASSES or ky <= 0:
        return None
    shared = ((nx_max * ky + nx_max + ky) * 4 + 7) // 8 * 8
    # Intentional float64: the MI statistic is a score compared across candidates, kept at double precision
    K = _mods(cp, "double")
    bd = threads_for(K["loop"], int(n))
    shared += bd * 8
    if shared > _SHARED_LIMIT:
        return None
    d_ycols = cp.asarray(ycols)
    d_strides = cp.asarray(strides)
    ycode = cp.empty(n, dtype=cp.int32)
    t = threads_for(K["radix"], n)
    K["radix"](((n + t - 1) // t,), (t,), (d_fd, cp.int64(F), cp.int64(n), d_ycols, cp.int32(ycols.size), d_strides, ycode))
    out = cp.empty(cand.size, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    K["loop"]((cand.size,), (bd,), (d_fd, cp.int64(F), cp.int64(n), cp.asarray(cand), cp.asarray(nbins), ycode, cp.int32(ky), cp.int32(nx_max), out),
             shared_mem=shared)
    return out.get()  # type: ignore[no-any-return]
