"""GPU twin of ``_cat_kway_materialize.scatter_factorize_lookup``: scatter of post-prune class ids into the pre-prune joint-code lookup; rows with the same code carry the same class, so the write order does not matter.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``.
"""

from __future__ import annotations

from typing import Any

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
__device__ {ACC} blk_sum({ACC} v, {ACC}* red)
{
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    red[tid] = v;
    __syncthreads();
    int p = 1;
    while (p * 2 <= bd) p *= 2;
    if (tid + p < bd) red[tid] += red[tid + p];
    __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const {ACC} r = red[0];
    __syncthreads();
    return r;
}

// coalescing-ok: one thread per row of a row-major matrix built for this call; a copy made for one call costs more than the strided read (twin_wiring_candidates.md, strided-read table); a shared column-major copy is read by joint_counts_cm
extern "C" __global__ void scatter_factorize_lookup(const long long* f, const long long n, const int C, const int ia, const int ib, const long long nbins_a, const long long nbins_b, const long long* cls, long long* lookup, int* err)
{
    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += (long long)gridDim.x * blockDim.x) {
        const long long code = f[r * (long long)C + ia] + f[r * (long long)C + ib] * (long long)nbins_a;
        if (code >= 0 && code < (long long)nbins_a * nbins_b) lookup[code] = cls[r];
        else err[0] = 1;
    }
}

"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, name: str) -> Any:
    """The fused kernel compiled once; ``{REAL}`` and ``{ACC}`` are double on every device."""
    with _CACHE_LOCK:
        if name not in _MODULES:
            code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
            _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
        return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """Return True when CuPy reports at least one CUDA device; any error while querying the runtime counts as no device."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def scatter_factorize_lookup_dev(factors_data, idx_a, idx_b, nbins_a, nbins_b, classes_pair_post):
    """Scatter the post-prune class id of each row into a flat ``nbins_a * nbins_b`` lookup indexed by its joint code.

    The joint code of a row is built from the factor columns ``idx_a`` and ``idx_b``. Cells no row reaches keep -1.
    Returns a host int64 array, or None when CuPy or a CUDA device is unavailable.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    f = cp.ascontiguousarray(cp.asarray(factors_data, dtype=cp.int64))
    n, C = int(f.shape[0]), int(f.shape[1])
    cls = cp.ascontiguousarray(cp.asarray(classes_pair_post, dtype=cp.int64))
    lookup = cp.full(int(nbins_a) * int(nbins_b), -1, dtype=cp.int64)
    err = cp.zeros(1, dtype=cp.int32)
    if n == 0:
        return lookup.get()
    kernel = _kernel(cp, "scatter_factorize_lookup")
    threads = threads_for(kernel, n)
    kernel(((n + threads - 1) // threads,), (threads,),
           (f.ravel(), cp.int64(n), cp.int32(C), cp.int32(int(idx_a)), cp.int32(int(idx_b)), cp.int64(int(nbins_a)), cp.int64(int(nbins_b)), cls, lookup, err))
    if int(err.get()[0]):
        raise ValueError("scatter_factorize_lookup: a combined code is outside the lookup table (codes built for different bin counts?)")
    return lookup.get()


__all__ = ["scatter_factorize_lookup_dev"]
