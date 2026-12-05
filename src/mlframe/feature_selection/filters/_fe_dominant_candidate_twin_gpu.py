"""GPU twin of ``_fe_dominant_candidate._entropy_and_bias``: ``(H(y), bias of the plug-in MI)`` of non-negative integer target codes, in nats.

Two fused kernels. ``code_hist`` takes one thread per row and counts the codes with integer atomics (exact). ``entropy_bias_{REAL}`` takes one
block over the code slots: each thread sums ``-p log p`` and counts the occupied slots, the block is reduced sequentially by thread 0, and the
bias ``(n_bins - 1) * (occupied - 1) / (2 n)`` is written with the entropy. Returns ``None`` without CUDA.

Type-generic source: ``{REAL}`` is the accumulator type of the entropy, one compiled module per type.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it. The count table is one row per code value.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void code_hist(const long long* __restrict__ codes, const long long n, unsigned long long* __restrict__ counts)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    atomicAdd(&counts[codes[i]], 1ULL);
}

__device__ {REAL} block_sum({REAL} x, {REAL}* sh)
{
    const int t = threadIdx.x;
    sh[t] = x;
    __syncthreads();
    if (t == 0) {
        {REAL} s = ({REAL})0;
        for (int k = 0; k < (int)blockDim.x; ++k) s += sh[k];
        sh[0] = s;
    }
    __syncthreads();
    const {REAL} r = sh[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void entropy_bias_{REAL}(const unsigned long long* __restrict__ counts, const long long K, const long long n,
        const long long n_bins, {REAL}* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    {REAL}* sh = ({REAL}*)smem;
    const int t = threadIdx.x, bd = blockDim.x;
    const {REAL} inv_n = ({REAL})1 / ({REAL})n;
    {REAL} h = 0, nz = 0;
    for (long long k = t; k < K; k += bd) {
        const unsigned long long c = counts[k];
        if (c > 0ULL) {
            const {REAL} p = ({REAL})c * inv_n;
            h -= p * log(p);
            nz += 1;
        }
    }
    h = block_sum(h, sh);
    nz = block_sum(nz, sh);
    if (t == 0) {
        out[0] = h;
        out[1] = ({REAL})(n_bins - 1) * (nz - 1) / (({REAL})2 * ({REAL})n);
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> "tuple[Any, Any]":
    """``(code_hist, entropy_bias)`` compiled for ``real`` (``"double"`` or ``"float"``)."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function("code_hist"), mod.get_function(f"entropy_bias_{real}"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def entropy_and_bias_dev(codes: Any, n_bins: int = 64, real: str = "double") -> "Optional[tuple[float, float]]":
    """Device twin of ``_entropy_and_bias(codes)``: ``(H, bias)`` in nats as floats, or ``None`` without CUDA. ``n_bins`` is the bin count of the bias term."""
    if not _cuda_available():
        return None
    import cupy as cp

    hist_k, ent_k = _kernels(cp, real)
    c = cp.ascontiguousarray(cp.asarray(codes, dtype=cp.int64).ravel())
    n = int(c.shape[0])
    if n == 0:
        raise ValueError("entropy_and_bias_dev: no codes")
    K = int(c.max()) + 1
    counts = cp.zeros(K, dtype=cp.uint64)
    bd = threads_for(hist_k, n)
    hist_k(((n + bd - 1) // bd,), (bd,), (c, cp.int64(n), counts))
    dt = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    out = cp.zeros(2, dtype=dt)
    bd = threads_for(ent_k, K)
    ent_k((1,), (bd,), (counts, cp.int64(K), cp.int64(n), cp.int64(int(n_bins)), out), shared_mem=bd * np.dtype(dt).itemsize)
    h, bias = (float(v) for v in out.get())
    return h, bias


__all__ = ["entropy_and_bias_dev"]
