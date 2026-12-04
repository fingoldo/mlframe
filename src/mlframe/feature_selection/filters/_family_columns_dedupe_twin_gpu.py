"""GPU twin of ``_family_columns_dedupe._partition_hashes``: an FNV-1a hash of the first-appearance relabelling of every row of ``cols`` (K, n).

One thread per column. The thread relabels its column's codes in order of first appearance, in a private slice of a device scratch table of
``K * n_codes`` int64 (the caller sizes ``n_codes`` as the number of code values), and folds the labels into a 64-bit FNV-1a hash. Columns with the
same partition get the same hash. Returns ``None`` without CUDA.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for
import threading

# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
_SRC = r"""
// coalescing-ok: one thread per column walks its own column once; a column-major copy is the same layout the caller already supplies
extern "C" __global__ void partition_hashes(const long long* __restrict__ cols, const long long K, const long long n, const long long n_codes,
        long long* __restrict__ label, unsigned long long* __restrict__ out)
{
    const long long j = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= K) return;
    long long* lab = label + j * n_codes;
    for (long long c = 0; c < n_codes; ++c) lab[c] = -1;
    long long nxt = 0;
    unsigned long long h = 14695981039346656037ULL;
    for (long long i = 0; i < n; ++i) {
        const long long c = cols[j * n + i];
        if (lab[c] < 0) { lab[c] = nxt; nxt += 1; }
        h = (h ^ (unsigned long long)lab[c]) * 1099511628211ULL;
    }
    out[j] = h;
}
"""

_MODULE: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The partition-hash kernel, compiled once (integer codes, no type placeholder)."""
    with _CACHE_LOCK:
        if "k" not in _MODULE:
            _MODULE["k"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("partition_hashes")
        return _MODULE["k"]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def partition_hashes_dev(cols: Any, n_codes: int) -> "Optional[Any]":
    """Device twin of ``_partition_hashes(cols, n_codes)``: a uint64 device vector of length K, or ``None`` without CUDA.

    ``cols`` is ``(K, n)`` with codes in ``[0, n_codes)``. The scratch table holds ``K * n_codes`` int64 words on the device.
    """
    if not _cuda_available():
        return None
    import cupy as cp

    A = cp.ascontiguousarray(cp.asarray(cols, dtype=cp.int64))
    K, n = int(A.shape[0]), int(A.shape[1])
    out = cp.zeros(K, dtype=cp.uint64)
    if K == 0:
        return out
    label = cp.empty(K * int(n_codes), dtype=cp.int64)
    kern = _kernel(cp)
    bd = threads_for(kern, K)
    kern(((K + bd - 1) // bd,), (bd,), (A, cp.int64(K), cp.int64(n), cp.int64(int(n_codes)), label, out))
    return out


__all__ = ["partition_hashes_dev"]
