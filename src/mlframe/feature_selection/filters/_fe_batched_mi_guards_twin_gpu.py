"""GPU twin of the range check of ``_fe_batched_mi_guards._assert_codes_in_range``: the minimum and maximum of an integer code column in one block.

Each thread scans its strided rows, the per-thread minima and maxima go to shared memory, and thread 0 reduces them. One launch, one read of two
integers. The raise on an out-of-range code stays with the caller. Returns ``None`` without CUDA.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void code_range(const long long* __restrict__ codes, const long long n, long long* __restrict__ out)
{
    extern __shared__ long long sh[];
    const int t = threadIdx.x, bd = blockDim.x;
    long long lo = 9223372036854775807LL, hi = -9223372036854775807LL - 1;
    for (long long i = t; i < n; i += bd) {
        const long long c = codes[i];
        lo = min(lo, c);
        hi = max(hi, c);
    }
    sh[t] = lo;
    sh[bd + t] = hi;
    __syncthreads();
    if (t == 0) {
        long long l = sh[0], h = sh[bd];
        for (int k = 1; k < bd; ++k) {
            l = min(l, sh[k]);
            h = max(h, sh[bd + k]);
        }
        out[0] = l;
        out[1] = h;
    }
}
"""

_MODULE: dict = {}


def _kernel(cp: Any) -> Any:
    """The range kernel, compiled once (integer codes, no type placeholder)."""
    if "k" not in _MODULE:
        _MODULE["k"] = cp.RawModule(code=_SRC, options=("--std=c++14",)).get_function("code_range")
    return _MODULE["k"]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def code_range_dev(codes: Any) -> "Optional[tuple[int, int]]":
    """Device twin of the min and max taken by ``_assert_codes_in_range``: ``(min, max)`` as ints of a non-empty code column, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    c = cp.ascontiguousarray(cp.asarray(codes, dtype=cp.int64).ravel())
    n = int(c.shape[0])
    if n == 0:
        raise ValueError("code_range_dev: empty code column")
    out = cp.zeros(2, dtype=cp.int64)
    kern = _kernel(cp)
    bd = threads_for(kern, n)
    kern((1,), (bd,), (c, cp.int64(n), out), shared_mem=2 * bd * 8)
    lo, hi = (int(v) for v in out.get())
    return lo, hi


__all__ = ["code_range_dev"]
