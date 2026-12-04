"""GPU twin of the range check of ``_fe_batched_mi_guards._assert_codes_in_range``: the minimum and maximum of an integer code column.

Each thread of a grid-stride launch scans its strided rows, the per-thread minima and maxima go to shared memory, thread 0 of every block folds them into the result with an
integer ``atomicMin`` / ``atomicMax`` (exact, so the order of the blocks cannot change the answer). One launch, one read of two integers. The raise on an out-of-range code stays with the caller. Returns ``None`` without CUDA.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.

Criterion dtype: none, the kernel is integer-only (no float operand, so no ``crit_float_dtype`` choice applies).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._twin_launch import threads_for
import threading

#: Blocks of the range launch: enough to fill the card, few enough that the per-block atomics stay negligible.
_MAX_BLOCKS = 256

_SRC = r"""
extern "C" __global__ void code_range(const {XT}* __restrict__ codes, const long long n, long long* __restrict__ out)
{
    extern __shared__ long long sh[];
    const int t = threadIdx.x, bd = blockDim.x;
    long long lo = 9223372036854775807LL, hi = -9223372036854775807LL - 1;
    for (long long i = (long long)blockIdx.x * bd + t; i < n; i += (long long)gridDim.x * bd) {
        const {XT} c = codes[i];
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
        atomicMin(&out[0], l);
        atomicMax(&out[1], h);
    }
}
"""

_MODULE: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The range kernel, compiled once (integer codes, no type placeholder)."""
    with _CACHE_LOCK:
        if "k" not in _MODULE:
            _MODULE["k"] = cp.RawModule(code=_SRC.replace("{XT}", "long long"), options=("--std=c++14",)).get_function("code_range")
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
    out = cp.asarray(np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], dtype=np.int64))  # the identities of min and max: every block folds its range in with an exact integer atomic
    kern = _kernel(cp)
    bd = threads_for(kern, n)
    blocks = int(max(1, min(_MAX_BLOCKS, (n + 4 * bd - 1) // (4 * bd))))
    kern((blocks,), (bd,), (c, cp.int64(n), out), shared_mem=2 * bd * 8)
    lo, hi = (int(v) for v in out.get())
    return lo, hi


__all__ = ["code_range_dev"]
