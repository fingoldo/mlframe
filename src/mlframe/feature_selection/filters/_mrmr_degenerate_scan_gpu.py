"""Device scan of the degenerate-column audit: the NaN count, the finite count, the min and max of the non-NaN values and a row-keyed content hash of every column of a row-major
``(n, m)`` device block in ONE pass.

Win axis: the audit scanned each column on the host (an all-NaN test, a constant test, a finite count and an xxh3 hash of its bytes, four passes per column, 0.35 to 0.5 s of a
100000 x 500 fit's start with the device idle, plus the first dispatch of four numba kernels) and then uploaded the same columns for the Gram matrix. Here the columns come from the
frame store (uploaded once per fit, read again by the later stages), one launch yields the five statistics of every column, and the Gram matrix is built from the same matrix.

The verdicts equal the host scan's: a column is ``all_nan`` when every entry is NaN, ``constant`` when its non-NaN entries are non-empty and equal (``min == max``: ``0.0`` and ``-0.0``
compare equal there as in the host kernel, ``+inf`` and ``-inf`` differ), a numeric candidate when it holds two finite values. Duplicates: the host compared xxh3 keys of the bytes; the
device hash is the wrapping sum over rows of ``splitmix64(bits ^ row * golden)``, and two columns of equal hash are confirmed by a bitwise compare on the device, so a hash collision
can never report a duplicate (bit-identical columns, NaN payloads included, as the byte hash). ``audit_stats_host`` is the host twin (numba, the same hash).

Block: 32 columns x 8 row lanes (a warp reads 32 consecutive columns of one row), the grid's y spreads the row chunks; each chunk writes its partial statistics and one finishing
launch folds the chunks (counts and hash sums are exact integers, min and max are order-free, so the result does not depend on the geometry).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import numpy as np
from numba import njit, prange

from ._raw_module_cache import RawModuleCache

logger = logging.getLogger(__name__)

DEFAULT_ROWS_PER_CHUNK = 8192

_GOLDEN = 0x9E3779B97F4A7C15

_SRC = r"""
__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

extern "C" __global__ void __launch_bounds__(256) col_audit_fused(const {REAL}* __restrict__ M, const long long n, const int m, const long long rows_per_chunk,
                                                                   long long* __restrict__ cnt_part, {REAL}* __restrict__ ext_part, unsigned long long* __restrict__ hash_part) {
    // cnt_part[(chunk * m + col) * 2 + {0, 1}] = NaN count, finite count; ext_part[... + {0, 1}] = min, max of the non-NaN values; hash_part[chunk * m + col] = hash sum of the chunk's rows
    __shared__ long long sh_nan[8][33];
    __shared__ long long sh_fin[8][33];
    __shared__ {REAL} sh_lo[8][33];
    __shared__ {REAL} sh_hi[8][33];
    __shared__ unsigned long long sh_h[8][33];
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int ly = threadIdx.y;
    const long long start = (long long)blockIdx.y * rows_per_chunk;
    long long stop = start + rows_per_chunk;
    if (stop > n) stop = n;
    long long n_nan = 0, n_fin = 0;
    {REAL} lo = {INF}, hi = -{INF};
    unsigned long long h = 0ULL;
    if (col < m) {
        const {REAL}* __restrict__ q = M + (start + ly) * (long long)m + col;
        const long long step = 8LL * (long long)m;
        #pragma unroll 4
        for (long long i = start + ly; i < stop; i += 8) {
            const {REAL} v = *q;
            q += step;
            const unsigned long long bits = (unsigned long long){BITS}(v);
            h += mix64(bits ^ ((unsigned long long)i * 0x9E3779B97F4A7C15ULL));
            if (v != v) { ++n_nan; continue; }
            n_fin += isfinite(v) ? 1 : 0;
            lo = v < lo ? v : lo;
            hi = v > hi ? v : hi;
        }
    }
    sh_nan[ly][threadIdx.x] = n_nan; sh_fin[ly][threadIdx.x] = n_fin;
    sh_lo[ly][threadIdx.x] = lo; sh_hi[ly][threadIdx.x] = hi; sh_h[ly][threadIdx.x] = h;
    __syncthreads();
    if (ly == 0 && col < m) {
        for (int l = 1; l < 8; ++l) {
            n_nan += sh_nan[l][threadIdx.x]; n_fin += sh_fin[l][threadIdx.x]; h += sh_h[l][threadIdx.x];
            const {REAL} a = sh_lo[l][threadIdx.x], b = sh_hi[l][threadIdx.x];
            lo = a < lo ? a : lo; hi = b > hi ? b : hi;
        }
        const long long o = (long long)blockIdx.y * m + col;
        cnt_part[o * 2] = n_nan; cnt_part[o * 2 + 1] = n_fin;
        ext_part[o * 2] = lo; ext_part[o * 2 + 1] = hi;
        hash_part[o] = h;
    }
}

extern "C" __global__ void col_audit_finish(const long long* __restrict__ cnt_part, const {REAL}* __restrict__ ext_part, const unsigned long long* __restrict__ hash_part,
                                            const int chunks, const int m, long long* __restrict__ cnt_out, {REAL}* __restrict__ ext_out, unsigned long long* __restrict__ hash_out) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= m) return;
    long long n_nan = 0, n_fin = 0;
    {REAL} lo = {INF}, hi = -{INF};
    unsigned long long h = 0ULL;
    for (int c = 0; c < chunks; ++c) {
        const long long o = (long long)c * m + col;
        n_nan += cnt_part[o * 2]; n_fin += cnt_part[o * 2 + 1]; h += hash_part[o];
        const {REAL} a = ext_part[o * 2], b = ext_part[o * 2 + 1];
        lo = a < lo ? a : lo; hi = b > hi ? b : hi;
    }
    cnt_out[col * 2] = n_nan; cnt_out[col * 2 + 1] = n_fin;
    ext_out[col * 2] = lo; ext_out[col * 2 + 1] = hi;
    hash_out[col] = h;
}
"""

_TYPES = {
    "float": ("__int_as_float(0x7f800000)", "__float_as_uint"),
    "double": ("__longlong_as_double(0x7ff0000000000000LL)", "__double_as_longlong"),
}
_MODULES: dict = {}
_MODULES_LOCK = threading.Lock()  # concurrent fits compile a module once: the get-or-create runs under it


def _module(cp: Any, real: str) -> Any:
    """The compiled module of the element type ``real`` (``float`` or ``double``)."""
    with _MODULES_LOCK:
        mod = _MODULES.get(real)
        if mod is None:
            inf, bits = _TYPES[real]
            mod = _MODULES[real] = RawModuleCache(_SRC.replace("{REAL}", real).replace("{INF}", inf).replace("{BITS}", bits))
    return mod.get(cp)


def kernel(cp: Any, real: Any) -> Any:
    """``col_audit_fused`` for values of dtype ``real`` (the register-pressure registry compiles it per dtype)."""
    return _module(cp, "float" if np.dtype(real) == np.float32 else "double").get_function("col_audit_fused")


def _rows_per_chunk(n: int, m: int) -> int:
    """The row-chunk height: ``MLFRAME_DEGENERATE_SCAN_ROWS`` forces one, else the kernel-tuning cache, else the default."""
    env = os.environ.get("MLFRAME_DEGENERATE_SCAN_ROWS", "").strip()
    if env:
        return int(env)
    try:
        from ._mrmr_degenerate_scan_ktc import tuned_rows_per_chunk

        got = tuned_rows_per_chunk(n, m)
        if got is not None:
            return got
    except Exception as _silent_exc:  # the cache is advisory: an unreadable entry keeps the default
        logger.debug("_mrmr_degenerate_scan_gpu: kernel-tuning lookup failed (%r); the default chunk height is used", _silent_exc)
    return DEFAULT_ROWS_PER_CHUNK


def audit_stats(cp: Any, M: Any, *, rows_per_chunk: "int | None" = None) -> tuple:
    """``(n_nan int64, n_finite int64, min, max, hash uint64)`` of the columns of the C-contiguous float32 / double ``(n, m)`` device block ``M``, as device arrays."""
    if M.ndim != 2 or not M.flags.c_contiguous:
        M = cp.ascontiguousarray(M.reshape(M.shape[0], -1))
    # Intentional float64: dispatch on the two value types the kernel is rendered for, not a cast
    if M.dtype not in (cp.float32, cp.float64):
        # Intentional float64: dispatch on the two value types the kernel is rendered for, not a cast
        raise TypeError(f"audit_stats takes float32 or float64 blocks, not {M.dtype}")
    n, m = int(M.shape[0]), int(M.shape[1])
    real = "float" if M.dtype == cp.float32 else "double"
    rows = max(8, int(rows_per_chunk if rows_per_chunk is not None else _rows_per_chunk(n, m)))
    chunks = max(1, (n + rows - 1) // rows)
    module = _module(cp, real)
    cnt_part = cp.empty((chunks, m, 2), dtype=cp.int64)
    ext_part = cp.empty((chunks, m, 2), dtype=M.dtype)
    hash_part = cp.empty((chunks, m), dtype=cp.uint64)
    module.get_function("col_audit_fused")(
        ((m + 31) // 32, chunks), (32, 8), (M, np.int64(n), np.int32(m), np.int64(rows), cnt_part, ext_part, hash_part)
    )  # launch-ok: the 2-D block is the tile the kernel is written for
    cnt = cp.empty((m, 2), dtype=cp.int64)
    ext = cp.empty((m, 2), dtype=M.dtype)
    hsh = cp.empty(m, dtype=cp.uint64)
    module.get_function("col_audit_finish")(
        ((m + 127) // 128,), (128,), (cnt_part, ext_part, hash_part, np.int32(chunks), np.int32(m), cnt, ext, hsh)
    )  # launch-ok: one thread per column
    return cnt[:, 0], cnt[:, 1], ext[:, 0], ext[:, 1], hsh


@njit(cache=True, nogil=True, inline="always")
def _mix64(z: np.uint64) -> np.uint64:
    """splitmix64's finaliser (the device ``mix64``)."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    out: np.uint64 = z ^ (z >> np.uint64(31))
    return out


@njit(cache=True, nogil=True, parallel=True)
def _audit_stats_njit(bits: np.ndarray, vals: np.ndarray, n_nan: np.ndarray, n_fin: np.ndarray, lo: np.ndarray, hi: np.ndarray, hsh: np.ndarray) -> None:
    """The five statistics of every column of the row-major ``vals`` (``bits`` is the same block viewed as unsigned integers of its width)."""
    n, m = vals.shape
    gold = np.uint64(_GOLDEN)
    for j in prange(m):
        c_nan = 0
        c_fin = 0
        a = np.inf
        b = -np.inf
        h = np.uint64(0)
        for i in range(n):
            v = vals[i, j]
            h += _mix64(np.uint64(bits[i, j]) ^ (np.uint64(i) * gold))
            if v != v:
                c_nan += 1
                continue
            if np.isfinite(v):
                c_fin += 1
            if v < a:
                a = v
            if v > b:
                b = v
        n_nan[j] = c_nan
        n_fin[j] = c_fin
        lo[j] = a
        hi[j] = b
        hsh[j] = h


def audit_stats_host(M: np.ndarray) -> tuple:
    """Host twin of :func:`audit_stats`: the same five statistics (the same hash) of the columns of the float32 / double ``(n, m)`` array."""
    a = np.ascontiguousarray(M)
    m = a.shape[1]
    bits = a.view(np.uint32 if a.dtype == np.float32 else np.uint64)
    n_nan = np.empty(m, dtype=np.int64)
    n_fin = np.empty(m, dtype=np.int64)
    lo = np.empty(m, dtype=a.dtype)
    hi = np.empty(m, dtype=a.dtype)
    hsh = np.empty(m, dtype=np.uint64)
    _audit_stats_njit(bits, a, n_nan, n_fin, lo, hi, hsh)
    return n_nan, n_fin, lo, hi, hsh


def device_audit(X: Any, dtype: Any) -> "tuple[dict, list, int, Any] | None":
    """``(degenerate, numeric candidates, n_rows, device matrix)`` of the pandas frame ``X`` from the device scan, or ``None`` when it does not apply: a frame whose columns are not all of the
    float ``dtype`` the audit computes in (a cast would merge columns that differ in their own dtype), duplicate column labels, STRICT GPU mode off for the frame's shape, or the frame store declines.
    The verdicts and their precedence (all_nan, constant, duplicate_of the first equal column) and the candidates (two finite values) are the host scan's. The matrix is the frame's ``(n, m)``
    device block, for the Gram matrix of the collinearity pass."""
    try:
        import pandas as pd

        dt = np.dtype(dtype)
        if not isinstance(X, pd.DataFrame) or X.shape[1] == 0 or X.shape[0] == 0 or dt.kind != "f" or not X.columns.is_unique:
            return None
        if any(np.dtype(t) != dt for t in X.dtypes):
            return None
        from ._fe_gpu_strict import fe_gpu_strict_enabled

        n, m = int(X.shape[0]), int(X.shape[1])
        if not fe_gpu_strict_enabled(n=n, p=m):
            return None
        import cupy as cp

        from ._fe_frame_device_store import frame_matrix

        names = list(X.columns)
        M = frame_matrix(X, names, dt)
        if M is None:
            return None
        M = cp.ascontiguousarray(M)
        n_nan_d, n_fin_d, lo_d, hi_d, hsh_d = audit_stats(cp, M)
        n_nan, n_fin, lo, hi, hsh = (cp.asnumpy(v) for v in (n_nan_d, n_fin_d, lo_d, hi_d, hsh_d))
    except (
        Exception
    ) as exc:  # cupy missing / driver error / a frame the store does not take: the host scan runs  # audit-exempt: broad_except_swallow -- a failed device attempt hands the work to the host path (the documented contract of a twin) and is logged at debug level
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("[degenerate-audit] device scan not used (%s: %s)", type(exc).__name__, exc)
        return None
    bits = M.view(cp.uint32 if M.dtype == cp.float32 else cp.uint64)
    degenerate: dict = {}
    seen: dict = {}  # hash -> positions of the first columns of each distinct content with that hash
    numeric: list = []
    for j, name in enumerate(names):
        if int(n_nan[j]) == n:
            degenerate[name] = "all_nan"
            continue
        if lo[j] == hi[j]:
            degenerate[name] = "constant"
            continue
        reps = seen.setdefault(int(hsh[j]), [])
        dup = next((r for r in reps if bool(cp.array_equal(bits[:, j], bits[:, r]))), None)  # bitwise confirmation: a hash collision is never a duplicate
        if dup is not None:
            degenerate[name] = f"duplicate_of:{names[dup]}"
            continue
        reps.append(j)
        if int(n_fin[j]) >= 2:
            numeric.append(name)
    return degenerate, numeric, n, M


__all__ = ["DEFAULT_ROWS_PER_CHUNK", "audit_stats", "audit_stats_host", "device_audit", "kernel"]
