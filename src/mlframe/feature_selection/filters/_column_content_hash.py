"""128-bit content hash of every column of a matrix, the same integers on the host (njit) and on the device (one block per column).

A column's hash is two wrapping 64-bit sums over its rows of a splitmix64 finalizer applied to the IEEE bits of the value widened to double precision (every NaN as the
canonical quiet NaN: the host and the card widen a float32 NaN to different payloads), mixed with
the row position (two different position constants, one per lane). Widening first makes a single- and a double-precision copy of the same values hash alike;
the position mix makes a reordered column hash differently; the sums are exact integer arithmetic modulo 2**64, so the host and the device agree bit for bit
whatever order their threads add in. The memo keys of the per-column scorer caches are built from it: a caller that holds the columns on the device hashes them
there (nothing crosses the bus but the 16 bytes per column), any other caller hashes the host copy, and both find the same entries.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # the host twin then runs as plain Python
    from mlframe._numba_fallback import njit, prange

_C1 = np.uint64(0x9E3779B97F4A7C15)
_C2 = np.uint64(0xC2B2AE3D27D4EB4F)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_NAN_BITS = np.uint64(0x7FF8000000000000)  # every NaN hashes as the canonical double quiet NaN


@njit(cache=True, nogil=True, inline="always")
def _mix(z: np.uint64) -> np.uint64:
    """splitmix64 finalizer."""
    z = (z ^ (z >> np.uint64(30))) * _M1
    z = (z ^ (z >> np.uint64(27))) * _M2
    return z ^ (z >> np.uint64(31))


@njit(cache=True, nogil=True, parallel=True)
def _row_hashes_njit(rows: np.ndarray, out: np.ndarray) -> None:
    """``out[r] = (lane 1, lane 2)`` of row ``r`` of the ``(k, n)`` array ``rows`` (each row one column of the matrix)."""
    k, n = rows.shape
    for r in prange(k):
        wide = np.empty(n, dtype=np.float64)  # Intentional float64: the hash reads the bits of the value widened to double precision
        for i in range(n):
            # Intentional float64: each value is widened to 64 bits so float32 and double columns hash alike
            wide[i] = np.float64(rows[r, i])
        bits = wide.view(np.uint64)
        h1 = np.uint64(0)
        h2 = np.uint64(0)
        for i in range(n):
            pos = np.uint64(i)
            b = _NAN_BITS if wide[i] != wide[i] else bits[i]  # one NaN pattern: the host and the card widen a float32 NaN to different payloads
            h1 += _mix(b ^ (pos * _C1))
            h2 += _mix(b + (pos + np.uint64(1)) * _C2)
        out[r, 0] = h1
        out[r, 1] = h2


def column_hashes_host(X: np.ndarray) -> np.ndarray:
    """``(k, 2)`` uint64 hashes of the columns of the 2-D host matrix ``X`` (read in transposed column blocks, see ``_orth_scoring_memo._column_blocks``)."""
    from ._orthogonal_univariate_fe._orth_scoring_memo import _column_blocks

    out = np.empty((int(X.shape[1]), 2), dtype=np.uint64)
    for j0, rows in _column_blocks(X):
        _row_hashes_njit(np.ascontiguousarray(rows), out[j0 : j0 + rows.shape[0]])
    return out


_SRC = r"""
__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
extern "C" __global__ void column_hash_{REAL}(const {REAL}* __restrict__ rows, const long long n, unsigned long long* __restrict__ out) {
    __shared__ unsigned long long s1[256], s2[256];
    const {REAL}* row = rows + (long long)blockIdx.x * n;
    unsigned long long h1 = 0ULL, h2 = 0ULL;
    for (long long i = threadIdx.x; i < n; i += blockDim.x) {
        const double v = (double)row[i];
        const unsigned long long b = (v != v) ? 0x7FF8000000000000ULL : (unsigned long long)__double_as_longlong(v);
        const unsigned long long pos = (unsigned long long)i;
        h1 += mix64(b ^ (pos * 0x9E3779B97F4A7C15ULL));
        h2 += mix64(b + (pos + 1ULL) * 0xC2B2AE3D27D4EB4FULL);
    }
    s1[threadIdx.x] = h1;
    s2[threadIdx.x] = h2;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) { s1[threadIdx.x] += s1[threadIdx.x + s]; s2[threadIdx.x] += s2[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { out[2 * blockIdx.x] = s1[0]; out[2 * blockIdx.x + 1] = s2[0]; }
}
"""
_MODULES: dict = {}
_MODULES_LOCK = threading.Lock()


def column_hashes_device(rows: Any) -> np.ndarray:
    """``(k, 2)`` uint64 hashes of the rows of the C-contiguous ``(k, n)`` float32 or double device array ``rows`` (each row one column), equal to :func:`column_hashes_host` of the same
    columns; one block per column, 256 threads (the shared reduction is sized for it)."""
    import cupy as cp

    block = cp.ascontiguousarray(rows)
    # Intentional float64: dtype dispatch; double columns hash through the double kernel
    if block.dtype not in (cp.float32, cp.float64):
        raise TypeError(f"column_hashes_device: float32 or double rows expected, got {block.dtype}")
    real = "float" if block.dtype == cp.float32 else "double"
    with _MODULES_LOCK:
        mod = _MODULES.get(real)
        if mod is None:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real))
            _MODULES[real] = mod
    k, n = int(block.shape[0]), int(block.shape[1])
    out = cp.empty((k, 2), dtype=cp.uint64)
    if k:
        mod.get_function(f"column_hash_{real}")((k,), (256,), (block, np.int64(n), out))  # launch-ok: the shared reduction is sized for 256 threads
    return cp.asnumpy(out)


_FRAME_HASH_BLOCK = 64  # columns stacked per device hash launch: a 100000-row float32 block is 25 MB beside the fit's working set


def _float_views(frame: Any, names: Any) -> "list | None":
    """The numpy views of the columns ``names`` of ``frame`` when every one is a 1-D float32 or double array, else ``None``."""
    views = [frame[c].to_numpy() for c in names]
    # Intentional float64: dtype dispatch, not a cast
    if not views or any(v.ndim != 1 or v.dtype not in (np.float32, np.float64) for v in views):
        return None
    return views


def _frame_hashes_device(frame: Any, names: Any, views: list, rows: Any) -> "np.ndarray | None":
    """:func:`frame_column_hashes` from the frame store's device copies, ``None`` unless the store already holds every column (nothing is uploaded for a key)."""
    import cupy as cp

    from ._fe_frame_device_store import frame_columns, frame_tags

    cols = frame_columns(views, None, frame_tags(frame, names), lookup_only=True)
    if cols is None:
        return None
    rows_d = None if rows is None else cp.asarray(np.asarray(rows, dtype=np.int64))
    out = np.empty((len(cols), 2), dtype=np.uint64)
    for j0 in range(0, len(cols), _FRAME_HASH_BLOCK):  # one stack and one hash launch per 64 columns: bounded staging memory
        part = cols[j0 : j0 + _FRAME_HASH_BLOCK]
        if len({c.dtype for c in part}) > 1:
            return None
        block = cp.stack(part) if rows_d is None else cp.stack(part)[:, rows_d]
        out[j0 : j0 + len(part)] = column_hashes_device(block)
    return out


def frame_column_hashes(frame: Any, names: Any, rows: Any = None) -> "np.ndarray | None":
    """``(k, 2)`` uint64 content hashes of the float columns ``names`` of the pandas ``frame`` (on the rows ``rows`` when given), the integers of :func:`column_hashes_host`:
    on the device when the frame store already holds every column (16 bytes a column come back), on the host otherwise. ``None`` when a column is not float32 or
    double (the caller keys those its own way)."""
    views = _float_views(frame, names)
    if views is None:
        return None
    try:
        got = _frame_hashes_device(frame, names, views, rows)
    except Exception as exc:  # best-effort: cupy missing / a driver error, and the host below computes the same integers, so the key is unchanged
        import logging

        logging.getLogger(__name__).debug("device column hashes not used (%s: %s)", type(exc).__name__, exc)
        got = None
    if got is not None:
        return got
    out = np.empty((len(views), 2), dtype=np.uint64)
    for j0 in range(0, len(views), _FRAME_HASH_BLOCK):
        part = views[j0 : j0 + _FRAME_HASH_BLOCK]
        if rows is not None:
            part = [v[rows] for v in part]
        if len({v.dtype for v in part}) > 1:
            for r, v in enumerate(part):
                _row_hashes_njit(np.ascontiguousarray(v)[None, :], out[j0 + r : j0 + r + 1])
            continue
        from ._fast_host_ops import rows_of_columns

        _row_hashes_njit(rows_of_columns(part), out[j0 : j0 + len(part)])
    return out


__all__ = ["column_hashes_device", "column_hashes_host", "frame_column_hashes"]
