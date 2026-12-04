"""GPU twin of ``_ordinal_pattern_fe.ordinal_pattern_ids``: the Bandt-Pompe permutation id of every row of an ``(n, K)`` block, the lexicographic rank of the
row's stable argsort, in one fused launch.

One thread per row: an insertion sort of the ``K`` column indices (the same stable order as the host ``_pattern_ids_njit``), the tie check, and the
Lehmer-code rank. A non-finite row, and under ``tie_policy="nan"`` a row with tied values, is NaN. The kernel keeps the permutation in a
thread-local array of at most 16 entries, so ``K > 16`` (where ``K!`` no longer fits the rank exactly anyway) returns None and the host path runs.
Returns None when no CUDA device is available.

Type-generic source: ``{REAL}`` is the criterion dtype of the values and of the output, as on the host. The block goes up in row blocks of at most ``_BLOCK_BYTES`` (the rows are independent).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._fe_usability_signal import _crit_np_dtype
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the (n, K) operand and its output
import logging

logger = logging.getLogger(__name__)

_MAX_K = 16

_SRC = r"""
extern "C" __global__ void pattern_ids_{REAL}(const {REAL}* __restrict__ x, const long long n, const int k, const int tie_nan, {REAL}* __restrict__ out)
{
    const long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const {REAL}* row = x + r * k;
    for (int j = 0; j < k; ++j) {
        if (!isfinite(row[j])) {
            out[r] = ({REAL})(__longlong_as_double(0x7FF8000000000000LL));
            return;
        }
    }
    int order[16];
    for (int j = 0; j < k; ++j) {
        int cur = j, pos = j;
        while (pos > 0 && row[order[pos - 1]] > row[cur]) {
            order[pos] = order[pos - 1];
            --pos;
        }
        order[pos] = cur;
    }
    if (tie_nan) {
        for (int j = 0; j < k - 1; ++j) {
            if (row[order[j]] == row[order[j + 1]]) {
                out[r] = ({REAL})(__longlong_as_double(0x7FF8000000000000LL));
                return;
            }
        }
    }
    long long fact[17];
    fact[0] = 1;
    for (int i = 1; i <= k; ++i) fact[i] = fact[i - 1] * i;
    long long rank = 0;
    for (int i = 0; i < k - 1; ++i) {
        long long less = 0;
        for (int j = i + 1; j < k; ++j) {
            if (order[j] < order[i]) ++less;
        }
        rank += less * fact[k - 1 - i];
    }
    out[r] = ({REAL})rank;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"pattern_ids_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def ordinal_pattern_ids_gpu(X_cols: Any, *, tie_policy: str = "nan") -> "np.ndarray | None":
    """Device form of ``ordinal_pattern_ids(X_cols, tie_policy=...)``: the ``(n,)`` host array in the criterion dtype, or None without a CUDA device
    or when ``K`` is above 16."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    if tie_policy not in ("nan", "ignore"):
        raise ValueError(f"ordinal_pattern_ids: tie_policy must be 'nan' or 'ignore', got {tie_policy!r}")
    dtype = _crit_np_dtype()
    real = "float" if dtype == np.float32 else "double"
    X = X_cols if hasattr(X_cols, "shape") else np.asarray(X_cols)
    if X.ndim != 2 or X.shape[1] < 2 or X.shape[1] > _MAX_K:
        return None
    n, k = int(X.shape[0]), int(X.shape[1])
    out = np.empty(n, dtype=dtype)
    if n == 0:
        return out
    fn = _kernel(cp, real)
    # row blocks: the rows are independent, so the device holds at most _BLOCK_BYTES of the block and its output at once whatever n is
    for r0, r1 in item_blocks(cp, n, (k + 1) * np.dtype(dtype).itemsize, _BLOCK_BYTES):
        X_d = cp.ascontiguousarray(cp.asarray(X[r0:r1], dtype=dtype))
        part = cp.empty(r1 - r0, dtype=dtype)
        threads = threads_for(fn, r1 - r0)
        fn(((r1 - r0 + threads - 1) // threads,), (threads,), (X_d, np.int64(r1 - r0), np.int32(k), np.int32(tie_policy == "nan"), part))
        out[r0:r1] = part.get()
    return out


__all__ = ["ordinal_pattern_ids_gpu"]
