"""GPU twin of ``_fold_cell_stats.fold_cell_sum_cnt``: per-cell sum and count of ``y`` over the rows outside one fold.

One fused kernel, one thread per row: a row outside ``skip_fold`` (and inside ``valid`` when given) adds ``y`` to its cell's sum and 1 to its
cell's count. The sums use the accumulator of the same ``{REAL}`` type as ``y`` (float32 by default, double when the crit dtype is double);
the counts are 64-bit integer atomics and so are exact. The sums match the host to rounding because atomic order differs from row order.
Returns ``None`` when no CUDA device is present, so the host path stays.

Type-generic source: ``{REAL}`` is the value and accumulator type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for
import threading

_SRC = r"""
// one thread per row: scatter y into its cell's sum and 1 into its cell's count
extern "C" __global__ void fold_cell_sum_cnt_{REAL}(const long long* __restrict__ codes, const {REAL}* __restrict__ y,
        const long long* __restrict__ fold_ids, const long long skip_fold, const unsigned char* __restrict__ valid, const int use_valid,
        const long long n, {REAL}* __restrict__ cell_sum, unsigned long long* __restrict__ cell_cnt)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    if (fold_ids[i] == skip_fold) return;
    if (use_valid && !valid[i]) return;
    const long long c = codes[i];
    atomicAdd(&cell_sum[c], y[i]);
    atomicAdd(&cell_cnt[c], 1ULL);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The per-row scatter kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"fold_cell_sum_cnt_{real}")
        return _MODULES_BY_REAL[real]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def fold_cell_sum_cnt_dev(
    codes: Any, y: Any, fold_ids: Any, skip_fold: int, n_cells: int, valid: Optional[Any] = None, real: str = "double"
) -> "Optional[tuple[Any, Any]]":
    """Device twin of ``fold_cell_sum_cnt(codes, y, fold_ids, skip_fold, n_cells, valid)``: ``(sums, counts)`` as device arrays of length
    ``n_cells`` (sums in the ``real`` type, int64 counts), or ``None`` when no CUDA device is present."""
    if not _cuda_available():
        return None
    import cupy as cp

    val_dtype = cp.dtype(cp.float64 if real == "double" else cp.float32)  # Intentional float64: the twin's statistic is compared with the host at double precision
    c = cp.ascontiguousarray(cp.asarray(codes, dtype=cp.int64).ravel())
    yy = cp.ascontiguousarray(cp.asarray(y, dtype=val_dtype).ravel())
    f = cp.ascontiguousarray(cp.asarray(fold_ids, dtype=cp.int64).ravel())
    n = int(c.shape[0])
    if int(yy.shape[0]) != n or int(f.shape[0]) != n:
        raise ValueError("fold_cell_sum_cnt_dev: codes, y and fold_ids must have the same number of rows")
    use_valid = valid is not None
    v = cp.ascontiguousarray(cp.asarray(valid, dtype=cp.uint8).ravel()) if use_valid else cp.zeros(1, dtype=cp.uint8)
    sums = cp.zeros(int(n_cells), dtype=val_dtype)
    cnts = cp.zeros(int(n_cells), dtype=cp.uint64)
    if n:
        kern = _kernel(cp, real)
        threads = threads_for(kern, n)
        kern(((n + threads - 1) // threads,), (threads,), (c, yy, f, cp.int64(int(skip_fold)), v, cp.int32(int(use_valid)), cp.int64(n), sums, cnts))
    return sums, cnts.astype(cp.int64)


__all__ = ["fold_cell_sum_cnt_dev"]
