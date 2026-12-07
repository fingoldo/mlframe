"""GPU twin of ``_extra_fe_families._bin_sum_count_masked_njit``: per-bin sum and count of ``xi`` over finite rows, grouped by ``codes_j``.

The host runs one sequential row scan that skips non-finite rows and accumulates the bin sum and bin count together. The twin runs one thread per
row: each finite row adds its value and a unit count into its bin with ``atomicAdd`` on double accumulators. Counts are exact; the sums differ from
the host only in the order of the additions, which is the selection-equivalence bar.

Type-generic source: ``{REAL}`` is the type of ``xi``, one compiled module per type. Accumulators are always double.
"""

from __future__ import annotations

from typing import Any

from pyutilz.performance.gpu_hw_launch import block_size_for
import threading

_SRC = r"""
extern "C" __global__ void bin_sum_count_masked_{REAL}(
        const long long* __restrict__ codes_j, const {REAL}* __restrict__ xi, const unsigned char* __restrict__ finite_i,
        const long long n, double* __restrict__ bin_sum, double* __restrict__ bin_cnt)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    if (!finite_i[r]) return;
    const long long c = codes_j[r];
    atomicAdd(&bin_sum[c], (double)xi[r]);
    atomicAdd(&bin_cnt[c], 1.0);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"bin_sum_count_masked_{real}")
        return _MODULES_BY_REAL[real]


def bin_sum_count_masked_dev(codes_j: Any, xi: Any, finite_i: Any, n_bins_eff: int, real: str = "double") -> tuple:
    """Device twin of ``_bin_sum_count_masked_njit(codes_j, xi, finite_i, n_bins_eff)``: ``(bin_sum, bin_cnt)`` as cupy double arrays of length ``n_bins_eff``."""
    import cupy as cp

    codes_d = cp.ascontiguousarray(cp.asarray(codes_j).astype(cp.int64).ravel())
    # Intentional float64: statistic kept in double precision for the selection comparison
    xi_d = cp.ascontiguousarray(cp.asarray(xi, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    fin_d = cp.ascontiguousarray(cp.asarray(finite_i).astype(cp.uint8).ravel())
    n = int(codes_d.shape[0])
    # Intentional float64: accumulator kept f64 (statistic / count sums need full precision)
    bin_sum = cp.zeros(int(n_bins_eff), dtype=cp.float64)
    # Intentional float64: accumulator kept f64 (statistic / count sums need full precision)
    bin_cnt = cp.zeros(int(n_bins_eff), dtype=cp.float64)
    if n == 0:
        return bin_sum, bin_cnt
    kern = _kernel(cp, real)
    threads = block_size_for(kern, work_items=n)
    kern(((n + threads - 1) // threads,), (threads,), (codes_d, xi_d, fin_d, cp.int64(n), bin_sum, bin_cnt))
    return bin_sum, bin_cnt


__all__ = ["bin_sum_count_masked_dev"]
