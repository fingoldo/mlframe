"""GPU twin of the per-column loop in ``_orthogonal_meta_scorer_fe`` for columns with a missing value: the pairwise-complete Spearman and the Pearson of ``|x - mean(x)|`` against the target.

The host calls ``pandas.Series.corr`` per column. Pandas keeps the rows where the column and the target are both finite, so each column gets its own joint mask. The twin forms that mask on
the host (a boolean filter, no sort), ranks the masked columns and the masked target in batches with ``_gpu_bitonic_rank`` (device sort, average ranks, as pandas' rank does), and
reduces the Pearson of the ranks in one fused kernel with one block per column. The mean of ``|x - mean(x)|`` is the column mean over its finite values, as pandas' ``mean()`` skips NaN,
computed on the device with ``cupy.nanmean``; the same kernel then centres the masked column with that mean and takes the absolute value.

A column with fewer than two jointly finite rows, or a constant side, gives NaN, which the host treats as undefined. The caller keeps the host's ``max(|r_sp|, |r_sym|)`` rule.

Type-generic source: ``{REAL}`` is the type of the masked columns, one compiled module per type; the Pearson sums are double (``{ACC}``), since the proxy is compared with a threshold.
Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._gpu_bitonic_rank import pad_rows, rank_rows, sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of the padded, sorted and ranked tables of one column block

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the Pearson sums are accumulated in 64-bit, and the proxy is compared with a threshold

__device__ acc_t block_sum(acc_t v, acc_t* red)
{
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const acc_t r = red[0];
    __syncthreads();
    return r;
}

// one block per row: Pearson of A and B over the first lens[row] entries; mode 1 centres A on cen[row] and takes |A - cen[row]| first; NaN when a side has no variance
extern "C" __global__ void masked_corr_rows_{REAL}(const {REAL}* __restrict__ A, const {REAL}* __restrict__ B, const int* __restrict__ lens,
        const {REAL}* __restrict__ cen, const int mode, const long long N, acc_t* __restrict__ out)
{
    extern __shared__ acc_t red[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int m = lens[row];
    const {REAL}* a = A + (long long)row * N;
    const {REAL}* b = B + (long long)row * N;
    const acc_t c = (mode == 1) ? (acc_t)cen[row] : (acc_t)0;
    acc_t sa = 0, sb = 0;
    for (int i = tid; i < m; i += bd) {
        const acc_t x = (mode == 1) ? fabs((acc_t)a[i] - c) : (acc_t)a[i];
        sa += x;
        sb += (acc_t)b[i];
    }
    sa = block_sum(sa, red);
    sb = block_sum(sb, red);
    const acc_t ma = m > 0 ? sa / (acc_t)m : (acc_t)0;
    const acc_t mb = m > 0 ? sb / (acc_t)m : (acc_t)0;
    acc_t saa = 0, sbb = 0, sab = 0;
    for (int i = tid; i < m; i += bd) {
        const acc_t x = (mode == 1) ? fabs((acc_t)a[i] - c) : (acc_t)a[i];
        const acc_t da = x - ma, db = (acc_t)b[i] - mb;
        saa += da * da;
        sbb += db * db;
        sab += da * db;
    }
    saa = block_sum(saa, red);
    sbb = block_sum(sbb, red);
    sab = block_sum(sab, red);
    if (tid == 0) {
        const acc_t nan_v = __longlong_as_double(0x7FF8000000000000LL);
        out[row] = (m < 2 || !(saa > 0) || !(sbb > 0)) ? nan_v : sab / sqrt(saa * sbb);
    }
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The correlation kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")  # Intentional float64: accumulator type
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = mod.get_function(f"masked_corr_rows_{real}")
        return _MODULES[real]


def _block(kern: Any, work: int) -> int:
    """Threads per block from the device, rounded down to a power of two (the block reduction needs one)."""
    t = max(32, int(threads_for(kern, max(1, int(work)))))
    return 1 << (t.bit_length() - 1)


def nonfinite_column_scores_dev(columns: list, y: np.ndarray, real: str = "double") -> "np.ndarray | None":
    """Device twin of the host loop over the non-finite columns: ``out[c] = [spearman(x_c, y), pearson(|x_c - mean(x_c)|, y)]`` on the rows where both are finite.

    ``columns`` are equal-length ``(n,)`` arrays, ``y`` the ``(n,)`` target. Both entries are signed, as pandas returns them; the host takes the absolute values.
    Returns ``(len(columns), 2)`` double with NaN where the host's pandas call would give NaN, or ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    C = len(columns)
    if C == 0:
        return np.zeros((0, 2), dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    dtype = cp.float64 if real == "double" else cp.float32
    full = np.column_stack([np.asarray(c.get() if hasattr(c, "get") else c, dtype=np.float64) for c in columns])  # Intentional float64: the column means are formed in double
    y64 = np.asarray(y, dtype=np.float64).ravel()  # Intentional float64: the target is formed in double before the device cast
    result = np.empty((C, 2), dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    kern = _kernel(cp, real)
    padded = 1 << max(1, (int(full.shape[0]) - 1).bit_length())
    # column blocks: the columns are independent, so the device pads, sorts and ranks at most _BLOCK_BYTES of them at once whatever C is
    for c0, c1 in item_blocks(cp, C, 10 * 8 * padded, _BLOCK_BYTES):
        w = c1 - c0
        cen = cp.ascontiguousarray(cp.nanmean(cp.asarray(full[:, c0:c1]), axis=0).astype(dtype))
        xs, ys = [], []
        for j in range(c0, c1):
            ok = np.isfinite(full[:, j]) & np.isfinite(y64)
            xs.append(full[ok, j])
            ys.append(y64[ok])
        Mx, lens, N = pad_rows(cp, xs)
        My, _, _ = pad_rows(cp, ys)
        Rx = cp.ascontiguousarray(rank_rows(cp, sort_rows(cp, Mx.copy(), N), Mx, lens, N).astype(dtype))
        Ry = cp.ascontiguousarray(rank_rows(cp, sort_rows(cp, My.copy(), N), My, lens, N).astype(dtype))
        t = _block(kern, N)
        zero = cp.zeros(w, dtype=dtype)
        out_sp = cp.empty(w, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
        out_sym = cp.empty(w, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
        kern((w,), (t,), (Rx, Ry, lens, zero, cp.int32(0), cp.int64(N), out_sp), shared_mem=t * 8)  # Intentional float64: shared accumulators are 8 bytes
        kern((w,), (t,), (Mx.astype(dtype), My.astype(dtype), lens, cen, cp.int32(1), cp.int64(N), out_sym), shared_mem=t * 8)  # Intentional float64: shared accumulators are 8 bytes
        result[c0:c1] = cp.stack([out_sp, out_sym], axis=1).get()
    return result


__all__ = ["nonfinite_column_scores_dev"]
