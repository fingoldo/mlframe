"""GPU twin of the duplicate-operand check in ``_fe_auto_escalation._drop_duplicate_operand_pairs``: |Spearman| of each operand pair over its jointly finite rows.

The host ranks each operand with a double argsort and takes ``np.corrcoef`` of the two rank vectors, one pair at a time. The twin keeps the jointly finite rows of every pair on the
host (a boolean mask, no sort), ranks all operands in one batch with ``_gpu_bitonic_rank`` (device sort, average ranks), and reduces the Pearson of the rank vectors in one fused kernel
with one block per pair.

The average rank equals the host's ordinal rank wherever the values are distinct; with ties the two differ, so ``rho`` can move only for a pair near the threshold.

Type-generic source: ``{REAL}`` is the type of the rank matrices, one compiled module per type; the Pearson sums are double (``{ACC}``), since the verdict is compared with a threshold.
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

_BLOCK_BYTES = 256 << 20  # device bytes of the padded, sorted and ranked tables of one pair block

_SRC = r"""
typedef {ACC} acc_t; // Intentional float64: the Pearson sums are accumulated in 64-bit, and the verdict is compared with a threshold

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

// one block per row: |Pearson(A, B)| over the first lens[row] entries, NaN when a side has no variance or fewer than two entries
extern "C" __global__ void masked_corr_rows_{REAL}(const {REAL}* __restrict__ A, const {REAL}* __restrict__ B, const int* __restrict__ lens,
        const long long N, acc_t* __restrict__ out)
{
    extern __shared__ acc_t red[];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    const int m = lens[row];
    const {REAL}* a = A + (long long)row * N;
    const {REAL}* b = B + (long long)row * N;
    acc_t sa = 0, sb = 0;
    for (int i = tid; i < m; i += bd) {
        sa += (acc_t)a[i];
        sb += (acc_t)b[i];
    }
    sa = block_sum(sa, red);
    sb = block_sum(sb, red);
    const acc_t ma = m > 0 ? sa / (acc_t)m : (acc_t)0;
    const acc_t mb = m > 0 ? sb / (acc_t)m : (acc_t)0;
    acc_t saa = 0, sbb = 0, sab = 0;
    for (int i = tid; i < m; i += bd) {
        const acc_t da = (acc_t)a[i] - ma, db = (acc_t)b[i] - mb;
        saa += da * da;
        sbb += db * db;
        sab += da * db;
    }
    saa = block_sum(saa, red);
    sbb = block_sum(sbb, red);
    sab = block_sum(sab, red);
    if (tid == 0) {
        const acc_t nan_v = __longlong_as_double(0x7FF8000000000000LL);
        out[row] = (m < 2 || !(saa > 0) || !(sbb > 0)) ? nan_v : fabs(sab / sqrt(saa * sbb));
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


def masked_corr_rows_dev(cp: Any, A: Any, B: Any, lens: Any, N: int, real: str = "double") -> Any:
    """``|Pearson|`` of the first ``lens[r]`` entries of row ``r`` of the device matrices ``A`` and ``B`` (both ``(R, N)``, ``real`` type); a device ``(R,)`` double array."""
    kern = _kernel(cp, real)
    rows = int(A.shape[0])
    out = cp.empty(rows, dtype=cp.float64)  # Intentional float64: statistic output kept in double precision
    t = _block(kern, N)
    kern((rows,), (t,), (A, B, lens, cp.int64(N), out), shared_mem=t * 8)  # Intentional float64: shared accumulators are 8 bytes
    return out


def _pad_device(cp: Any, rows: list) -> tuple:
    """``pad_rows`` for rows that are device arrays: ``(matrix, lens, N)`` built on the device, +inf padded to the power-of-two width."""
    lens_h = [int(r.shape[0]) for r in rows]
    N = 2
    while N < max(lens_h):
        N *= 2
    M = cp.full((len(rows), N), cp.inf, dtype=cp.float64)  # Intentional float64: values enter the device at double precision
    for i, r in enumerate(rows):
        M[i, : lens_h[i]] = r
    return M, cp.asarray(np.asarray(lens_h, dtype=np.int32)), N


def duplicate_operand_rank_corr_dev(pairs: list, real: str = "double") -> "np.ndarray | None":
    """Device twin of the host's ``|corrcoef(rank(a[ok]), rank(b[ok]))|`` for each ``(a, b)`` in ``pairs``, with ``ok = isfinite(a) & isfinite(b)``.

    The caller applies its own subsample and minimum-row rule first, as the host does. Returns ``(len(pairs),)`` double, NaN where a side is constant or has fewer than two
    jointly finite rows; ``None`` without a usable device.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    if not pairs:
        return np.zeros(0, dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    rows_a, rows_b = [], []
    on_device = hasattr(pairs[0][0], "__cuda_array_interface__")
    for a, b in pairs:
        if on_device:
            # the pair already lives on the device: the finite filter and the padded matrices stay there
            a = cp.asarray(a, dtype=cp.float64)  # Intentional float64: rank statistic
            b = cp.asarray(b, dtype=cp.float64)  # Intentional float64: rank statistic
            ok = cp.isfinite(a) & cp.isfinite(b)
        else:
            a = np.asarray(a, dtype=np.float64)  # Intentional float64: rank statistic
            b = np.asarray(b, dtype=np.float64)  # Intentional float64: rank statistic
            ok = np.isfinite(a) & np.isfinite(b)
        rows_a.append(a[ok])
        rows_b.append(b[ok])
    dtype = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    widest = 2
    while widest < max(int(r.shape[0]) for r in rows_a):
        widest *= 2
    result = np.empty(len(pairs), dtype=np.float64)  # Intentional float64: statistic output kept in double precision
    # pair blocks (a column block of the pair operands): the pairs are independent, so the device pads, sorts and ranks at most _BLOCK_BYTES of them at once whatever the number of pairs is
    for p0, p1 in item_blocks(cp, len(pairs), 8 * 8 * widest, _BLOCK_BYTES):
        if on_device:
            Ma, lens, N = _pad_device(cp, rows_a[p0:p1])
            Mb, _, _ = _pad_device(cp, rows_b[p0:p1])
        else:
            Ma, lens, N = pad_rows(cp, rows_a[p0:p1])
            Mb, _, _ = pad_rows(cp, rows_b[p0:p1])
        Ra = cp.ascontiguousarray(rank_rows(cp, sort_rows(cp, Ma.copy(), N), Ma, lens, N).astype(dtype))
        Rb = cp.ascontiguousarray(rank_rows(cp, sort_rows(cp, Mb.copy(), N), Mb, lens, N).astype(dtype))
        result[p0:p1] = masked_corr_rows_dev(cp, Ra, Rb, lens, N, real).get()
    return result
    return masked_corr_rows_dev(cp, Ra, Rb, lens, N, real).get()


__all__ = ["duplicate_operand_rank_corr_dev", "masked_corr_rows_dev"]
