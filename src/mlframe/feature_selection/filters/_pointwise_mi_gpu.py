"""Per-row pointwise MI of code rows against a target in two launches: the joint counts, then the log table rebuilt per block and gathered row by row.

``_oof_warp_gpu._pointwise`` formed the cell keys (three launches), masked them (one), counted them (a zero fill, a fill and the histogram), summed the two margins and the total (three
reductions), built the log table (one), appended a zero slot (two) and gathered (one): about a dozen launches a call, 864 counted launches at four calls per target in the 100000 x 1000 fit.
Here one kernel counts every (column, code, class) cell with integer atomics (a shared histogram per block) and a second rebuilds each column's small table in shared memory (the margins and the total are sums of integer
counts, exact in any order) and writes the rows. The table entries are the same double operations, so the output equals ``_pointwise`` bit for bit.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._kernel_types import render
from ._raw_module_cache import RawModuleCache

_SRC = r"""
// grid (row chunks, columns): cell (column, code, class) += 1 for every row (of the mask, when one is given); the block counts into a shared histogram of the column's cells and adds its
// occupied cells to the global counts once (every row of a column falls in the same few cells, so global atomics serialised on them)
extern "C" __global__ void pointwise_counts(const int* __restrict__ codes, const int* __restrict__ y, const bool* __restrict__ mask, const long long rows, const int n_codes, const int ky,
                                            int* __restrict__ counts) {
    extern __shared__ int hist[];
    const int cells = n_codes * ky;
    const int col = blockIdx.y;
    for (int i = threadIdx.x; i < cells; i += blockDim.x) hist[i] = 0;
    __syncthreads();
    const long long base = (long long)col * rows;
    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += (long long)gridDim.x * blockDim.x) {
        if (mask != nullptr && !mask[base + r]) continue;
        atomicAdd(&hist[codes[base + r] * ky + y[r]], 1);
    }
    __syncthreads();
    int* out = counts + (long long)col * cells;
    for (int i = threadIdx.x; i < cells; i += blockDim.x) {
        if (hist[i] != 0) atomicAdd(&out[i], hist[i]);
    }
}

// grid (row chunks, columns): the column's table log(joint * n / (px * py)) (0 where the joint count is 0) in shared memory, then out[row] = table[code, class] (0 off the mask)
extern "C" __global__ void pointwise_gather(const int* __restrict__ codes, const int* __restrict__ y, const bool* __restrict__ mask, const int* __restrict__ counts, const long long rows,
                                            const int n_codes, const int ky, {ACC}* __restrict__ out) {
    extern __shared__ unsigned char smem[];
    const int cells = n_codes * ky;
    {ACC}* table = ({ACC}*)smem;
    {ACC}* px = table + cells;
    {ACC}* py = px + n_codes;
    __shared__ {ACC} total;
    const int col = blockIdx.y;
    const int* c = counts + (long long)col * cells;
    const int tid = threadIdx.x;
    for (int k = tid; k < n_codes; k += blockDim.x) {
        long long s = 0;
        for (int j = 0; j < ky; ++j) s += c[k * ky + j];
        px[k] = ({ACC})s;
    }
    for (int j = tid; j < ky; j += blockDim.x) {
        long long s = 0;
        for (int k = 0; k < n_codes; ++k) s += c[k * ky + j];
        py[j] = ({ACC})s;
    }
    if (tid == 0) {
        long long s = 0;
        for (int i = 0; i < cells; ++i) s += c[i];
        total = ({ACC})s;
    }
    __syncthreads();
    for (int i = tid; i < cells; i += blockDim.x) {
        const {ACC} joint = ({ACC})c[i];
        const {ACC} den = px[i / ky] * py[i - (i / ky) * ky];
        table[i] = joint > 0.0 ? log((joint * total) / (den > 0.0 ? den : 1.0)) : 0.0;
    }
    __syncthreads();
    const long long base = (long long)col * rows;
    for (long long r = (long long)blockIdx.x * blockDim.x + tid; r < rows; r += (long long)gridDim.x * blockDim.x) {
        out[base + r] = (mask != nullptr && !mask[base + r]) ? 0.0 : table[codes[base + r] * ky + y[r]];
    }
}
"""
_MODULE = RawModuleCache(render(_SRC, real=np.float32, acc=np.float64))  # Intentional float64: the counts' log ratios are doubles, as _pointwise forms them
_THREADS = 256
_BLOCKS_PER_SM = 16  # blocks of both kernels over all columns: the card is filled, and each block has rows enough that rebuilding its column's table (and flushing its histogram) is small


def kernel(cp: Any, real: Any = None) -> Any:
    """``pointwise_gather`` (integer counts, double table; ``real`` unused); registry factory."""
    return _MODULE.get(cp).get_function("pointwise_gather")


def kernel_counts(cp: Any, real: Any = None) -> Any:
    """``pointwise_counts``; registry factory."""
    return _MODULE.get(cp).get_function("pointwise_counts")


def pointwise_mi(cp: Any, codes: Any, y: Any, n_codes: int, ky: int, mask: Optional[Any] = None) -> Optional[Any]:
    """Per-row pointwise MI ``(columns, rows)`` double of the int32 ``codes`` (``(columns, rows)``, in ``[0, n_codes)``) with the int32 ``y`` (``(rows,)``, in ``[0, ky)``); with the bool
    ``mask`` (``(columns, rows)``) the counts are those of the masked rows and the other rows get 0. ``None`` for another code type or a table too large for a block's shared memory (the
    caller then runs the cupy chain).

    Profiled (nvprof, 30 columns x 50000 rows, 16 codes, 2 classes, one plain and one masked call, GTX 1050 Ti): 0.79 ms against 3.84 ms for the cupy chain. Global atomics on the few cells of a
    column stalled the first count kernel on memory dependency (66 to 85 percent), and 64 row chunks per column each rebuilt the table for three rows a thread (43 to 50 percent sync stalls):
    the shared histogram and a grid of 16 blocks per SM over all columns removed both."""
    if codes.dtype != cp.int32 or y.dtype != cp.int32 or codes.ndim != 2 or (mask is not None and (mask.dtype != cp.bool_ or mask.shape != codes.shape)):
        return None
    n_cols, rows = int(codes.shape[0]), int(codes.shape[1])
    shared = (n_codes * ky + n_codes + ky) * 8
    if shared > 40 * 1024 or n_cols == 0 or rows == 0 or n_cols > 65535:
        return None
    codes = cp.ascontiguousarray(codes)
    y = cp.ascontiguousarray(y)
    mask_arg = cp.ascontiguousarray(mask) if mask is not None else np.uint64(0)  # a null pointer: every row counts
    counts = cp.zeros(n_cols * n_codes * ky, dtype=cp.int32)
    sms = int(cp.cuda.Device().attributes["MultiProcessorCount"])
    chunks = max(1, min(-(-rows // _THREADS), -(-(sms * _BLOCKS_PER_SM) // n_cols)))
    mod = _MODULE.get(cp)
    mod.get_function("pointwise_counts")(
        (chunks, n_cols), (_THREADS,), (codes, y, mask_arg, np.int64(rows), np.int32(n_codes), np.int32(ky), counts), shared_mem=n_codes * ky * 4
    )
    out = cp.empty((n_cols, rows), dtype=cp.float64)  # Intentional float64: pointwise MI in double, as _pointwise returns it
    mod.get_function("pointwise_gather")((chunks, n_cols), (_THREADS,), (codes, y, mask_arg, counts, np.int64(rows), np.int32(n_codes), np.int32(ky), out), shared_mem=shared)
    return out
