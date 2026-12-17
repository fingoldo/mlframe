"""The KSG column block preparation (scale to unit population std, add the Kraskov noise, keep the scored rows) in one launch.

``_ksg_cd_gpu._prepare_block_device`` ran it as a cupy chain of about fourteen launches a block (a cast, three means, the square, the square root, the zero-std guard, the division, the absolute
value, the noise scale and its product and sum, and the row gather): 122 blocks of the 100000 x 1000 fit spent about 1700 launches on it. Here one block per column reduces the mean, the
squared deviations and the mean absolute scaled value in three passes over its row and writes the kept rows. The sums run in another order than cupy's reductions and the column is scaled by
the reciprocal of its std (one division a column), so a value differs by rounding, far below the 1e-10 noise that breaks the ties (as the cupy chain already differs from the host's
sequential sums).
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from ._kernel_types import ctype_of, render
from ._raw_module_cache import RawModuleCache

_SRC = r"""
__device__ __forceinline__ double block_sum(double v, double* sh) {
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const double total = sh[0];
    __syncthreads();
    return total;
}

// grid (columns), block (a power of two, at most 256): column c of xd (width, rows) in {REAL}, out (width, n_keep) double:
// x / std + 1e-10 * max(1, mean|x / std|) * draw at the kept rows (keep == nullptr: every row), std the population std (1 for a constant column)
extern "C" __global__ void ksg_prepare(const {REAL}* __restrict__ xd, const long long rows, const double* __restrict__ draw, const long long* __restrict__ keep, const long long n_keep,
                                       double* __restrict__ out) {
    __shared__ double sh[256];
    const {REAL}* x = xd + (long long)blockIdx.x * rows;
    const int tid = threadIdx.x;
    const double inv_rows = 1.0 / (double)rows;
    double s = 0.0;
    for (long long i = tid; i < rows; i += blockDim.x) s += (double)x[i];
    const double mean = block_sum(s, sh) * inv_rows;
    s = 0.0;
    for (long long i = tid; i < rows; i += blockDim.x) { const double d = (double)x[i] - mean; s += d * d; }
    double sd = sqrt(block_sum(s, sh) * inv_rows);
    if (sd == 0.0) sd = 1.0;
    const double inv_sd = 1.0 / sd;  // one division a column: a double division per element was 82 percent execution-dependency stalls (1/32 rate on Pascal); the product is within an ulp
    s = 0.0;
    for (long long i = tid; i < rows; i += blockDim.x) s += fabs((double)x[i] * inv_sd);
    const double scale = 1e-10 * fmax(1.0, block_sum(s, sh) * inv_rows);
    double* o = out + (long long)blockIdx.x * n_keep;
    for (long long j = tid; j < n_keep; j += blockDim.x) {
        const long long i = keep == nullptr ? j : keep[j];
        o[j] = __dadd_rn(__dmul_rn((double)x[i], inv_sd), __dmul_rn(scale, draw[i]));  // the chain's scaled x, then x += scale * draw: no fused multiply-add
    }
}
"""
_MODULES: dict = {}
_MODULES_LOCK = threading.Lock()


def _module(real: Any) -> RawModuleCache:
    """The compiled module for the element type ``real`` of the input block."""
    key = ctype_of(real)
    with _MODULES_LOCK:
        mod = _MODULES.get(key)
        if mod is None:
            mod = _MODULES[key] = RawModuleCache(render(_SRC, real=real))
        return mod


def kernel(cp: Any, real: Any = np.float32) -> Any:
    """``ksg_prepare`` for input blocks of ``real``; registry factory."""
    return _module(np.dtype(real).type).get(cp).get_function("ksg_prepare")


def prepare_block(cp: Any, xd: Any, draw_dev: Any, keep_idx: Optional[Any]) -> Optional[Any]:
    """The ``(width, kept rows)`` double block of ``_ksg_cd_gpu._prepare_block_device`` in one launch; ``None`` for an element type other than float32 / double or a non-contiguous block.

    Profiled (nvprof, 100 columns x 100000 float32 rows, 90 percent kept, GTX 1050 Ti): 3.9 ms against 17.0 ms for the cupy chain; with a double division per element the kernel took 6.7 ms
    at 82 percent execution-dependency stalls, occupancy 0.51, SM efficiency 98 percent, no local memory."""
    from pyutilz.performance.gpu_hw_launch import block_size_for

    if xd.ndim != 2 or xd.dtype not in (cp.float32, cp.float64) or not xd.flags.c_contiguous:  # Intentional float64: double blocks are prepared as they are
        return None
    width, rows = int(xd.shape[0]), int(xd.shape[1])
    keep = cp.ascontiguousarray(keep_idx, dtype=cp.int64) if keep_idx is not None else None
    n_keep = rows if keep is None else int(keep.shape[0])
    out = cp.empty((width, n_keep), dtype=cp.float64)  # Intentional float64: the scaled columns and noise are double precision, as the cupy chain forms them
    if width == 0:
        return out
    ker = kernel(cp, xd.dtype.type)
    threads = block_size_for(ker, work_items=rows, pow2=True, max_width=256)  # the tree halves blockDim.x over 256-wide shared scratch
    # Intentional float64: the noise draw is double precision, as the cupy chain adds it
    ker((width,), (threads,), (xd, np.int64(rows), cp.ascontiguousarray(draw_dev, dtype=cp.float64), keep if keep is not None else np.uint64(0), np.int64(n_keep), out))
    return out
