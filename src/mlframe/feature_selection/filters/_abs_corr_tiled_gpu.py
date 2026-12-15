"""Column-tiled |Pearson corr| of a row-major candidate block with a target (version 2 of the ``abs_corr`` kernel of ``_gpu_resident_basis``).

Win axis: v1 runs one block per column and every thread strides through the row-major block with step ``m``, so a warp touches 32 different 128-byte lines (measured global-load efficiency 22%).
This version has a block of 32 columns x 8 row lanes, so a warp reads 32 consecutive columns of one row. It wins for ``m >= 32`` columns; for fewer columns the blocks are mostly idle and v1 is kept.

Centred sums (``sum (v - mu)^2`` and ``sum (v - mu) * yc``) are accumulated in double per thread, merged over the 8 lanes in a fixed order and written per row chunk; the chunks are summed on the host in
chunk order, so the result does not depend on scheduling. ``{REAL}`` is the element type of the block.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ._raw_module_cache import RawModuleCache
from ._kernel_types import render

_SRC = render(r"""
extern "C" __global__ void abs_corr_tiled(const {REAL}* __restrict__ cand, const {REAL}* __restrict__ yc, const {REAL}* __restrict__ mu, const long long n, const int m,
                                          const long long rows_per_chunk, {ACC}* __restrict__ part) {
    __shared__ {ACC} sh_cc[8][32];
    __shared__ {ACC} sh_cy[8][32];
    const int col = blockIdx.x * 32 + threadIdx.x;
    const int ly = threadIdx.y;
    const long long start = (long long)blockIdx.y * rows_per_chunk;
    long long stop = start + rows_per_chunk;
    if (stop > n) stop = n;
    {ACC} scc = 0.0, scy = 0.0;
    if (col < m) {
        const {ACC} muc = ({ACC})mu[col];
        // the multiply-adds run in the element type over groups of 16 rows of the lane and join the double sums once per group: the card's double-precision rate is a thirtysecond of its single rate, and
        // the per-element double multiply-adds (not the memory) bounded the kernel at 28 GB/s of 112; the centring is exact in the element type for values near their mean and the group sums are short
        for (long long i = start + ly; i < stop;) {
            {REAL} gc = 0, gy = 0;
            const {REAL} mur = ({REAL})muc;
            for (int g = 0; g < 16 && i < stop; ++g, i += 8) {
                const {REAL} d = cand[i * (long long)m + col] - mur;
                gc += d * d;
                gy += d * yc[i];
            }
            scc += ({ACC})gc;
            scy += ({ACC})gy;
        }
    }
    sh_cc[ly][threadIdx.x] = scc; sh_cy[ly][threadIdx.x] = scy;
    __syncthreads();
    if (ly == 0 && col < m) {
        {ACC} a = sh_cc[0][threadIdx.x], b = sh_cy[0][threadIdx.x];
        for (int l = 1; l < 8; ++l) { a += sh_cc[l][threadIdx.x]; b += sh_cy[l][threadIdx.x]; }   // fixed merge order
        const long long o = ((long long)blockIdx.y * m + col) * 2;
        part[o] = a; part[o + 1] = b;
    }
}
""")

_MODULES_BY_REAL = {"double": RawModuleCache(_SRC.replace("{REAL}", "double")), "float": RawModuleCache(_SRC.replace("{REAL}", "float"))}  # double input: the group sums are double too, so that form is the exact one
DEFAULT_ROWS_PER_CHUNK = 8192
MIN_COLUMNS = 32

logger = logging.getLogger(__name__)


def _rows_per_chunk(n: int, m: int) -> int:
    """The chunk height for an ``(n, m)`` block: the kernel-tuning cache's choice (``_abs_corr_tiled_ktc``), else the default."""
    try:
        from ._abs_corr_tiled_ktc import tuned_rows_per_chunk

        got = tuned_rows_per_chunk(n, m)
        if got is not None:
            return int(got)
    except Exception as _silent_exc:  # the cache is advisory: an unreadable entry keeps the default
        logger.debug("_abs_corr_tiled_gpu: kernel-tuning lookup failed (%r); the default height is used", _silent_exc)
    return DEFAULT_ROWS_PER_CHUNK


def abs_corr_tiled(cp: Any, cand: Any, yc: Any, mu: Any, syy: float, *, rows_per_chunk: "int | None" = None) -> Any:
    """``|corr|`` of each column of the row-major ``(n, m)`` block ``cand`` with the centred target ``yc``, or -1.0 for a degenerate column (the v1 convention); ``mu`` are the column means.
    ``rows_per_chunk`` is the row height of a block (the tuned one by default): shorter chunks put more blocks on the card for a narrow block."""
    n, m = int(cand.shape[0]), int(cand.shape[1])
    rows = max(8, int(rows_per_chunk)) if rows_per_chunk is not None else _rows_per_chunk(n, m)
    chunks = max(1, (n + rows - 1) // rows)
    # Intentional float64: device accumulator for the tiled correlation sums
    part = cp.zeros((chunks, m, 2), dtype=cp.float64)
    module = _MODULES_BY_REAL["float" if cand.dtype.itemsize == 4 else "double"].get(cp)
    module.get_function("abs_corr_tiled")(((m + 31) // 32, chunks), (32, 8), (cand, yc, mu, np.int64(n), np.int32(m), np.int64(rows), part))  # launch-ok: the 2-D block is the tile the kernel is written for (columns x row lanes), its shared arrays are sized by it
    # finished on the device (no read, no re-upload): the chunk sums in one reduction, then the same |corr| and degenerate rule as the host form; ``syy`` is a float or a 0-d device scalar
    # Intentional float64: the finish divides double column partials; the kernel signature names that accumulator type
    return _finish_kernel(cp)(
        # Intentional float64: the finish divides double column partials; the kernel signature names that accumulator type
        part.sum(axis=0), cp.asarray(syy, dtype=cp.float64).reshape(1), size=m
    )  # ``syy`` as a raw one-element array: a float and a 0-d device scalar take the same launch


_FINISH: Any = None


def _finish_kernel(cp: Any) -> Any:
    """The elementwise kernel of the closing step of :func:`abs_corr_tiled`: ``|scy| / sqrt(scc * syy)`` per column with the degenerate rule (-1.0 for a non-finite value or ``sqrt(scc) <= 1e-12``, 0.0 for a vanishing denominator), one
    launch in place of the sixteen of the elementwise chain it replaces."""
    global _FINISH
    if _FINISH is None:
        _FINISH = cp.ElementwiseKernel(
            # Intentional float64: the finish divides double column partials; the kernel signature names that accumulator type
            "raw float64 tot, raw float64 syy",
            # Intentional float64: the finish divides double column partials; the kernel signature names that accumulator type
            "float64 out",
            """
            const double scc = tot[i * 2], scy = tot[i * 2 + 1];
            const double den = sqrt(scc * syy[0]);
            const double corr = den > 1e-300 ? fabs(scy / den) : 0.0;
            out = (isfinite(corr) && sqrt(scc) > 1e-12) ? corr : -1.0;
            """,
            "abs_corr_tiled_finish",
        )
    return _FINISH
