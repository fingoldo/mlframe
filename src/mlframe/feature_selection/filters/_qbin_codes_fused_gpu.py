"""Equi-frequency bin codes of a resident column in three launches: the sort, one block for the edges and one search.

``_sync_free_qbin_codes`` built the edges with about two dozen cupy launches on ``nbins + 1`` values (the quantile positions, two gathers, the interpolation, the duplicate and end-point
exclusion, a second sort) and then cast the column to double for ``searchsorted``. Here one block of ``nbins + 1`` threads does the edges: each thread repeats the cupy chain's
operations on its edge in the same order and rounding (``_rn`` intrinsics, so no operation is contracted into a fused multiply-add the separate launches did not do), the
exclusions are block-wide, and the sorted edges come from a rank select (NaN last, as the sort puts it). The search kernel reads the column in its own dtype and counts the edges at or
below each value in numpy's order (NaN after everything), the ``side="right"`` count, so no double copy of the column is made. The codes equal those of the chain bit for bit.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

#: Most edges (``nbins + 1``) the one-block edge kernel takes: one thread an edge.
MAX_EDGES = 1024

_EDGES_SRC = r"""
// one block, one thread per quantile edge; {REAL} is the column dtype
__device__ __forceinline__ bool sorts_before(const {ACC} a, const {ACC} b) { return a < b || (isnan(b) && !isnan(a)); }

extern "C" __global__ void qbin_edges(const {REAL}* __restrict__ xs, const long long n, const int nb1, const {ACC} step, {ACC}* __restrict__ e2)
{
    __shared__ {ACC} e[1024];
    __shared__ {ACC} v[1024];
    const int i = threadIdx.x;
    const bool live = i < nb1;
    if (live) {
        // cupy.linspace(0, 100, nb1): 0 + i * step, the last one set to 100 exactly
        const {ACC} q = (i == nb1 - 1) ? 100.0 : __dmul_rn(({ACC})i, step);
        const {ACC} pos = __dmul_rn(__ddiv_rn(q, 100.0), ({ACC})(n - 1));
        const long long lo = (long long)floor(pos);
        const long long hi = min(lo + 1, n - 1);
        const {ACC} frac = __dsub_rn(pos, ({ACC})lo);
        const {REAL} a = xs[lo], b = xs[hi];
        const {REAL} diff = b - a;  // in the column dtype, as the chain's gather difference
        e[i] = frac >= 0.5 ? __dsub_rn(({ACC})b, __dmul_rn(({ACC})diff, __dsub_rn(1.0, frac))) : __dadd_rn(({ACC})a, __dmul_rn(({ACC})diff, frac));
    }
    __syncthreads();
    const {ACC} emin = e[0], emax = e[nb1 - 1];
    {ACC} mine = 0;
    bool interior = false;
    if (live) {
        mine = e[i];
        interior = (mine > emin) && (mine < emax);
    }
    const bool has_interior = __syncthreads_or(interior);
    if (live) {
        const bool dup = i > 0 && mine == e[i - 1];
        const bool excl = (mine == emin) || dup || (has_interior && mine == emax);
        v[i] = excl ? ({ACC})__longlong_as_double(0x7ff0000000000000LL) : mine;  // +inf
    }
    __syncthreads();
    if (live) {
        const {ACC} x = v[i];
        int rank = 0;
        for (int j = 0; j < nb1; ++j) {
            const {ACC} y = v[j];
            if (sorts_before(y, x) || (j < i && !sorts_before(x, y))) ++rank;
        }
        e2[rank] = x;
    }
}
"""

_MODULES: dict = {}
_LOCK = threading.Lock()


def kernel_edges(cp: Any, real: Any = np.float32) -> Any:
    """``qbin_edges`` for a column of ``real`` (float32 or double) values, compiled once per process and dtype; registry factory.

    Profiled: see :func:`qbin_codes_fused` (5.9 us at 11 edges)."""
    from ._kernel_types import ctype_of, render

    key = ctype_of(real)
    with _LOCK:
        mod = _MODULES.get(key)
        if mod is None:
            # Intentional float64: the edges are double, as the chain's interpolation promotes them
            mod = _MODULES[key] = cp.RawModule(code=render(_EDGES_SRC, real=real, acc=np.float64))
        return mod.get_function("qbin_edges")


_SEARCH: dict = {}
# the value is compared with the double edge as it is: the comparison promotes a float32 value to double exactly, as the chain's searchsorted did
_SEARCH_BODY = r"""
int lo = 0, hi = m;
while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    const bool x_before = x < e2[mid] || (isnan(e2[mid]) && !isnan(x));
    if (x_before) hi = mid; else lo = mid + 1;
}
code = lo;
"""


def _search_kernel(cp: Any, real: Any = None) -> Any:
    """The ``side="right"`` count of the sorted double edges at or below each value (numpy's order: NaN after everything), read in the column's own dtype (an elementwise kernel, built
    offline by the elementwise gate)."""
    with _LOCK:
        fn = _SEARCH.get("search")
        if fn is None:
            fn = _SEARCH["search"] = cp.ElementwiseKernel(
                # Intentional float64: the edge table the search reads is double, as the chain's searchsorted saw it
                "T x, raw float64 e2, int32 m",
                "int64 code",
                _SEARCH_BODY,
                "mlframe_qbin_search",
            )
        return fn


def qbin_codes_fused(cp: Any, xd: Any, xs: Any, nbins: int) -> Optional[Any]:
    """The int64 bin codes of the 1-D column ``xd`` from its ascending sort ``xs``, equal to the cupy chain of ``_sync_free_qbin_codes``; ``None`` when the route does not apply
    (another dtype, more than ``MAX_EDGES`` edges or an empty column).

    Profiled (nvprof and interleaved warm timings, GTX 1050 Ti at 1733 MHz, 60 C, 100000 float32 rows, 10 bins): 618 us a call against 2474 us for the chain, the sort included in both.
    ``qbin_edges`` 5.9 us (one block by construction: SM efficiency 11 percent, no local memory); the search 29.9 us, occupancy 0.90, store efficiency 100 percent, IPC 1.44, no local memory."""
    nb1 = int(nbins) + 1
    n = int(xd.size)
    if xd.dtype not in (cp.float32, cp.float64) or xs.dtype != xd.dtype or not 2 <= nb1 <= MAX_EDGES or n == 0:  # Intentional float64: a dispatch on the input dtype, not a cast
        return None
    e2 = cp.empty(nb1, dtype=cp.float64)  # Intentional float64: the edges are double, as the chain's interpolation promotes them
    threads = (nb1 + 31) // 32 * 32
    step = 100.0 / float(nb1 - 1)
    kernel_edges(cp, xd.dtype)((1,), (threads,), (cp.ascontiguousarray(xs), np.int64(n), np.int32(nb1), step, e2))  # launch-ok: one thread per edge, the exclusions are block-wide
    return _search_kernel(cp)(xd, e2, np.int32(nb1))
