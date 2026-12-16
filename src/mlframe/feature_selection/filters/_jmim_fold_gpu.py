"""The JMIM fold of a chunk of references in one launch: for every candidate column the clipped joint MI ``max(H(x, z) + H(y) - H(x, z, y), 0)`` against each reference ``z`` of the chunk,
and the running minimum over the references.

The device JMIM (:func:`_orthogonal_jmim_fe._jmim_scores_device`) counted two joint histograms per reference (``(x, z)`` and ``(x, z, y)``), reduced each to an entropy and combined them with four
elementwise launches: about a dozen launches per reference, 2000 histogram zero fills in the 100000 x 1000 fit. The ``(x, z)`` counts are the ``(x, z, y)`` counts summed over ``y`` (the joint code
is ``yz = y * kz + z``), so one histogram per reference holds both. The references of a chunk are counted into one zeroed buffer and this kernel reads every reference's slice: one zero fill, one
histogram launch per reference and one launch for the scores.

Each entropy takes ``c ln c`` from the table of ``rows_ent_nnz_i32_lut1`` and closes with its formula, so the scores equal the per-reference form up to the order of the sums (the cells are\nsplit over another thread count).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._kernel_types import render
from ._raw_module_cache import RawModuleCache

_SRC = r"""
// the closing formula of rows_ent_nnz_i32_lut1: c ln c from the table (a 64-bit log above it), H = (ln(n) * sum c - sum c ln c) / n
__device__ __forceinline__ {ACC} xlogx_of(const int c, const {ACC}* __restrict__ xlogx, const int nmax) {
    return (c <= nmax) ? xlogx[c] : ({ACC})c * log(({ACC})c);
}

__device__ __forceinline__ {ACC} block_entropy({ACC} s, long long c, {ACC}* sh_s, long long* sh_c, const {ACC} log_n, const {ACC} inv_n) {
    const int tid = threadIdx.x;
    sh_s[tid] = s; sh_c[tid] = c;
    __syncthreads();
    for (int h = blockDim.x >> 1; h > 0; h >>= 1) {
        if (tid < h) { sh_s[tid] += sh_s[tid + h]; sh_c[tid] += sh_c[tid + h]; }
        __syncthreads();
    }
    const {ACC} out = (log_n * ({ACC})sh_c[0] - sh_s[0]) * inv_n;
    __syncthreads();
    return out;
}

// grid (columns), block (a power of two, at most 256): reference r's counts start at counts + r * ref_stride, laid out (column, x, yz) with yz = y * kz[r] + z, as _batched_joint_counts2
// writes them; out[column] = min(out[column], min over r of max(H(x, z) + h_y - H(x, z, y), 0))
extern "C" __global__ void jmim_fold_refs(const int* __restrict__ counts, const int* __restrict__ kz, const int refs, const int columns, const int kx, const int ky,
                                          const long long ref_stride, const {ACC}* __restrict__ xlogx, const int nmax, const {ACC} inv_n, const {ACC} log_n, const {ACC} h_y,
                                          {ACC}* __restrict__ out) {
    __shared__ {ACC} sh_s[256];
    __shared__ long long sh_c[256];
    const int col = blockIdx.x;
    if (col >= columns) return;
    const int tid = threadIdx.x;
    {ACC} best = out[col];
    for (int r = 0; r < refs; ++r) {
        const int kzr = kz[r];
        const long long kb = (long long)ky * kzr;
        const long long m = (long long)kx * kb;
        const int* c = counts + (long long)r * ref_stride + (long long)col * m;
        {ACC} s3 = 0.0; long long c3 = 0;
        for (long long i = tid; i < m; i += blockDim.x) {
            const int ci = c[i];
            if (ci > 0) { s3 += xlogx_of(ci, xlogx, nmax); c3 += ci; }
        }
        {ACC} s2 = 0.0; long long c2 = 0;
        const long long m2 = (long long)kx * kzr;
        for (long long j = tid; j < m2; j += blockDim.x) {
            const long long x = j / kzr, z = j - x * kzr;
            const int* cx = c + x * kb + z;
            int t = 0;
            for (int y = 0; y < ky; ++y) t += cx[(long long)y * kzr];
            if (t > 0) { s2 += xlogx_of(t, xlogx, nmax); c2 += t; }
        }
        const {ACC} h3 = block_entropy(s3, c3, sh_s, sh_c, log_n, inv_n);
        const {ACC} h2 = block_entropy(s2, c2, sh_s, sh_c, log_n, inv_n);
        best = fmin(best, fmax(h2 + h_y - h3, 0.0));
    }
    if (tid == 0) out[col] = best;
}
"""
_MODULE = RawModuleCache(render(_SRC, real=np.float32, acc=np.float64))  # Intentional float64: the entropies are double sums, as the host JMIM forms them
def kernel(cp: Any, real: Any = None) -> Any:
    """``jmim_fold_refs`` (integer counts, double accumulators; ``real`` unused); registry factory."""
    return _MODULE.get(cp).get_function("jmim_fold_refs")


def fold_refs(cp: Any, counts: Any, kz: np.ndarray, kx: int, ky: int, n: int, h_y: float, out: Any) -> None:
    """Fold the references counted in ``counts`` ((refs, ref_stride) int32, reference ``r``'s (columns, kx, ky * kz[r]) counts at the start of row ``r``) over ``n`` rows into ``out``
    (columns,) in place."""
    from pyutilz.performance.gpu_hw_launch import block_size_for

    from ._fe_batched_mi_cmi_lut import _xlogx_table

    refs, stride = int(counts.shape[0]), int(counts.shape[1])
    columns = int(out.shape[0])
    kz_dev = cp.asarray(np.ascontiguousarray(kz, dtype=np.int32))
    ker = kernel(cp)
    threads = block_size_for(ker, work_items=kx * ky * int(np.max(kz)), pow2=True, max_width=256)  # the tree halves blockDim.x over 256-wide shared scratch
    # Intentional float64: the entropy scale, ln(n) and H(y) are the host's doubles
    args = (counts, kz_dev, np.int32(refs), np.int32(columns), np.int32(kx), np.int32(ky), np.int64(stride), _xlogx_table(cp, int(n)), np.int32(n), np.float64(1.0 / n), np.float64(np.log(n)), np.float64(h_y), out)
    ker((columns,), (threads,), args)  # launch-ok: one launch per group of references
