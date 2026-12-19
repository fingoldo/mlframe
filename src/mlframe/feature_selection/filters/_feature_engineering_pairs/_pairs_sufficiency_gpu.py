"""The winner's half of the pair sufficiency test (:func:`_pairs_sufficiency.pair_regression_stats`) on the device, for a winner column that is still on the device.

The test fits three ridge smooths out of fold. Only the 1-D smooth ``g`` reads the winning column, and only through the average ranks of its subsampled rows. On the deferred pair-search path
the column lives on the device, and the host form copied it back for every tested pair (9.6 MB of the 16 MB the strict pair-search audit copied back). Here the ranks, the per-fold moments of the
hat basis, the held-out ridge solves and the out-of-fold error sums stay on the device: six doubles come back per tested pair.

The moments are summed in a fixed order (a thread per (fold, hat) cell walks its row segment in order, the segments are then added in order), so a call returns the same bits every time. The host
form accumulates the sparse products in float32 over a whole fold; here a segment of at most 1024 rows is summed in float32 and the segments in double, so the statistics agree to float32 rounding of
the moments.
"""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from .._kernel_types import render
from .._raw_module_cache import RawModuleCache

# Per fold, the compact moments of the ``g`` basis (an intercept and HATS_1D hats, a row touching two neighbouring hats ``j``, ``j + 1`` with weights ``w1``, ``w2``), ``K`` = HATS_1D:
#   [0] rows of the fold (the intercept's own Gram entry), [1] sum y, [2 + j] sum of the weights at hat j (the intercept x hat j entries), [2 + K + j] sum of the squared weights at hat j,
#   [2 + 2K + j] sum of w1 * w2 of the rows whose first hat is j (the hat j x hat j + 1 entry), [2 + 3K + j] sum of the weight times y at hat j.
_MOMENTS_SRC = r"""
__device__ __forceinline__ void hat_cell(const {REAL} u, const int k, int* first, {REAL}* w1, {REAL}* w2) {
    const {REAL} pos = __fmul_rn(u, ({REAL})(k - 1));  // no contraction into a fused multiply-add: the host computes the product and the difference separately in float32
    int f = (int)floor(pos);
    if (f > k - 2) f = k - 2;
    *first = f;
    *w1 = __fsub_rn(({REAL})1, __fsub_rn(pos, ({REAL})f));
    *w2 = __fsub_rn(({REAL})1, *w1);
}

// grid (segments), block (folds * k): the block first stages its segment's rows in shared memory (coalesced loads, the hat cell computed once per row), then thread (fold, hat) walks
// them in order and keeps its cell's sums in registers; partial[seg][fold][...]
extern "C" __global__ void hat_fold_moments(const {REAL}* __restrict__ u, const {REAL}* __restrict__ y, const signed char* __restrict__ fold, const int n, const int seg_len, const int k,
                                            const int nf, {ACC}* __restrict__ partial) {
    extern __shared__ unsigned char smem[];
    {REAL}* s_w1 = ({REAL}*)smem;
    {REAL}* s_y = s_w1 + seg_len;
    short* s_first = (short*)(s_y + seg_len);
    signed char* s_fold = (signed char*)(s_first + seg_len);
    const int lo = blockIdx.x * seg_len;
    const int rows = min(n, lo + seg_len) - lo;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        int f; {REAL} w1, w2;
        hat_cell(u[lo + r], k, &f, &w1, &w2);
        s_first[r] = (short)f;
        s_w1[r] = w1;
        s_y[r] = y[lo + r];
        s_fold[r] = fold[lo + r];
    }
    __syncthreads();
    const int cell = threadIdx.x;
    if (cell >= nf * k) return;
    const int my_fold = cell / k, j = cell - my_fold * k;
    // a segment's sums in {REAL} (the host forms the whole fold's sums in float32; fp64 rates are 1/32 on consumer cards and bound the loop), the segments added in {ACC}
    {REAL} cnt = ({REAL})0, sy = ({REAL})0, c = ({REAL})0, d = ({REAL})0, e = ({REAL})0, m = ({REAL})0;
    for (int r = 0; r < rows; ++r) {
        if (s_fold[r] != my_fold) continue;
        const int f = s_first[r];
        const {REAL} w1 = s_w1[r];
        const {REAL} yr = s_y[r];
        if (j == 0) { cnt += ({REAL})1; sy = __fadd_rn(sy, yr); }
        {REAL} w;
        if (f == j) { w = w1; e = __fadd_rn(e, __fmul_rn(w1, __fsub_rn(({REAL})1, w1))); }
        else if (f + 1 == j) w = __fsub_rn(({REAL})1, w1);
        else continue;
        c = __fadd_rn(c, w);
        d = __fadd_rn(d, __fmul_rn(w, w));
        m = __fadd_rn(m, __fmul_rn(w, yr));  // the float32 product the host's sparse product forms
    }
    const int stride = 2 + 4 * k;
    {ACC}* out = partial + ((long long)blockIdx.x * nf + my_fold) * stride;
    if (j == 0) { out[0] = ({ACC})cnt; out[1] = ({ACC})sy; }
    out[2 + j] = ({ACC})c;
    out[2 + k + j] = ({ACC})d;
    out[2 + 2 * k + j] = ({ACC})e;
    out[2 + 3 * k + j] = ({ACC})m;
}

// thread per moment: the segments' partials added in segment order
extern "C" __global__ void hat_fold_moments_sum(const {ACC}* __restrict__ partial, const int segments, const int width, {ACC}* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    {ACC} s = 0.0;
    for (int g = 0; g < segments; ++g) s += partial[(long long)g * width + i];
    out[i] = s;
}

// thread per row: the out-of-fold fitted value in the host's order (intercept, first hat, second hat), and the absolute and squared residuals
extern "C" __global__ void hat_oof_errors(const {REAL}* __restrict__ u, const {REAL}* __restrict__ y, const signed char* __restrict__ fold, const {ACC}* __restrict__ weights, const int n,
                                          const int k, {ACC}* __restrict__ absolute, {ACC}* __restrict__ squared) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    int f; {REAL} w1, w2;
    hat_cell(u[r], k, &f, &w1, &w2);
    const {ACC}* w = weights + (long long)fold[r] * (k + 1);
    {ACC} fit = w[0];
    fit = __dadd_rn(fit, __dmul_rn(({ACC})w1, w[1 + f]));
    fit = __dadd_rn(fit, __dmul_rn(({ACC})w2, w[2 + f]));
    const {ACC} res = __dsub_rn(({ACC})y[r], fit);
    absolute[r] = fabs(res);
    squared[r] = __dmul_rn(res, res);
}

#define MAX_W 32
// one thread per fold: the ridge normal equations of the g basis without that fold, A = (sum of the fold Gram matrices - the fold's) + penalty I, b likewise from the moments, in the host's order
// (the folds added first to last, the fold subtracted, the ridge added); the Gram matrix is the intercept row and column and the tridiagonal hats. Solved by Cholesky; a pivot that is not
// positive sets out[4] (the host route then answers, as the host LU fallback would)
extern "C" __global__ void hat_fold_solve(const {ACC}* __restrict__ moments, const int k, const int nf, const {ACC} penalty, {ACC}* __restrict__ weights, {ACC}* __restrict__ out) {
    const int f = threadIdx.x;
    if (f >= nf) return;
    const int w = k + 1, stride = 2 + 4 * k;
    {ACC} a[MAX_W * MAX_W];
    {ACC} b[MAX_W];
    for (int i = 0; i < w * w; ++i) a[i] = 0.0;
    for (int i = 0; i < w; ++i) b[i] = 0.0;
    for (int g = 0; g <= nf; ++g) {  // g == nf: the held-out fold, subtracted
        const {ACC}* m = moments + (long long)(g == nf ? f : g) * stride;
        const {ACC} sgn = g == nf ? -1.0 : 1.0;
        a[0] += sgn * m[0];
        b[0] += sgn * m[1];
        for (int j = 0; j < k; ++j) {
            a[1 + j] += sgn * m[2 + j];
            a[(1 + j) * w + 1 + j] += sgn * m[2 + k + j];
            if (j + 1 < k) a[(1 + j) * w + 2 + j] += sgn * m[2 + 2 * k + j];
            b[1 + j] += sgn * m[2 + 3 * k + j];
        }
    }
    for (int i = 0; i < w; ++i) a[i * w + i] += penalty;
    for (int i = 0; i < w; ++i)  // the upper triangle holds the matrix; mirror it for the factorisation
        for (int j = i + 1; j < w; ++j) a[j * w + i] = a[i * w + j];
    for (int j = 0; j < w; ++j) {  // lower Cholesky in place: A = L L^T
        {ACC} d = a[j * w + j];
        for (int p = 0; p < j; ++p) d -= a[j * w + p] * a[j * w + p];
        if (!(d > 0.0)) { out[4] = 1.0; return; }
        const {ACC} l = sqrt(d);
        a[j * w + j] = l;
        for (int i = j + 1; i < w; ++i) {
            {ACC} v = a[i * w + j];
            for (int p = 0; p < j; ++p) v -= a[i * w + p] * a[j * w + p];
            a[i * w + j] = v / l;
        }
    }
    for (int i = 0; i < w; ++i) {  // L z = b
        {ACC} v = b[i];
        for (int p = 0; p < i; ++p) v -= a[i * w + p] * b[p];
        b[i] = v / a[i * w + i];
    }
    for (int i = w - 1; i >= 0; --i) {  // L^T x = z
        {ACC} v = b[i];
        for (int p = i + 1; p < w; ++p) v -= a[p * w + i] * b[p];
        b[i] = v / a[i * w + i];
    }
    for (int i = 0; i < w; ++i) weights[(long long)f * w + i] = b[i];
}

// hat_fold_solve on the structure of the system: the hats block is tridiagonal and only the intercept row and column are dense, so with the intercept ordered LAST the Cholesky factor is
// bidiagonal over the hats plus one dense last row, O(k) work in a few short arrays (hat_fold_solve keeps the dense w x w matrix in local memory and does O(w^3) work). The same Gram
// sums, the same ridge, and a pivot that is not positive sets out[4]; the weights equal hat_fold_solve's by rounding (a symmetric reordering of the same factorisation).
extern "C" __global__ void hat_fold_solve_arrow(const {ACC}* __restrict__ moments, const int k, const int nf, const {ACC} penalty, {ACC}* __restrict__ weights, {ACC}* __restrict__ out) {
    // shared: tot[stride] (every moment summed over the folds, first to last), then per fold four k-long arrays (diagonal, subdiagonal, last row, right-hand side)
    extern __shared__ {ACC} sh[];
    const int stride = 2 + 4 * k;
    {ACC}* tot = sh;
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {  // a thread per moment, the folds added in order (the sums hat_fold_solve forms)
        {ACC} v = 0.0;
        for (int g = 0; g < nf; ++g) v += moments[(long long)g * stride + i];
        tot[i] = v;
    }
    __syncthreads();
    const int f = threadIdx.x;
    if (f >= nf) return;
    // coalescing-ok: one block, a thread per fold (nf of them, about 5) reading its own (2 + 4k)-long moment row once, after the coalesced fold sums above; L2-resident and off the time
    const {ACC}* m = moments + (long long)f * stride;  // the held-out fold, subtracted
    {ACC}* dg = sh + stride + (long long)f * 4 * k;
    {ACC}* up = dg + k;
    {ACC}* c = up + k;
    {ACC}* bt = c + k;
    const {ACC} a00 = (tot[0] - m[0]) + penalty;
    const {ACC} b0 = tot[1] - m[1];
    for (int j = 0; j < k; ++j) {
        c[j] = tot[2 + j] - m[2 + j];
        dg[j] = tot[2 + k + j] - m[2 + k + j];
        up[j] = j + 1 < k ? tot[2 + 2 * k + j] - m[2 + 2 * k + j] : 0.0;
        bt[j] = tot[2 + 3 * k + j] - m[2 + 3 * k + j];
    }
    // the hats block T = L_T L_T^T, L_T bidiagonal: dg[] becomes the RECIPROCAL of its diagonal (one rsqrt a pivot, no division on the serial chain), up[] its subdiagonal
    for (int j = 0; j < k; ++j) {
        {ACC} d = dg[j] + penalty;
        if (j > 0) {
            up[j - 1] = up[j - 1] * dg[j - 1];
            d -= up[j - 1] * up[j - 1];
        }
        if (!(d > 0.0)) { out[4] = 1.0; return; }
        dg[j] = rsqrt(d);
    }
    // the last row l of the factor: L_T l = c (stored over c), and its diagonal entry
    {ACC} last = a00;
    for (int j = 0; j < k; ++j) {
        {ACC} v = c[j];
        if (j > 0) v -= up[j - 1] * c[j - 1];
        c[j] = v * dg[j];
        last -= c[j] * c[j];
    }
    if (!(last > 0.0)) { out[4] = 1.0; return; }
    const {ACC} r_last = rsqrt(last);
    // L z = b (z over bt, then the intercept's), L^T x = z
    {ACC} z0 = b0;
    for (int j = 0; j < k; ++j) {
        {ACC} v = bt[j];
        if (j > 0) v -= up[j - 1] * bt[j - 1];
        bt[j] = v * dg[j];
        z0 -= c[j] * bt[j];
    }
    const {ACC} x0 = (z0 * r_last) * r_last;  // the last component of z, then of x
    for (int j = k - 1; j >= 0; --j) {
        {ACC} v = bt[j] - c[j] * x0;
        if (j + 1 < k) v -= up[j] * bt[j + 1];
        bt[j] = v * dg[j];
    }
    weights[(long long)f * (k + 1)] = x0;
    for (int j = 0; j < k; ++j) weights[(long long)f * (k + 1) + 1 + j] = bt[j];
}

// thread per row: the out-of-fold residual as hat_oof_errors computes it, and the block's sums of |r|, r^2, d - d0 and (d - d0)^2 (d = |r| - ten_abs[r], d0 the d of row 0, a shift that keeps the
// variance of d from cancelling) by a fixed tree: partial[block][4]; thread 0 writes d0 to out[5]
extern "C" __global__ void hat_oof_error_sums(const {REAL}* __restrict__ u, const {REAL}* __restrict__ y, const signed char* __restrict__ fold, const {ACC}* __restrict__ weights,
                                              const {ACC}* __restrict__ ten_abs, const int n, const int k, {ACC}* __restrict__ partial, {ACC}* __restrict__ out) {
    __shared__ {ACC} red[4][256];
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    {ACC} s_abs = 0.0, s_sq = 0.0, s_d = 0.0, s_d2 = 0.0;
    if (r < n) {
        int f; {REAL} w1, w2;
        hat_cell(u[0], k, &f, &w1, &w2);
        const {ACC}* w0 = weights + (long long)fold[0] * (k + 1);
        {ACC} fit0 = w0[0];
        fit0 = __dadd_rn(fit0, __dmul_rn(({ACC})w1, w0[1 + f]));
        fit0 = __dadd_rn(fit0, __dmul_rn(({ACC})w2, w0[2 + f]));
        const {ACC} d0 = fabs(__dsub_rn(({ACC})y[0], fit0)) - ten_abs[0];
        if (r == 0) out[5] = d0;
        hat_cell(u[r], k, &f, &w1, &w2);
        const {ACC}* w = weights + (long long)fold[r] * (k + 1);
        {ACC} fit = w[0];
        fit = __dadd_rn(fit, __dmul_rn(({ACC})w1, w[1 + f]));
        fit = __dadd_rn(fit, __dmul_rn(({ACC})w2, w[2 + f]));
        const {ACC} res = __dsub_rn(({ACC})y[r], fit);
        const {ACC} a = fabs(res);
        const {ACC} d = a - ten_abs[r] - d0;
        s_abs = a;
        s_sq = __dmul_rn(res, res);
        s_d = d;
        s_d2 = d * d;
    }
    red[0][threadIdx.x] = s_abs; red[1][threadIdx.x] = s_sq; red[2][threadIdx.x] = s_d; red[3][threadIdx.x] = s_d2;
    __syncthreads();
    for (int h = blockDim.x >> 1; h > 0; h >>= 1) {
        if (threadIdx.x < h) for (int v = 0; v < 4; ++v) red[v][threadIdx.x] += red[v][threadIdx.x + h];
        __syncthreads();
    }
    if (threadIdx.x < 4) partial[(long long)blockIdx.x * 4 + threadIdx.x] = red[threadIdx.x][0];
}
"""
# {REAL}: the float32 ranks and target rows the host form also reads (the round-to-nearest intrinsics below are the float32 ones); {ACC}: the double sums
_MODULE = RawModuleCache(render(_MOMENTS_SRC, real=np.float32, acc=np.float64))  # Intentional float64: the moments and residuals are double sums, as on the host
_SHARED_LOCK = threading.Lock()
_SHARED: list = []  # [(content key, y device, folds device)], newest last: every tested pair of a fit has the same standardised target rows and folds
_SHARED_MAX = 2
_MAX_SEG_LEN = 1024  # rows of one segment at most (13 KB of shared memory; a float32 count stays exact and a float32 sum of so few terms keeps 7 digits)
_SEGMENTS = 64  # row segments of the moments pass: 64 blocks of folds x hats threads (100 at the defaults) fill a small card; more segments add partials to sum and no speed
_RANK_FINISH: Any = None
_MAX_SOLVE_WIDTH = 32  # MAX_W of the solve kernels: the intercept and up to 31 hats in a thread's local arrays


def _rank_finish_kernel(cp: Any) -> Any:
    """Elementwise over the sorted positions: the average 0-based rank of the tie run of position ``i`` (``start + (count - 1) / 2``), mapped into (0, 1) as float32 and written to its row."""
    global _RANK_FINISH
    if _RANK_FINISH is None:
        _RANK_FINISH = cp.ElementwiseKernel(
            "int64 order, int64 dense, raw int64 starts, raw int64 counts, float64 n",  # Intentional float64: the host maps the double average ranks into (0, 1) in double
            "raw float32 u",
            "u[order] = (starts[dense] + (counts[dense] - 1) * 0.5 + 0.5) / n;",  # the integer counts promote to the double n; the store rounds to float32
            "mlframe_sufficiency_rank_finish",
        )
    return _RANK_FINISH


def device_rank01(cp: Any, x: Any) -> Optional[Any]:
    """float32 device ``_rank01`` of the device vector ``x`` (average ranks of tied values, ``(rank + 0.5) / n``), bit-equal to the host form; ``None`` when ``x`` holds a non-finite value (the host form
    replaces those by the median, and the caller then takes the host route)."""
    from .._device_finite import all_finite
    from .._device_sort_safe import device_argsort

    # Intentional float64: the host ranks the values in double (ties are equal doubles of the float32 values)
    v = x.astype(cp.float64, copy=False)
    n = int(v.shape[0])
    if not bool(all_finite(cp, v)):
        return None
    order = device_argsort(v)
    srt = v[order]
    new = cp.empty(n, dtype=cp.int64)
    new[0] = 0
    cp.not_equal(srt[1:], srt[:-1], out=new[1:], casting="unsafe")
    dense = cp.cumsum(new)
    counts = cp.bincount(dense)
    starts = cp.cumsum(counts) - counts
    u = cp.empty(n, dtype=cp.float32)
    _rank_finish_kernel(cp)(order, dense, starts, counts, float(n), u)
    return u


def _shared_rows(cp: Any, y_std: np.ndarray, folds: np.ndarray) -> "tuple[Any, Any]":
    """Device copies of the standardised target rows and the fold ids, uploaded once per content (the pairs of a fit share them: one upload instead of one per tested pair)."""
    from xxhash import xxh3_64_intdigest

    from mlframe._array_buffer import array_buffer

    key = (int(y_std.size), xxh3_64_intdigest(array_buffer(y_std)), xxh3_64_intdigest(array_buffer(folds)))
    with _SHARED_LOCK:
        for k, y_dev, fold_dev in _SHARED:
            if k == key:
                return y_dev, fold_dev
    y_dev, fold_dev = cp.asarray(y_std), cp.asarray(folds.astype(np.int8))
    with _SHARED_LOCK:
        _SHARED.append((key, y_dev, fold_dev))
        del _SHARED[:-_SHARED_MAX]
    return y_dev, fold_dev


def g_errors_device(cp: Any, u_win: Any, y_std: np.ndarray, folds: np.ndarray, ten_abs: np.ndarray, k: int, n_folds: int, ridge: float) -> "dict | None":
    """``{"mae_g", "se_g", "t_g_vs_ten"}``: the mean absolute and squared out-of-fold errors of the 1-D smooth of the device ranks ``u_win`` (float32, the subsampled rows) against the standardised
    target ``y_std`` (float32) with the fold ids ``folds``, and the paired t statistic of its absolute errors against the tensor smooth's ``ten_abs``, as
    :func:`_pairs_sufficiency.pair_regression_stats` computes them; ``None`` when the device route does not apply (a basis wider than the solve kernel holds, a held-out system that is not
    numerically positive definite), and the caller then takes the host route.

    The held-out ridge systems are solved on the device (a thread per fold, Cholesky) and the errors are summed there; six doubles come back. The weights differ from the host's LAPACK
    factorisation by rounding only."""
    from ._pairs_sufficiency import _paired_t_from_sums

    if k + 1 > _MAX_SOLVE_WIDTH:
        return None
    n = int(u_win.shape[0])
    mod = _MODULE.get(cp)
    y_dev, fold_dev = _shared_rows(cp, y_std, folds)
    stride = 2 + 4 * k
    width = n_folds * stride
    seg_len = min(_MAX_SEG_LEN, -(-n // _SEGMENTS))  # rows a block stages in shared memory (13 bytes a row)
    segments = -(-n // seg_len)
    # Intentional float64: double sums of the float32 moment terms
    partial = cp.empty((segments, width), dtype=cp.float64)
    mod.get_function("hat_fold_moments")(
        (segments,), (n_folds * k,), (u_win, y_dev, fold_dev, np.int32(n), np.int32(seg_len), np.int32(k), np.int32(n_folds), partial), shared_mem=seg_len * 13
    )  # launch-ok: a thread per (fold, hat) cell; the block is the cell grid
    moments_dev = cp.empty(width, dtype=cp.float64)  # Intentional float64: double sums of the float32 moment terms
    mod.get_function("hat_fold_moments_sum")(((width + 127) // 128,), (128,), (partial, np.int32(segments), np.int32(width), moments_dev))  # launch-ok: a thread per moment, a few hundred of them
    width_g = k + 1
    out = cp.zeros(6, dtype=cp.float64)  # Intentional float64: the four error sums, the factorisation flag and the shift d0
    weights = cp.empty((n_folds, width_g), dtype=cp.float64)  # Intentional float64: the ridge weights of every held-out fold
    solve_threads = max(32, -(-max(stride, n_folds) // 32) * 32)  # a thread per moment for the fold sums, then a thread per fold
    mod.get_function("hat_fold_solve_arrow")(  # Intentional float64: the ridge is the double the solve adds to every pivot
        (1,), (solve_threads,), (moments_dev, np.int32(k), np.int32(n_folds), np.float64(ridge * n / width_g), weights, out), shared_mem=(stride + 4 * k * n_folds) * 8
    )  # launch-ok: one block, the fold sums in shared memory
    blocks = (n + 255) // 256
    partial = cp.empty((blocks, 4), dtype=cp.float64)  # Intentional float64: per-block double sums of the errors
    ten_dev = cp.asarray(ten_abs, dtype=cp.float64)  # Intentional float64: the tensor smooth's absolute errors, as the host pairs them
    mod.get_function("hat_oof_error_sums")((blocks,), (256,), (u_win, y_dev, fold_dev, weights, ten_dev, np.int32(n), np.int32(k), partial, out))  # launch-ok: a thread per row
    mod.get_function("hat_fold_moments_sum")((1,), (128,), (partial, np.int32(blocks), np.int32(4), out))  # launch-ok: the four sums, blocks added in order
    sums = cp.asnumpy(out)
    if sums[4] != 0.0:
        return None  # a held-out system that is not numerically positive definite: the host route solves it by LU
    mean_shifted = float(sums[2]) / n
    std = float(np.sqrt(max(float(sums[3]) / n - mean_shifted * mean_shifted, 0.0)))
    return {"mae_g": float(sums[0]) / n, "se_g": float(sums[1]) / n, "t_g_vs_ten": _paired_t_from_sums(mean_shifted + float(sums[5]), std, n)}
