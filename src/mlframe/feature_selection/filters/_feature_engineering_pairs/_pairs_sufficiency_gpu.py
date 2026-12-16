"""The winner's half of the pair sufficiency test (:func:`_pairs_sufficiency.pair_regression_stats`) on the device, for a winner column that is still on the device.

The test fits three ridge smooths out of fold. Only the 1-D smooth ``g`` reads the winning column, and only through the average ranks of its subsampled rows. On the deferred pair-search path
the column lives on the device, and the host form copied it back for every tested pair (9.6 MB of the 16 MB the strict pair-search audit copied back). Here the ranks, the per-fold moments of the
hat basis and the out-of-fold errors stay on the device: the fold moments (5 x 82 doubles) cross back for the host's Cholesky solves, the solved weights go up, and four sums come back.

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
"""
# {REAL}: the float32 ranks and target rows the host form also reads (the round-to-nearest intrinsics below are the float32 ones); {ACC}: the double sums
_MODULE = RawModuleCache(render(_MOMENTS_SRC, real=np.float32, acc=np.float64))  # Intentional float64: the moments and residuals are double sums, as on the host
_SHARED_LOCK = threading.Lock()
_SHARED: list = []  # [(content key, y device, folds device)], newest last: every tested pair of a fit has the same standardised target rows and folds
_SHARED_MAX = 2
_MAX_SEG_LEN = 1024  # rows of one segment at most (13 KB of shared memory; a float32 count stays exact and a float32 sum of so few terms keeps 7 digits)
_SEGMENTS = 64  # row segments of the moments pass: 64 blocks of folds x hats threads (100 at the defaults) fill a small card; more segments add partials to sum and no speed
_RANK_FINISH: Any = None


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

    key = (int(y_std.size), xxh3_64_intdigest(np.ascontiguousarray(y_std)), xxh3_64_intdigest(np.ascontiguousarray(folds)))
    with _SHARED_LOCK:
        for k, y_dev, fold_dev in _SHARED:
            if k == key:
                return y_dev, fold_dev
    y_dev, fold_dev = cp.asarray(y_std), cp.asarray(folds.astype(np.int8))
    with _SHARED_LOCK:
        _SHARED.append((key, y_dev, fold_dev))
        del _SHARED[:-_SHARED_MAX]
    return y_dev, fold_dev


def g_errors_device(cp: Any, u_win: Any, y_std: np.ndarray, folds: np.ndarray, ten_abs: np.ndarray, k: int, n_folds: int, ridge: float, solve: Any) -> dict:
    """``{"mae_g", "se_g", "t_g_vs_ten"}``: the mean absolute and squared out-of-fold errors of the 1-D smooth of the device ranks ``u_win`` (float32, the subsampled rows) against the standardised
    target ``y_std`` (float32) with the fold ids ``folds``, and the paired t statistic of its absolute errors against the tensor smooth's ``ten_abs``, as
    :func:`_pairs_sufficiency.pair_regression_stats` computes them. ``solve`` is the host SPD solver."""
    from ._pairs_sufficiency import _paired_t_from_sums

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
    moments = cp.asnumpy(moments_dev).reshape(n_folds, stride)
    width_g = k + 1
    fold_grams = np.zeros((n_folds, width_g, width_g))
    fold_moments = np.zeros((n_folds, width_g))
    for f in range(n_folds):
        row = moments[f]
        c, d, e, m = row[2 : 2 + k], row[2 + k : 2 + 2 * k], row[2 + 2 * k : 2 + 3 * k], row[2 + 3 * k : 2 + 4 * k]
        g = fold_grams[f]
        g[0, 0] = row[0]
        g[0, 1:] = g[1:, 0] = c
        g[np.arange(1, width_g), np.arange(1, width_g)] = d
        g[np.arange(1, k), np.arange(2, width_g)] = g[np.arange(2, width_g), np.arange(1, k)] = e[: k - 1]
        fold_moments[f, 0] = row[1]
        fold_moments[f, 1:] = m
    gram = fold_grams.sum(axis=0)
    moment = fold_moments.sum(axis=0)
    penalty = ridge * n / width_g * np.eye(width_g)
    weights = np.stack([solve(gram - fold_grams[f] + penalty, moment - fold_moments[f]) for f in range(n_folds)])
    # Intentional float64: out-of-fold residuals of the ridge fit, as the host computes them
    absolute = cp.empty(n, dtype=cp.float64)
    squared = cp.empty(n, dtype=cp.float64)  # Intentional float64: out-of-fold residuals of the ridge fit
    mod.get_function("hat_oof_errors")(((n + 255) // 256,), (256,), (u_win, y_dev, fold_dev, cp.asarray(weights), np.int32(n), np.int32(k), absolute, squared))  # launch-ok: a thread per row
    diff = absolute - cp.asarray(ten_abs)
    sums = cp.asnumpy(cp.stack([absolute.mean(), squared.mean(), diff.mean(), diff.std()]))
    return {"mae_g": float(sums[0]), "se_g": float(sums[1]), "t_g_vs_ten": _paired_t_from_sums(float(sums[2]), float(sums[3]), n)}
