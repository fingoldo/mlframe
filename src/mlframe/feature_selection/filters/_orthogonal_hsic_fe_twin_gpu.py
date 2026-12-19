"""GPU twin of ``_orthogonal_hsic_fe._hsic_biased_columns_njit``: the biased HSIC of every row of a ``(k, m)`` matrix against a centred y-side Gram matrix.

Two fused stages on the device. Kernel ``hsic_pair_distances_{REAL}`` writes the ``m(m-1)/2`` pairwise absolute differences of every row into a
``(k, N)`` matrix padded with +inf, and the device bitonic sort of ``_gpu_bitonic_rank`` orders each row. Kernel ``hsic_biased_columns_{REAL}`` (one
block per column) takes the median from the two middle sorted entries (the host rule: the middle value, or the mean of the two middle values for an
even count), uses 1 for a zero bandwidth, and sums ``exp(-d^2 / (2 s^2)) * Lc[a, b]`` over the upper triangle with the diagonal term
``trace(Lc)``, all in double precision. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device or for non-finite input.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from mlframe._finite import all_finite

from ._device_blocks import item_blocks
from ._gpu_bitonic_rank import sort_rows
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of the values, their sort and the bandwidths of one column block

_SRC_PAIRSORT = r"""
extern "C" __global__ void hsic_pair_distances(const {REAL}* __restrict__ xs, const long long k, const long long m, const long long N,
        {REAL}* __restrict__ D)
{
    const long long t = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= k * m * m) return;
    const long long j = t / (m * m);
    const long long r = t - j * m * m;
    const long long a = r / m, b = r - a * m;
    if (a >= b) return;
    const long long idx = a * m - a * (a + 1) / 2 + (b - a - 1);
    D[j * N + idx] = fabs(xs[j * m + a] - xs[j * m + b]);
}

extern "C" __global__ void hsic_biased_columns(const {REAL}* __restrict__ xs, const {REAL}* __restrict__ Lc, const {REAL}* __restrict__ sorted,
        const long long k, const long long m, const long long N, const {REAL} diag, const {REAL} denom, {REAL}* __restrict__ out)
{
    extern __shared__ {REAL} partial[];
    const long long j = blockIdx.x;
    if (j >= k) return;
    const long long L = m * (m - 1) / 2;
    const long long mid = L / 2;
    const {REAL}* row = sorted + j * N;
    {REAL} sx = (L % 2 == 1) ? row[mid] : ({REAL})0.5 * (row[mid - 1] + row[mid]);
    const {REAL} s = sx > 0 ? sx : ({REAL})1;
    const {REAL} inv_two_s2 = ({REAL})1 / (({REAL})2 * s * s);
    {REAL} acc = 0;
    for (long long t = threadIdx.x; t < m * m; t += blockDim.x) {
        const long long a = t / m, b = t - a * m;
        if (a >= b) continue;
        const {REAL} d = xs[j * m + a] - xs[j * m + b];
        acc += exp(-d * d * inv_two_s2) * Lc[a * m + b];
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        {REAL} tot = 0;
        for (int q = 0; q < blockDim.x; ++q) tot += partial[q];
        {REAL} val = (diag + ({REAL})2 * tot) / denom;
        if (val < ({REAL})0 && val > ({REAL})-1e-12) val = 0;
        out[j] = val;
    }
}
"""

_MODULES_PAIRSORT: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels_pairsort(cp: Any, real: str) -> dict:
    """The two kernels of the pair-sort form compiled for ``real``, one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_PAIRSORT:
            mod = cp.RawModule(code=_SRC_PAIRSORT.replace("{REAL}", real), options=("--std=c++14",))
            _MODULES_PAIRSORT[real] = {"pairs": mod.get_function("hsic_pair_distances"), "hsic": mod.get_function("hsic_biased_columns")}
        return _MODULES_PAIRSORT[real]  # type: ignore[no-any-return]


def hsic_biased_columns_pairsort_dev(xs_rows: np.ndarray, lc: np.ndarray, denom: float) -> "np.ndarray | None":
    """The first device form of ``_hsic_biased_columns_njit``, kept as a reference: the bandwidth is the median of ALL ``m(m-1)/2`` pair distances of a column, sorted on the device (``(k, m^2/2)`` doubles).
    ``hsic_biased_columns_dev`` selects the median by bisection instead and is the form the tuner entry dispatches."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the kernel is compiled for double precision, since the statistic is compared with a ceiling and the pairwise sums are long
    real = "double"
    X = np.ascontiguousarray(np.asarray(xs_rows, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    L_h = np.ascontiguousarray(np.asarray(lc, dtype=np.float64))
    if not (all_finite(X) and all_finite(L_h)):
        return None
    k, m = X.shape
    if m < 2:
        return np.zeros(k, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    pairs = m * (m - 1) // 2
    N = 2
    while N < pairs:
        N *= 2
    K = _kernels_pairsort(cp, real)
    d_x = cp.asarray(X)
    d_lc = cp.asarray(L_h)
    D = cp.full((k, N), cp.inf, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    total = k * m * m
    t = threads_for(K["pairs"], total)
    K["pairs"](((total + t - 1) // t,), (t,), (d_x, cp.int64(k), cp.int64(m), cp.int64(N), D))
    sort_rows(cp, D, N)
    diag = float(np.trace(L_h))
    out = cp.empty(k, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    t = threads_for(K["hsic"], m)
    K["hsic"]((k,), (t,), (d_x, d_lc, D, cp.int64(k), cp.int64(m), cp.int64(N), cp.float64(diag), cp.float64(denom), out), shared_mem=t * 8)  # Intentional float64: the twin's statistic is compared with the host at double precision
    return out.get()  # type: ignore[no-any-return]


_SRC = r"""
// the pairs i < j of the ascending column sx whose distance sx[j] - sx[i] is at most d, summed over the block (every thread returns the total)
__device__ long long pairs_within(const {REAL}* __restrict__ sx, const int m, const {REAL} d, long long* red)
{
    long long c = 0;
    for (int a = threadIdx.x; a < m; a += blockDim.x) {
        int lo = a, hi = m;  // sx[lo] - sx[a] <= d holds (it is 0); the first index past d lies in (lo, hi]
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (sx[mid] - sx[a] <= d) lo = mid; else hi = mid;
        }
        c += lo - a;
    }
    red[threadIdx.x] = c;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    const long long r = red[0];
    __syncthreads();
    return r;
}

// the k-th (0-based) smallest pair distance of the ascending column sx: the host bisection (_kth_pair_distance) on the distance, then the largest pair distance not above its upper end
__device__ {REAL} kth_pair_distance(const {REAL}* __restrict__ sx, const int m, const long long k, long long* red, {REAL}* redf)
{
    if (pairs_within(sx, m, ({REAL})0, red) > k) return ({REAL})0;
    {REAL} lo = 0, hi = sx[m - 1] - sx[0];
    for (int it = 0; it < 200; ++it) {
        const {REAL} mid = lo + (hi - lo) * ({REAL})0.5;
        if (mid <= lo || mid >= hi) break;
        if (pairs_within(sx, m, mid, red) > k) hi = mid; else lo = mid;
    }
    {REAL} best = 0;
    for (int a = threadIdx.x; a < m; a += blockDim.x) {
        int l = a, h = m;
        while (l + 1 < h) {
            const int mid = (l + h) >> 1;
            if (sx[mid] - sx[a] <= hi) l = mid; else h = mid;
        }
        if (l > a) best = fmax(best, sx[l] - sx[a]);
    }
    redf[threadIdx.x] = best;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) redf[threadIdx.x] = fmax(redf[threadIdx.x], redf[threadIdx.x + s]);
        __syncthreads();
    }
    const {REAL} r = redf[0];
    __syncthreads();
    return r;
}

// one block per column: the median pairwise distance of the ascending column (the middle distance, or the mean of the two middle ones), 1 for a constant column
extern "C" __global__ void hsic_bandwidth(const {REAL}* __restrict__ sorted, const long long k, const int m, {REAL}* __restrict__ sigma)
{
    extern __shared__ long long red[];
    {REAL}* redf = ({REAL}*)(red + blockDim.x);
    const long long j = blockIdx.x;
    if (j >= k) return;
    const {REAL}* sx = sorted + j * m;
    const long long L = (long long)m * (m - 1) / 2;
    const long long mid = L / 2;
    {REAL} med = kth_pair_distance(sx, m, mid, red, redf);
    if (L % 2 == 0) med = ({REAL})0.5 * (kth_pair_distance(sx, m, mid - 1, red, redf) + med);
    if (threadIdx.x == 0) sigma[j] = med > 0 ? med : ({REAL})1;
}

// one block per column: sum over a < b of exp(-(x_a - x_b)^2 / (2 s^2)) * Lc[a, b]; the threads of a warp hold consecutive a at a common b, so the row b of the symmetric Lc is read contiguously
// coalescing-ok: the lanes of a warp read consecutive a at a common b, so the row b of the symmetric Lc is contiguous; the strided term is the per-column sorted value read once per pair row; nvprof: global load efficiency 71 %, read 4.9 GB/s of 112, multiprocessor activity 95 %: the exp evaluations bound it, not the memory
extern "C" __global__ void hsic_sum_columns(const {REAL}* __restrict__ xs, const {ACC}* __restrict__ Lc, const {REAL}* __restrict__ sigma, const long long k, const int m,
        const {ACC} diag, const {ACC} denom, {ACC}* __restrict__ out)
{
    extern __shared__ {ACC} partial[];
    const long long j = blockIdx.x;
    if (j >= k) return;
    const {REAL}* x = xs + j * m;
    const {REAL} s = sigma[j];
    const {REAL} g = ({REAL})1 / (({REAL})2 * s * s);
    {ACC} acc = 0;
    for (int a = threadIdx.x; a < m - 1; a += blockDim.x) {
        const {REAL} xa = x[a];
        {ACC} part = 0;
        for (int b = a + 1; b < m; ++b) {
            const {REAL} d = xa - x[b];
            part += ({ACC})exp(-d * d * g) * Lc[(long long)b * m + a];
        }
        acc += part;
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int q = blockDim.x / 2; q > 0; q >>= 1) {
        if (threadIdx.x < q) partial[threadIdx.x] += partial[threadIdx.x + q];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        {ACC} val = (diag + ({ACC})2 * partial[0]) / denom;
        if (val < ({ACC})0 && val > ({ACC})-1e-12) val = 0;
        out[j] = val;
    }
}
"""

_MODULES: dict = {}
_BLOCK = 256


def _kernels(cp: Any, real: str) -> dict:
    """The bandwidth and sum kernels compiled for ``real`` (the accumulators are 64-bit), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = {"bandwidth": mod.get_function("hsic_bandwidth"), "sum": mod.get_function("hsic_sum_columns")}
        return _MODULES[real]  # type: ignore[no-any-return]


_LC_RESIDENT: list = []  # [(host lc, device copy, trace)] of the last few centred Gram matrices: the fit scores many matrices against one memoised y-side Gram
_LC_RESIDENT_MAX = 4


def _resident_lc(cp: Any, lc: Any, L_h: np.ndarray) -> tuple:
    """The device copy and the trace of the centred Gram ``L_h``, reused while the caller passes the same host array ``lc`` (the memoised ``_hsic_y_side_prep``
    result, unmodified by contract): the entry holds ``lc`` itself, so its identity is not reused by another array while it is cached."""
    with _CACHE_LOCK:
        for host, dev, tr in _LC_RESIDENT:
            if host is lc:
                return dev, tr
    dev, tr = cp.asarray(L_h), float(np.trace(L_h))
    with _CACHE_LOCK:
        _LC_RESIDENT.append((lc, dev, tr))
        del _LC_RESIDENT[:-_LC_RESIDENT_MAX]
    return dev, tr


def hsic_biased_columns_dev(xs_rows: np.ndarray, lc: np.ndarray, denom: float, real: "str | None" = None) -> "np.ndarray | None":
    """Device twin of ``_hsic_biased_columns_njit``: the ``(k,)`` biased HSIC values of the rows of ``xs_rows`` against the centred Gram ``lc``, or ``None``
    without a usable device or for non-finite input.

    The bandwidth of a column is the host rule (the median pair distance by bisection on the sorted column, ``_kth_pair_distance``), so the device holds the
    sorted ``(k, m)`` rows and no ``(k, m^2/2)`` pair matrix; the sum is the upper triangle of the RBF Gram times ``lc``. ``real`` types the values and the
    exponent (``None``: the criterion type of ``crit_float_dtype``, float32 by default, which ranks the columns as the host does; ``"double"`` matches the host to 1e-9); the sums are 64-bit either way.

    Device memory: the ``(k, m)`` values go up in column blocks of at most ``_BLOCK_BYTES`` (the Gram matrix ``lc`` is resident once), so the footprint does not grow with ``k``.
    ``xs_rows`` may be a device array already (the subsample of a resident block): its blocks are cut and cast on the device, to the values the host cast uploads.
    """
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    from ._fe_gpu_batch._devices import crit_float_dtype

    on_device = isinstance(xs_rows, cp.ndarray)
    X = xs_rows if on_device else np.ascontiguousarray(np.asarray(xs_rows, dtype=np.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    L_h = np.ascontiguousarray(np.asarray(lc, dtype=np.float64))
    if not ((bool(cp.isfinite(X).all()) if on_device else all_finite(X)) and all_finite(L_h)):
        return None
    k, m = X.shape
    if m < 2:
        return np.zeros(k, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if real is None:
        real = "float" if crit_float_dtype() == cp.float32 else "double"
    K = _kernels(cp, real)
    dt = cp.float64 if real == "double" else cp.float32  # Intentional float64: the double entry is the float64 criterion type
    d_lc, diag = _resident_lc(cp, lc, L_h)
    out = np.empty(k, dtype=np.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    # column blocks: a column is independent of the others, so the device holds at most _BLOCK_BYTES of the values, their sort and the bandwidths at once
    for c0, c1 in item_blocks(cp, k, 2 * 8 * m, _BLOCK_BYTES):
        w = c1 - c0
        if on_device:
            d_x = cp.ascontiguousarray(X[c0:c1], dtype=dt)  # a float32 resident block casts to the kernel type exactly as its host copy does
        else:
            d_x = cp.asarray(np.ascontiguousarray(X[c0:c1], dtype=np.float64 if real == "double" else np.float32))  # Intentional float64: the double entry; the values go up in the kernel type (the host cast rounds as the device one did)
        d_sorted = cp.sort(d_x, axis=1)
        sigma = cp.empty(w, dtype=dt)
        K["bandwidth"]((w,), (_BLOCK,), (d_sorted, cp.int64(w), cp.int32(m), sigma), shared_mem=_BLOCK * (8 + 8))  # launch-ok: the block-wide reductions and shared arrays of the kernel are sized by the compile-time _BLOCK
        res = cp.empty(w, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
        K["sum"]((w,), (_BLOCK,), (d_x, d_lc, sigma, cp.int64(w), cp.int32(m), cp.float64(diag), cp.float64(denom), res), shared_mem=_BLOCK * 8)  # launch-ok: the block-wide reduction tree of the kernel is sized by the compile-time _BLOCK
        out[c0:c1] = res.get()
    return out
