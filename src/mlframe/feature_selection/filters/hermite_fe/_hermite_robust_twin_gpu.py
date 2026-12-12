"""GPU twin of ``_hermite_robust._huber_irls_lstsq``: the Huber IRLS loop with every row-wise pass and every order statistic on the device.

Each IRLS iteration is: the residual ``r = y - B c`` (one kernel), the robust scale ``1.4826 * MAD(r)`` (two exact medians, each by radix selection of the residuals or of their absolute deviations from
the median: eight passes of a 256-bin histogram over the 64-bit order-preserving keys, each followed by a one-thread digit choice, no sort), the Huber-weighted normal equations
``G = B^T diag(w) B`` and ``b = B^T (w y)`` with ``w = rw * min(1, thr / |r|)`` (one kernel, atomics in double), the ``d x d`` solve (``cupy.linalg.solve``), and the stop test (one kernel). The warm start is
the plain normal equations of the same kernel (``thr = inf``) while their condition number is moderate, ``cupy.linalg.lstsq`` otherwise. The host reads one small vector for the scale and one for the stop
test per iteration. The standard deviation fallback of a degenerate scale is one kernel and read only when the scale is zero.

The earlier order statistic, a bitonic sort of the residuals padded to a power of two (50 launches per sort, 63 ms of the 106 ms call at 400k rows), stays as ``order="bitonic"``.

Type-generic source: ``{REAL}`` is the input value type, one compiled module per type. Accumulation and the order statistics are always double.
Selection equivalence is the bar: the normal equations square the condition number relative to the host ``lstsq``, which is within the
coefficient tolerance the robust gate uses. The host function stays the fallback for a degenerate solve.

The design goes up in row blocks of at most ``_BLOCK_BYTES`` (the residual vector and the row weights stay resident, 8 bytes a row each): every pass over the design adds into the same accumulators
or writes its own rows of the residual, so a design larger than the device is re-uploaded block by block per pass; one that fits stays resident.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pyutilz.performance.gpu_hw_launch import block_size_for

from .._device_blocks import item_blocks
from .._twin_launch import threads_for
from ._hermite_robust import _HUBER_C, _IRLS_MAX_ITER, _IRLS_TOL
import threading
import logging

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of the design block and the target
_RS_BLOCKS = 240  # blocks of the radix-selection histogram kernel (grid-stride over the rows)
_SRC = r"""
extern "C" __global__ void huber_resid_{REAL}(
        const {REAL}* __restrict__ B, const {REAL}* __restrict__ y, const {ACC}* __restrict__ coef,
        const long long n, const long long d, {ACC}* __restrict__ resid)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    {ACC} acc = ({ACC})y[i];
    const {REAL}* row = B + i * d;
    for (long long k = 0; k < d; ++k) acc -= ({ACC})row[k] * coef[k];
    resid[i] = acc;
}

__device__ __forceinline__ {ACC} warp_sum({ACC} v)
{
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// One row per thread; every entry of the normal equations is summed over the warp (shuffles) and added once per warp by lane 0.
extern "C" __global__ void huber_normal_{REAL}(
        const {REAL}* __restrict__ B, const {REAL}* __restrict__ y, const {ACC}* __restrict__ resid,
        const {ACC}* __restrict__ rw, const int has_rw, const {ACC} thr,
        const long long n, const long long d, {ACC}* __restrict__ G, {ACC}* __restrict__ bvec)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const bool live = i < n;
    const int lane = threadIdx.x & 31;
    {ACC} sw = 0.0, yv = 0.0;
    const {REAL}* row = live ? B + i * d : B;
    if (live) {
        const {ACC} a = fabs(resid[i]);
        {ACC} w = (a > thr) ? (thr / a) : 1.0;
        if (has_rw) w *= rw[i];
        sw = sqrt(w > 0.0 ? w : 0.0);
        yv = ({ACC})y[i];
    }
    for (long long p = 0; p < d; ++p) {
        const {ACC} bp = live ? sw * ({ACC})row[p] : 0.0;
        const {ACC} bv = warp_sum(bp * sw * yv);
        if (lane == 0) atomicAdd(&bvec[p], bv);
        for (long long q = 0; q < d; ++q) {
            const {ACC} gv = warp_sum(bp * sw * ({ACC})(live ? row[q] : 0.0));
            if (lane == 0) atomicAdd(&G[p * d + q], gv);
        }
    }
}

// Tiled form of huber_normal: a block stages a tile of rows (blockDim.x of them) in shared memory with the loads of the row-major design coalesced, then every thread owns one entry
// (p, q), p < d, p <= q <= d (q == d is the right-hand side) of the upper triangle and, when the block is wider than the entry count, one of ``groups`` row subsets of the tile. Its sum
// stays in a register across the tiles of the block's grid-stride walk; one atomicAdd per entry per block closes it. Needs d * (d + 3) / 2 <= blockDim.x.
extern "C" __global__ void huber_normal_tiled_{REAL}(
        const {REAL}* __restrict__ B, const {REAL}* __restrict__ y, const {ACC}* __restrict__ resid,
        const {ACC}* __restrict__ rw, const int has_rw, const {ACC} thr,
        const long long n, const int d, {ACC}* __restrict__ G, {ACC}* __restrict__ bvec)
{
    extern __shared__ {ACC} sm[];
    const int TR = blockDim.x, t = threadIdx.x, ld = d + 1;
    {ACC}* Bs = sm;
    {ACC}* ws = sm + TR * ld;
    const int nent = d * (d + 3) / 2;
    const int groups = TR / nent;
    const int g = t / nent, e = t - g * nent;
    const bool owner = g < groups;
    int p = 0, q = 0;
    if (owner) {
        int rem = e;
        while (rem >= d - p + 1) { rem -= d - p + 1; ++p; }
        q = p + rem;
    }
    {ACC} acc = 0.0;
    for (long long base = (long long)blockIdx.x * TR; base < n; base += (long long)gridDim.x * TR) {
        const int rows = (int)min((long long)TR, n - base);
        if (t < rows) {
            const {ACC} a = fabs(resid[base + t]);
            {ACC} w = (a > thr) ? (thr / a) : 1.0;
            if (has_rw) w *= rw[base + t];
            ws[t] = w > 0.0 ? w : 0.0;
            Bs[t * ld + d] = ({ACC})y[base + t];
        }
        for (int k = t; k < rows * d; k += TR) {
            const int r = k / d, c = k - r * d;
            Bs[r * ld + c] = ({ACC})B[base * d + k];
        }
        __syncthreads();
        if (owner) {
            for (int r = g; r < rows; r += groups) acc += ws[r] * (Bs[r * ld + p] * Bs[r * ld + q]);
        }
        __syncthreads();
    }
    sm[t] = owner ? acc : 0.0;
    __syncthreads();
    if (t < nent) {
        {ACC} s = 0.0;
        for (int k = 0; k < groups; ++k) s += sm[k * nent + t];
        int pp = 0, rem = t;
        while (rem >= d - pp + 1) { rem -= d - pp + 1; ++pp; }
        const int qq = pp + rem;
        if (qq == d) atomicAdd(&bvec[pp], s);
        else {
            atomicAdd(&G[pp * d + qq], s);
            if (qq != pp) atomicAdd(&G[qq * d + pp], s);
        }
    }
}

extern "C" __global__ void huber_zero({ACC}* __restrict__ buf, const long long m)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i < m) buf[i] = 0.0;
}

// Radix selection of the element of rank st[1] (0-based, ascending) of the n doubles in a: eight passes over the 64-bit order-preserving keys, the top byte first. st[0] is the key prefix chosen so far,
// st[1] the rank within the elements that carry it. hist is the 256-bin histogram of the current byte among the elements that carry the prefix.
__device__ __forceinline__ unsigned long long order_key(const {ACC} v)
{
    const unsigned long long u = (unsigned long long)__double_as_longlong(v);
    return (u >> 63) ? ~u : (u | 0x8000000000000000ULL);
}

extern "C" __global__ void huber_rs_init(unsigned long long* __restrict__ st, const long long rank, unsigned int* __restrict__ hist)
{
    const int t = threadIdx.x;
    for (int b = t; b < 256; b += blockDim.x) hist[b] = 0u;
    if (t == 0) { st[0] = 0ULL; st[1] = (unsigned long long)rank; }
}

extern "C" __global__ void huber_rs_hist(const {ACC}* __restrict__ a, const long long n, const int pass,
                                          const unsigned long long* __restrict__ st, unsigned int* __restrict__ hist)
{
    __shared__ unsigned int sh[256];
    for (int b = threadIdx.x; b < 256; b += blockDim.x) sh[b] = 0u;
    __syncthreads();
    const unsigned long long prefix = st[0];
    const int shift = 56 - 8 * pass;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        const unsigned long long key = order_key(a[i]);
        if (pass == 0 || (key >> (shift + 8)) == prefix) atomicAdd(&sh[(unsigned int)((key >> shift) & 255ULL)], 1u);
    }
    __syncthreads();
    for (int b = threadIdx.x; b < 256; b += blockDim.x) if (sh[b]) atomicAdd(&hist[b], sh[b]);
}

// One thread: the digit that holds the rank, the prefix and the rank within it for the next pass; the histogram is cleared for it.
extern "C" __global__ void huber_rs_step(unsigned int* __restrict__ hist, unsigned long long* __restrict__ st)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const unsigned long long rank = st[1];
    unsigned long long cum = 0ULL;
    int d = 0;
    for (; d < 255; ++d) {
        const unsigned long long c = hist[d];
        if (cum + c > rank) break;
        cum += c;
    }
    st[0] = (st[0] << 8) | (unsigned long long)d;
    st[1] = rank - cum;
    for (int b = 0; b < 256; ++b) hist[b] = 0u;
}

// The selected key, turned back into its value, into scal[slot].
extern "C" __global__ void huber_rs_store(const unsigned long long* __restrict__ st, const int slot, {ACC}* __restrict__ scal)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const unsigned long long key = st[0];
    const unsigned long long u = (key >> 63) ? (key & 0x7FFFFFFFFFFFFFFFULL) : ~key;
    scal[slot] = __longlong_as_double((long long)u);
}

// The median into scal[slot] from the two middle order statistics scal[4], scal[5] (the same one for an odd n); NaN when any residual is NaN, as the host median.
extern "C" __global__ void huber_rs_pick(const long long n, const int slot, {ACC}* __restrict__ scal)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (scal[3] > 0.0) { scal[slot] = __longlong_as_double(0x7FF8000000000000LL); return; }
    scal[slot] = (n % 2 == 1) ? scal[4] : 0.5 * (scal[4] + scal[5]);
}

// The buffer of the order statistic, n entries without padding: the residuals (absmode 0) or their absolute deviations from the median scal[0] (absmode 1); NaN residuals counted in scal[3] (absmode 0).
extern "C" __global__ void huber_rs_fill_{REAL}(const {REAL}* __restrict__ resid, const long long n, {ACC}* __restrict__ scal, const int absmode, {ACC}* __restrict__ a)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {ACC} r = ({ACC})resid[i];
    if (!absmode && isnan(r)) atomicAdd(&scal[3], 1.0);
    a[i] = absmode ? fabs(r - scal[0]) : r;
}

// The sort buffer of the order statistic: the residuals (absmode 0) or their absolute deviations from the median med[0] (absmode 1),
// padded with +inf to the power of two N.
// scal[3] counts the NaN residuals (absmode 0 only; the absolute deviations are NaN exactly where the residuals are).
extern "C" __global__ void huber_sort_fill_{REAL}(const {REAL}* __restrict__ resid, const long long n, const long long N,
                                                  {ACC}* __restrict__ scal, const int absmode, {ACC}* __restrict__ a)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= N) return;
    if (i < n) {
        const {ACC} r = ({ACC})resid[i];
        if (!absmode && isnan(r)) atomicAdd(&scal[3], 1.0);
        a[i] = absmode ? fabs(r - scal[0]) : r;
    } else {
        a[i] = __longlong_as_double(0x7FF0000000000000LL);
    }
}

// One pass of the bitonic sort (ascending) of the padded buffer: the compare-exchange of partners i and i ^ j in the block of size k.
extern "C" __global__ void huber_sort_pass({ACC}* __restrict__ a, const long long N, const int j, const int k)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= N) return;
    const long long ixj = i ^ (long long)j;
    if (ixj > i) {
        const bool up = ((i & (long long)k) == 0);
        const {ACC} x = a[i], y = a[ixj];
        if (up ? (x > y) : (x < y)) { a[i] = y; a[ixj] = x; }
    }
}

// The passes j < B of one bitonic stage k, inside blocks of B = 2 * blockDim.x consecutive entries (B divides N, and j < B keeps every
// partner in the block; the direction bit k is read from the global index). Each block is staged in shared memory once.
extern "C" __global__ void huber_sort_local({ACC}* __restrict__ a, const long long N, const int k, const int jtop)
{
    extern __shared__ {ACC} sh[];  // B doubles
    const int bd = blockDim.x;
    const int B = 2 * bd;
    const long long base = (long long)blockIdx.x * B;
    const int t0 = threadIdx.x, t1 = threadIdx.x + bd;
    sh[t0] = a[base + t0];
    sh[t1] = a[base + t1];
    __syncthreads();
    for (int j = jtop; j > 0; j >>= 1) {
        for (int e = threadIdx.x; e < B; e += bd) {
            const int pe = e ^ j;
            if (pe > e) {
                const bool up = (((base + e) & (long long)k) == 0);
                const {ACC} x = sh[e], y = sh[pe];
                if (up ? (x > y) : (x < y)) { sh[e] = y; sh[pe] = x; }
            }
        }
        __syncthreads();
    }
    a[base + t0] = sh[t0];
    a[base + t1] = sh[t1];
}

// The median of the first n entries of the sorted buffer into scal[slot] (the mean of the two middle entries for an even n); NaN when any
// entry is NaN, as the host median.
extern "C" __global__ void huber_pick(const {ACC}* __restrict__ a, const long long n, const int slot, {ACC}* __restrict__ scal)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (scal[3] > 0.0) { scal[slot] = __longlong_as_double(0x7FF8000000000000LL); return; }
    if (n % 2 == 1) scal[slot] = a[(n - 1) / 2];
    else scal[slot] = 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

// The population standard deviation of the residuals into scal[2] (the fallback scale of a degenerate MAD).
extern "C" __global__ void huber_moments_{REAL}(const {REAL}* __restrict__ resid, const long long n, {ACC}* __restrict__ scal)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    {ACC} s = 0.0;
    for (long long i = 0; i < n; ++i) s += ({ACC})resid[i];
    const {ACC} mean = s / ({ACC})n;
    {ACC} v = 0.0;
    for (long long i = 0; i < n; ++i) { const {ACC} d = ({ACC})resid[i] - mean; v += d * d; }
    scal[2] = sqrt(v / ({ACC})n);
}

// The stop test of one iteration: out[0] = 1 when the new coefficients are finite, out[1] = max |new - coef|, out[2] = max |coef|.
extern "C" __global__ void huber_check(const {ACC}* __restrict__ nw, const {ACC}* __restrict__ coef, const int d, {ACC}* __restrict__ out)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int finite = 1;
    {ACC} change = 0.0, scale = 0.0;
    for (int k = 0; k < d; ++k) {
        if (!isfinite(nw[k])) finite = 0;
        change = fmax(change, fabs(nw[k] - coef[k]));
        scale = fmax(scale, fabs(coef[k]));
    }
    out[0] = ({ACC})finite;
    out[1] = change;
    out[2] = scale;
}
"""

_KERNELS: dict[str, dict] = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> dict:
    """The module's kernels for the input type ``real`` (``"double"`` or ``"float"``), compiled once per type."""
    with _CACHE_LOCK:
        if real not in _KERNELS:
            mod = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("{ACC}", "double"), options=("--std=c++14",))
            _KERNELS[real] = {
                "resid": mod.get_function(f"huber_resid_{real}"),
                "normal": mod.get_function(f"huber_normal_{real}"),
                "normal_tiled": mod.get_function(f"huber_normal_tiled_{real}"),
                "zero": mod.get_function("huber_zero"),
                "fill": mod.get_function(f"huber_sort_fill_{real}"),
                "pass": mod.get_function("huber_sort_pass"),
                "local": mod.get_function("huber_sort_local"),
                "pick": mod.get_function("huber_pick"),
                "moments": mod.get_function(f"huber_moments_{real}"),
                "check": mod.get_function("huber_check"),
                "rs_init": mod.get_function("huber_rs_init"),
                "rs_hist": mod.get_function("huber_rs_hist"),
                "rs_step": mod.get_function("huber_rs_step"),
                "rs_store": mod.get_function("huber_rs_store"),
                "rs_pick": mod.get_function("huber_rs_pick"),
                "rs_fill": mod.get_function(f"huber_rs_fill_{real}"),
            }
        return _KERNELS[real]


def _blocks(m: int, threads: int) -> tuple:
    """The grid of ``m`` one-thread-per-item launches of ``threads`` threads."""
    return ((m + threads - 1) // threads,)


def _median_and_mad(ks: dict, resid: Any, sort_a: Any, sort_b: Any, scal: Any, n: int, N: int, t_sort: int) -> "tuple[float, float]":
    """The median of the residuals and the median of their absolute deviations from it, both exact (bitonic sorts on the device); one read."""
    _sort_on_device(ks, sort_a, resid, n, N, 0, scal, t_sort)
    ks["pick"]((1,), (1,), (sort_a, np.int64(n), np.int32(0), scal))
    _sort_on_device(ks, sort_b, resid, n, N, 1, scal, t_sort)
    ks["pick"]((1,), (1,), (sort_b, np.int64(n), np.int32(1), scal))
    med, mad = scal.get()[:2]
    return float(med), float(mad)


def _sort_on_device(ks: dict, buf: Any, src: Any, n: int, N: int, absmode: int, scal: Any, t_sort: int) -> None:
    """Fill ``buf`` (the residuals or their absolute deviations from ``scal[0]``) and sort it ascending: the bitonic network. The stages are
    run with the passes ``j >= B`` as global kernel passes and the passes ``j < B`` of each stage in one shared-memory launch per block of B."""
    if absmode == 0:
        ks["zero"]((1,), (1,), (scal[3:], np.int64(1)))
    ks["fill"](_blocks(N, t_sort), (t_sort,), (src, np.int64(n), np.int64(N), scal, np.int32(absmode), buf))
    threads = max(1, min(256, N // 2))
    B = 2 * threads
    k = 2
    while k <= N:
        j = k >> 1
        while j >= B:
            ks["pass"](_blocks(N, t_sort), (t_sort,), (buf, np.int64(N), np.int32(j), np.int32(k)))
            j >>= 1
        if j > 0:
            ks["local"]((N // B,), (threads,), (buf, np.int64(N), np.int32(k), np.int32(j)), shared_mem=B * 8)
        k <<= 1


def _radix_median(ks: dict, buf: Any, n: int, slot: int, scal: Any, st: Any, hist: Any) -> None:
    """The median of the ``n`` entries of ``buf`` into ``scal[slot]`` by radix selection of the one (odd ``n``) or two (even ``n``) middle order statistics."""
    ranks = [(n - 1) // 2] if n % 2 == 1 else [n // 2 - 1, n // 2]
    grid = (max(1, min(_RS_BLOCKS, (n + 255) // 256)),)
    for idx, rank in enumerate(ranks):
        ks["rs_init"]((1,), (256,), (st, np.int64(rank), hist))  # launch-ok: a one-block reset of 256 histogram bins
        for pass_ in range(8):
            ks["rs_hist"](grid, (256,), (buf, np.int64(n), np.int32(pass_), st, hist))  # launch-ok: grid-stride over the rows with a 256-bin shared histogram; the block size is the bin count's multiple
            ks["rs_step"]((1,), (1,), (hist, st))
        ks["rs_store"]((1,), (1,), (st, np.int32(4 + idx), scal))
    ks["rs_pick"]((1,), (1,), (np.int64(n), np.int32(slot), scal))


def _median_and_mad_radix(ks: dict, resid: Any, buf_a: Any, buf_b: Any, scal: Any, n: int, st: Any, hist: Any, t_fill: int) -> "tuple[float, float]":
    """The median of the residuals and the median of their absolute deviations from it, both exact (radix selection on the device, no sort); one read."""
    ks["zero"]((1,), (1,), (scal[3:], np.int64(1)))
    ks["rs_fill"](_blocks(n, t_fill), (t_fill,), (resid, np.int64(n), scal, np.int32(0), buf_a))
    _radix_median(ks, buf_a, n, 0, scal, st, hist)
    ks["rs_fill"](_blocks(n, t_fill), (t_fill,), (resid, np.int64(n), scal, np.int32(1), buf_b))
    _radix_median(ks, buf_b, n, 1, scal, st, hist)
    med, mad = scal.get()[:2]
    return float(med), float(mad)


def _warm_start(cp: Any, G: Any, bvec: Any, svd_start: Any) -> "tuple[Any, bool]":
    """``(coefficients, ill_conditioned)``: the warm start from the plain normal equations ``G c = bvec`` while ``G`` is well conditioned, else from ``svd_start()`` (and ``ill_conditioned``, so the
    iterations solve in the least-squares sense as well); the coefficients are ``None`` when the result is not finite."""
    coef = None
    ill = False
    try:
        if float(cp.linalg.cond(G)) <= 1e11:
            coef = cp.linalg.solve(G, bvec)
        else:
            ill = True
    except Exception as exc:  # best-effort: a singular warm start hands the solve to the SVD least-squares  # audit-exempt: non_neutral_except_fallback -- the fallback is the host path, which returns the same values as the device twin
        ill = True
        logger.debug("huber_irls_lstsq_dev: normal-equation warm start failed (%s: %s)", type(exc).__name__, exc)
    if coef is None or not bool(cp.all(cp.isfinite(coef))):
        coef = svd_start()
    return (coef if bool(cp.all(cp.isfinite(coef))) else None), ill


def _svd_start(cp: Any, B: Any, y: Any, rw_dev: Any) -> Any:
    """The SVD least-squares coefficients of the (row-weighted) design: the warm start of an ill-conditioned problem."""
    Bf = cp.ascontiguousarray(cp.asarray(B, dtype=cp.float64))  # Intentional float64: least-squares solve kept double
    yf = cp.ascontiguousarray(cp.asarray(y, dtype=cp.float64))  # Intentional float64: same precision
    if rw_dev is not None:
        return cp.linalg.lstsq(Bf * rw_dev[:, None], yf * rw_dev, rcond=None)[0]
    return cp.linalg.lstsq(Bf, yf, rcond=None)[0]


def _robust_scale(cp: Any, ks: dict, resid: Any, sort_a: Any, sort_b: Any, scal: Any, n: int, N: int, st: Any, hist: Any, t_sort: int, t_fill: int, order: str) -> float:
    """The Huber scale ``1.4826 * MAD`` of the residuals (one read), with the standard deviation, then ``1e-12``, as the fallback of a degenerate MAD."""
    if order == "bitonic":
        _, mad = _median_and_mad(ks, resid, sort_a, sort_b, scal, n, N, t_sort)
    else:
        _, mad = _median_and_mad_radix(ks, resid, sort_a, sort_b, scal, n, st, hist, t_fill)
    s = 1.4826 * mad
    if s <= 1e-12:
        ks["moments"]((1,), (1,), (resid, np.int64(n), scal))
        sd = float(scal.get()[2])
        s = sd if sd > 1e-12 else 1e-12
    return s


def _row_weight_device(cp: Any, row_weight: Any, n: int) -> Any:
    """The row weights as a contiguous device array, or ``None`` when there are none or their length is not ``n`` (as the host ignores them)."""
    if row_weight is None:
        return None
    rw = cp.asarray(row_weight, dtype=cp.float64).reshape(-1)  # Intentional float64: row weights enter the normal equations, same precision as the host solve
    return cp.ascontiguousarray(rw) if int(rw.shape[0]) == n else None


def _irls_step(cp: Any, ks: dict, G: Any, bvec: Any, coef: Any, d: int, out3: Any, ill: bool = False) -> "tuple[Any, bool]":
    """Solve the weighted normal equations and test the stop rule (one read): ``(new coefficients, converged)``, or ``(None, False)`` when the solve is singular or its result not finite. ``ill``: the
    system is rank deficient (the warm start was not solved directly), so the minimum-norm least-squares solution is taken, as the host's SVD loop does."""
    try:
        new = cp.linalg.lstsq(G, bvec, rcond=None)[0] if ill else cp.linalg.solve(G, bvec)
    except Exception as exc:  # best-effort: a singular re-solve keeps the last good iterate (the caller reads the flag)
        logger.debug("re-solve failed (%s: %s); the caller keeps the previous iterate", type(exc).__name__, exc)
        return None, False
    ks["check"]((1,), (1,), (new, coef, np.int32(d), out3))
    finite, change, scale = (float(v) for v in out3.get())
    if not finite:
        return None, False
    return new, change <= _IRLS_TOL * (1.0 + scale)


def _order_buffers(cp: Any, order: str, n: int, padded: int) -> "tuple[Any, Any]":
    """The two order-statistic buffers of one IRLS solve: ``padded`` long for the bitonic sort, ``n`` long (the residuals and their absolute deviations) for the radix selection."""
    length = padded if order == "bitonic" else n
    return cp.empty(length, dtype=cp.float64), cp.empty(length, dtype=cp.float64)  # Intentional float64: order-statistic buffers, double like the residuals


def huber_irls_lstsq_dev(
    B: np.ndarray, y: np.ndarray, *, row_weight: Optional[np.ndarray] = None, order: str = "radix", normal: str = "tiled"
) -> Optional[np.ndarray]:
    """Device twin of ``_huber_irls_lstsq``: same arguments, same return (coefficient vector or None). ``order="bitonic"`` runs the earlier sort-based medians; ``normal="rows"`` runs the
    one-row-per-thread normal-equation kernel (strided row loads), kept as the reference of the tiled kernel."""
    import cupy as cp

    n, d = int(B.shape[0]), int(B.shape[1]) if len(B.shape) == 2 else 0
    if len(B.shape) != 2 or n != int(y.shape[0]) or n < d:
        return None
    rw_dev = _row_weight_device(cp, row_weight, n)
    ks = _kernels(cp, "double")
    blocks = item_blocks(cp, n, (d + 1) * 8, _BLOCK_BYTES)
    kept: "list[tuple]" = []  # a single block stays on the device for every pass

    def block_of(r0: int, r1: int) -> tuple:
        """The design block and the target of rows ``r0:r1`` on the device (the one resident block when there is just one)."""
        if kept:
            return kept[0]
        Bb = cp.ascontiguousarray(cp.asarray(B[r0:r1], dtype=cp.float64))  # Intentional float64: least-squares solve kept double for conditioning, as the host
        yb = cp.ascontiguousarray(cp.asarray(y[r0:r1], dtype=cp.float64))  # Intentional float64: same precision as the design block
        if len(blocks) == 1:
            kept.append((Bb, yb))
        return Bb, yb

    threads = block_size_for(ks["resid"], work_items=min(n, blocks[0][1] - blocks[0][0]))
    N = 1 << max(1, (n - 1).bit_length())
    t_sort = threads_for(ks["fill"], N)
    t_fill = threads_for(ks["rs_fill"], n)
    t_zero = threads_for(ks["zero"], d * d + d)
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    rw_arg = rw_dev if rw_dev is not None else cp.zeros(1, dtype=cp.float64)
    has_rw = np.int32(1 if rw_dev is not None else 0)
    # buffers of one solve, reused by every iteration
    resid = cp.empty(n, dtype=cp.float64)  # Intentional float64: residuals of the double precision solve
    sort_a, sort_b = _order_buffers(cp, order, n, N)
    scal = cp.zeros(6, dtype=cp.float64)  # Intentional float64: the statistics of the residuals: median, MAD, standard deviation (the fallback scale), NaN count of the residuals, the two middle order statistics
    st = cp.zeros(2, dtype=cp.uint64)  # radix selection state: key prefix, rank within it
    hist = cp.zeros(256, dtype=cp.uint32)
    gb = cp.zeros(d * d + d, dtype=cp.float64)  # Intentional float64: the Gram matrix (row-major) then the right-hand side
    out3 = cp.zeros(3, dtype=cp.float64)  # Intentional float64: stop-test scalars
    G = gb[: d * d].reshape(d, d)
    bvec = gb[d * d :]
    gb_grid = _blocks(d * d + d, t_zero)

    tile_threads = 128
    tiled = normal == "tiled" and d * (d + 3) // 2 <= tile_threads
    tile_shared = (tile_threads * (d + 1) + tile_threads) * 8
    tile_grid_max = 8 * int(cp.cuda.Device().attributes["MultiProcessorCount"])

    def normal_equations(thr: float, weights: Any, use_weights: Any, resid_arg: Any) -> None:
        """Zero the accumulators and add the Huber-weighted normal equations of every row block."""
        ks["zero"](gb_grid, (t_zero,), (gb, np.int64(d * d + d)))
        for r0, r1 in blocks:
            Bb, yb = block_of(r0, r1)
            if tiled:
                grid = (min(tile_grid_max, (r1 - r0 + tile_threads - 1) // tile_threads),)
                ks["normal_tiled"](grid, (tile_threads,), (Bb, yb, resid_arg[r0:r1], weights[r0:r1] if use_weights else weights, use_weights, float(thr), np.int64(r1 - r0), np.int32(d), G, bvec), shared_mem=tile_shared)  # launch-ok: tile = block size, grid-stride over row tiles, bounded by the entry count
                continue
            ks["normal"](_blocks(r1 - r0, threads), (threads,), (Bb, yb, resid_arg[r0:r1], weights[r0:r1] if use_weights else weights, use_weights, float(thr), np.int64(r1 - r0), np.int64(d), G, bvec))

    # Warm start: OLS with rows scaled by the row weight itself (not its root), as the host ``_ols_lstsq`` call does: the plain normal equations carry its square.
    Bd0, yd0 = block_of(*blocks[0])
    # the host SVD loop scales the rows by ``rw`` on every solve, so the normal equations carry ``rw ** 2`` in the warm start and in each re-solve
    rw_sq = rw_arg * rw_arg if rw_dev is not None else rw_arg
    normal_equations(float("inf"), rw_sq, has_rw, resid)
    coef, ill = _warm_start(cp, G, bvec, lambda: _svd_start(cp, Bd0 if len(blocks) == 1 else B, yd0 if len(blocks) == 1 else y, rw_dev))
    if coef is None:
        return None
    prev = coef
    keep_prev = False  # a failed re-solve or a non-finite iterate hands back the last good coefficient
    for _ in range(_IRLS_MAX_ITER):
        for r0, r1 in blocks:
            Bb, yb = block_of(r0, r1)
            ks["resid"](_blocks(r1 - r0, threads), (threads,), (Bb, yb, coef, np.int64(r1 - r0), np.int64(d), resid[r0:r1]))
        s = _robust_scale(cp, ks, resid, sort_a, sort_b, scal, n, N, st, hist, t_sort, t_fill, order)
        normal_equations(_HUBER_C * s, rw_sq, has_rw, resid)
        new, converged = _irls_step(cp, ks, G, bvec, coef, d, out3, ill)
        if new is None:  # singular re-solve or a non-finite iterate: host keeps the last good coefficient
            keep_prev = True
            break
        if converged:
            coef = new
            break
        prev = coef
        coef = new
    if keep_prev:
        return cp.asnumpy(prev).astype(np.float64)  # type: ignore[no-any-return]  # Intentional float64: coefficient output of the double precision solve
    if not bool(cp.all(cp.isfinite(coef))):
        return None
    return cp.asnumpy(coef).astype(np.float64)  # type: ignore[no-any-return]  # Intentional float64: coefficient output of the double precision solve


__all__ = ["huber_irls_lstsq_dev"]
