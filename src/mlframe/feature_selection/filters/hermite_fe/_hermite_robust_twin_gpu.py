"""GPU twin of ``_hermite_robust._huber_irls_lstsq``: the Huber IRLS loop with every row-wise pass and every order statistic on the device.

Each IRLS iteration is: the residual ``r = y - B c`` (one kernel), the robust scale ``1.4826 * MAD(r)`` (two exact medians, each a bitonic sort
of the residuals or of their absolute deviations from the median, run as kernel passes), the Huber-weighted normal equations
``G = B^T diag(w) B`` and ``b = B^T (w y)`` with ``w = rw * min(1, thr / |r|)`` (one kernel, atomics in double), the ``d x d`` solve
(``cupy.linalg.solve``), and the stop test (one kernel). The host reads one small vector for the scale and one for the stop test per
iteration. The standard deviation fallback of a degenerate scale is one kernel and read only when the scale is zero.

Type-generic source: ``{REAL}`` is the input value type, one compiled module per type. Accumulation and the order statistics are always double.
Selection equivalence is the bar: the normal equations square the condition number relative to the host ``lstsq``, which is within the
coefficient tolerance the robust gate uses. The host function stays the fallback for a degenerate solve.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pyutilz.performance.gpu_hw_launch import block_size_for

from .._twin_launch import threads_for
from ._hermite_robust import _HUBER_C, _IRLS_MAX_ITER, _IRLS_TOL
import threading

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

extern "C" __global__ void huber_zero({ACC}* __restrict__ buf, const long long m)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i < m) buf[i] = 0.0;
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
                "zero": mod.get_function("huber_zero"),
                "fill": mod.get_function(f"huber_sort_fill_{real}"),
                "pass": mod.get_function("huber_sort_pass"),
                "local": mod.get_function("huber_sort_local"),
                "pick": mod.get_function("huber_pick"),
                "moments": mod.get_function(f"huber_moments_{real}"),
                "check": mod.get_function("huber_check"),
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


def huber_irls_lstsq_dev(B: np.ndarray, y: np.ndarray, *, row_weight: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Device twin of ``_huber_irls_lstsq``: same arguments, same return (coefficient vector or None)."""
    import cupy as cp

    Bd = cp.ascontiguousarray(cp.asarray(B, dtype=cp.float64))  # Intentional float64: least-squares solve kept double for conditioning, as the host
    yd = cp.ascontiguousarray(cp.asarray(y, dtype=cp.float64))  # Intentional float64: same precision as the design block
    if Bd.ndim != 2 or Bd.shape[0] != yd.shape[0] or Bd.shape[0] < Bd.shape[1]:
        return None
    n, d = (int(v) for v in Bd.shape)
    rw_dev = None
    if row_weight is not None:
        rw = cp.asarray(row_weight, dtype=cp.float64).reshape(-1)  # Intentional float64: row weights enter the normal equations, same precision as the host solve
        if int(rw.shape[0]) == n:
            rw_dev = cp.ascontiguousarray(rw)
    ks = _kernels(cp, "double")
    threads = block_size_for(ks["resid"], work_items=n)
    grid_n = _blocks(n, threads)
    N = 1 << max(1, (n - 1).bit_length())
    t_sort = threads_for(ks["fill"], N)
    t_zero = threads_for(ks["zero"], d * d + d)
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    rw_arg = rw_dev if rw_dev is not None else cp.zeros(1, dtype=cp.float64)
    has_rw = np.int32(1 if rw_dev is not None else 0)
    # buffers of one solve, reused by every iteration
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    resid = cp.empty(n, dtype=cp.float64)
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    sort_a = cp.empty(N, dtype=cp.float64)
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    sort_b = cp.empty(N, dtype=cp.float64)
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    scal = cp.zeros(4, dtype=cp.float64)  # median, MAD, standard deviation (the fallback scale), NaN count of the residuals
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    gb = cp.zeros(d * d + d, dtype=cp.float64)  # the Gram matrix (row-major) then the right-hand side
    # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
    out3 = cp.zeros(3, dtype=cp.float64)
    G = gb[: d * d].reshape(d, d)
    bvec = gb[d * d :]

    # Warm start: OLS with rows scaled by the row weight itself (not its root), as the host ``_ols_lstsq`` call does.
    if rw_dev is not None:
        coef = cp.linalg.lstsq(Bd * rw_dev[:, None], yd * rw_dev, rcond=None)[0]
    else:
        coef = cp.linalg.lstsq(Bd, yd, rcond=None)[0]
    if not bool(cp.all(cp.isfinite(coef))):
        return None
    prev = coef
    gb_grid = _blocks(d * d + d, t_zero)
    keep_prev = False  # a failed re-solve or a non-finite iterate hands back the last good coefficient
    for _ in range(_IRLS_MAX_ITER):
        ks["resid"](grid_n, (threads,), (Bd, yd, coef, np.int64(n), np.int64(d), resid))
        # the robust scale: one read of the median and the MAD
        _, mad = _median_and_mad(ks, resid, sort_a, sort_b, scal, n, N, t_sort)
        s = 1.4826 * mad
        if s <= 1e-12:
            ks["moments"]((1,), (1,), (resid, np.int64(n), scal))
            sd = float(scal.get()[2])
            s = sd if sd > 1e-12 else 1e-12
        ks["zero"](gb_grid, (t_zero,), (gb, np.int64(d * d + d)))
        ks["normal"](grid_n, (threads,), (Bd, yd, resid, rw_arg, has_rw, float(_HUBER_C * s), np.int64(n), np.int64(d), G, bvec))
        try:
            new = cp.linalg.solve(G, bvec)
        except Exception:  # singular re-solve: host keeps the last good coefficient
            keep_prev = True
            break
        # one read per iteration: whether the new coefficients are finite, their change and the scale of the old ones
        ks["check"]((1,), (1,), (new, coef, np.int32(d), out3))
        finite, change, scale = (float(v) for v in out3.get())
        if not finite:
            keep_prev = True
            break
        if change <= _IRLS_TOL * (1.0 + scale):
            coef = new
            break
        prev = coef
        coef = new
    if keep_prev:
        # Intentional float64: least-squares / statistic operand kept double for conditioning and exact ties
        return cp.asnumpy(prev).astype(np.float64)  # type: ignore[no-any-return]
    if not bool(cp.all(cp.isfinite(coef))):
        return None
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; coefficient output
    return cp.asnumpy(coef).astype(np.float64)  # type: ignore[no-any-return]


__all__ = ["huber_irls_lstsq_dev"]
