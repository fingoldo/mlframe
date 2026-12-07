"""Kraskov k-NN mutual information of many continuous columns against a continuous target on the device (the twin of ``_ksg_cc_fast._mi_cc_columns``).

The host kernel walks, for every point of every column, outward in the x-sorted order until the x gap exceeds the k-th best Chebyshev distance (about 450 steps a point at 30000 rows), then counts the
marginal neighbours by walks over the sorted values. Here one thread owns one (column, point): the same outward walk for the k-th radius (same ``nextafter`` lowering, same strict ``<`` insertion), and the
marginal counts as two binary searches over the sorted values (the number of values within ``<= r`` of the point's own value, which is what the walks count). Radii are equal; the digamma sums differ from
the host only by summation order.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ._device_sort_safe import device_argsort, device_sort

MAX_K = 16
#: Points per x strip of the radius search (padding of the last strip sorts to the end as +inf and is never reached by the y window).
STRIP = 64
_THREADS = 128

_SRC = r"""
#define MAXK 16
__device__ __forceinline__ void scan_strip(const {REAL}* X, const {REAL}* SY, const int* SP, const int s, const int B, const int n, const int a, const {REAL} xa, const {REAL} ya, const int k,
                                           {REAL}* best) {
    const {REAL}* syS = SY + (long long)s * B;
    const int* spS = SP + (long long)s * B;
    const int m = min(n, s * B + B) - s * B;
    int lo = 0, hi = m;
    if (best[k - 1] < ({REAL})(1.0 / 0.0)) { const {REAL} ylo = ya - best[k - 1]; while (lo < hi) { const int q = (lo + hi) >> 1; if (syS[q] < ylo) lo = q + 1; else hi = q; } }
    for (int q = lo > 0 ? lo - 1 : 0; q < m; ++q) {
        const {REAL} yb = syS[q];
        if (yb - ya > best[k - 1]) break;
        const int b = spS[q];
        if (b == a) continue;
        const {REAL} dx = fabs(X[b] - xa);
        {REAL} d = fabs(yb - ya);
        if (dx > d) d = dx;
        if (d < best[k - 1]) {
            int i = k - 1;
            while (i > 0 && best[i - 1] > d) { best[i] = best[i - 1]; --i; }
            best[i] = d;
        }
    }
}

extern "C" __global__
void ksg_radii_strips(const {REAL}* __restrict__ xs, const {REAL}* __restrict__ ys, const {REAL}* __restrict__ sy, const int* __restrict__ sp, const long long* __restrict__ order,
                      const int n, const int p, const int k, const int B, const int S, {REAL}* __restrict__ radius) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * p) return;
    const int c = (int)(t / n), a = (int)(t - (long long)c * n);
    const {REAL}* X = xs + (long long)c * n;
    const {REAL}* Y = ys + (long long)c * n;
    const {REAL}* SY = sy + (long long)c * S * B;
    const int* SP = sp + (long long)c * S * B;
    {REAL} best[MAXK];
    for (int i = 0; i < k; ++i) best[i] = ({REAL})(1.0 / 0.0);
    const {REAL} xa = X[a], ya = Y[a];
    const int home = a / B;
    scan_strip(X, SY, SP, home, B, n, a, xa, ya, k, best);
    for (int s = home + 1; s < S; ++s) { if (X[s * B] - xa > best[k - 1]) break; scan_strip(X, SY, SP, s, B, n, a, xa, ya, k, best); }
    for (int s = home - 1; s >= 0; --s) { if (xa - X[min(n, s * B + B) - 1] > best[k - 1]) break; scan_strip(X, SY, SP, s, B, n, a, xa, ya, k, best); }
    radius[(long long)c * n + order[(long long)c * n + a]] = nextafter(best[k - 1], ({REAL})0);
}

__device__ __forceinline__ int count_within(const {REAL}* s, const int n, const {REAL} v, const {REAL} r) {
    // first index with s >= v or |s - v| <= r (monotone in the sorted order), then the first index past the run with s <= v or |s - v| <= r: the walks' "<=" count, the same float test
    int lo = 0, hi = n;
    while (lo < hi) { const int m = (lo + hi) >> 1; if (s[m] >= v || fabs(s[m] - v) <= r) hi = m; else lo = m + 1; }
    const int first = lo;
    hi = n;
    while (lo < hi) { const int m = (lo + hi) >> 1; if (s[m] <= v || fabs(s[m] - v) <= r) lo = m + 1; else hi = m; }
    return lo - first;
}

extern "C" __global__
void ksg_marginals(const {REAL}* __restrict__ xsorted, const {REAL}* __restrict__ xvals, const {REAL}* __restrict__ ysorted, const {REAL}* __restrict__ yvals, const {REAL}* __restrict__ radius,
                   const {ACC}* __restrict__ psi, const int n, const int p, {ACC}* __restrict__ out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * p) return;
    const int c = (int)(t / n), i = (int)(t - (long long)c * n);
    const {REAL} r = radius[(long long)c * n + i];
    const int cx = count_within(xsorted + (long long)c * n, n, xvals[(long long)c * n + i], r);
    const int cy = count_within(ysorted, n, yvals[i], r);
    atomicAdd(&out[c], psi[cx] + psi[cy]);
}
"""
_MOD: dict = {}
_LOCK = threading.Lock()


def _fn(cp: Any, name: str, real: Any = np.float64) -> Any:  # Intentional float64: the default build mirrors the host kernel
    """``name`` of the module compiled once per process and value type (coordinates and radii in ``real``, digamma sums double)."""
    from ._kernel_types import render

    key = np.dtype(real).name
    with _LOCK:
        mod = _MOD.get(key)
        if mod is None:
            mod = _MOD[key] = cp.RawModule(code=render(_SRC, real=real, acc=np.float64))  # Intentional float64: digamma sums
        return mod.get_function(name)


def kernel_radii(cp: Any, real: Any = None) -> Any:
    """The radius kernel (register-pressure registry)."""
    return _fn(cp, "ksg_radii_strips", real if real is not None else np.float64)  # Intentional float64: default build


def kernel_marginals(cp: Any, real: Any = None) -> Any:
    """The marginal-count kernel (register-pressure registry)."""
    return _fn(cp, "ksg_marginals", real if real is not None else np.float64)  # Intentional float64: default build


def ksg_value_dtype() -> Any:
    """The value type of the device KSG: the crit dtype; ``MLFRAME_KSG_GPU_DTYPE`` set to the name of the 64-bit float type keeps the double build of the host kernel (``float32`` forces the single one)."""
    import os

    from ._fe_usability_signal import _crit_np_dtype

    forced = os.environ.get("MLFRAME_KSG_GPU_DTYPE", "").strip().lower()
    # Intentional float64: the override may select the double build of the host kernel
    return np.dtype(forced) if forced in ("float32", "float64") else np.dtype(_crit_np_dtype())


def mi_cc_columns_gpu(X: np.ndarray, y: np.ndarray, n_neighbors: int, psi: np.ndarray, real: Any = None) -> np.ndarray:
    """Per-column Kraskov MI (nats, floored at 0) of the already scaled and noised ``X`` (n, p) against ``y`` (n,), ``psi`` the digamma table of ``_psi_table(n)``."""
    import cupy as cp

    if real is None:
        real = ksg_value_dtype()
    n, p = X.shape
    k = int(n_neighbors)
    if k > MAX_K or n <= k:
        raise ValueError("ksg device route: k above MAX_K or too few rows")
    Xd = cp.asarray(np.ascontiguousarray(X.T), dtype=real)  # (p, n)
    yd = cp.asarray(y, dtype=real)
    order = device_argsort(Xd, axis=1).astype(cp.int64, copy=False)  # guarded: a short pool raises OutOfMemoryError where thrust would abort the process
    xs = cp.take_along_axis(Xd, order, axis=1)
    ys = yd[order]
    radius = cp.empty((p, n), dtype=real)
    grid = ((n * p + _THREADS - 1) // _THREADS,)
    B = STRIP
    S = (n + B - 1) // B
    pad = S * B - n
    ys_pad = cp.pad(ys, ((0, 0), (0, pad)), constant_values=np.inf).reshape(p, S, B)
    within = device_argsort(ys_pad, axis=2)
    sy = cp.ascontiguousarray(cp.take_along_axis(ys_pad, within, axis=2))
    sp = cp.ascontiguousarray((within + (cp.arange(S, dtype=within.dtype) * B)[None, :, None]).astype(cp.int32))
    kernel_radii(cp, real)(grid, (_THREADS,), (xs, ys, sy, sp, order, np.int32(n), np.int32(p), np.int32(k), np.int32(B), np.int32(S), radius))  # launch-ok: one thread per (column, point)
    ysorted = device_sort(yd)
    out = cp.zeros(p, dtype=cp.float64)  # Intentional float64: digamma sums
    psi_d = cp.asarray(psi, dtype=cp.float64)  # Intentional float64: digamma table
    kernel_marginals(cp, real)(grid, (_THREADS,), (xs, Xd, ysorted, yd, radius, psi_d, np.int32(n), np.int32(p), out))  # launch-ok: one thread per (column, point)
    mi = float(psi[n]) + float(psi[k]) - cp.asnumpy(out) / n
    return np.asarray(np.maximum(mi, 0.0), dtype=np.float64)  # Intentional float64: the estimate is returned in float64 like the host estimator
