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

MAX_K = 16
#: Points per x strip of the radius search (padding of the last strip sorts to the end as +inf and is never reached by the y window).
STRIP = 64
_THREADS = 128

_SRC = r"""
#define MAXK 16
__device__ __forceinline__ void scan_strip(const double* X, const double* SY, const int* SP, const int s, const int B, const int n, const int a, const double xa, const double ya, const int k,
                                           double* best) {
    const double* syS = SY + (long long)s * B;
    const int* spS = SP + (long long)s * B;
    const int m = min(n, s * B + B) - s * B;
    int lo = 0, hi = m;
    if (best[k - 1] < 1.0 / 0.0) { const double ylo = ya - best[k - 1]; while (lo < hi) { const int q = (lo + hi) >> 1; if (syS[q] < ylo) lo = q + 1; else hi = q; } }
    for (int q = lo > 0 ? lo - 1 : 0; q < m; ++q) {
        const double yb = syS[q];
        if (yb - ya > best[k - 1]) break;
        const int b = spS[q];
        if (b == a) continue;
        const double dx = fabs(X[b] - xa);
        double d = fabs(yb - ya);
        if (dx > d) d = dx;
        if (d < best[k - 1]) {
            int i = k - 1;
            while (i > 0 && best[i - 1] > d) { best[i] = best[i - 1]; --i; }
            best[i] = d;
        }
    }
}

// dtype-ok: the KSG inputs carry a 1e-10 relative tie-breaking noise that float32 cannot hold; distances and digamma sums are double as in the host kernel
extern "C" __global__
void ksg_radii_strips(const double* __restrict__ xs, const double* __restrict__ ys, const double* __restrict__ sy, const int* __restrict__ sp, const long long* __restrict__ order,
                      const int n, const int p, const int k, const int B, const int S, double* __restrict__ radius) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * p) return;
    const int c = (int)(t / n), a = (int)(t - (long long)c * n);
    const double* X = xs + (long long)c * n;
    const double* Y = ys + (long long)c * n;
    const double* SY = sy + (long long)c * S * B;
    const int* SP = sp + (long long)c * S * B;
    double best[MAXK];
    for (int i = 0; i < k; ++i) best[i] = 1.0 / 0.0;
    const double xa = X[a], ya = Y[a];
    const int home = a / B;
    scan_strip(X, SY, SP, home, B, n, a, xa, ya, k, best);
    for (int s = home + 1; s < S; ++s) { if (X[s * B] - xa > best[k - 1]) break; scan_strip(X, SY, SP, s, B, n, a, xa, ya, k, best); }
    for (int s = home - 1; s >= 0; --s) { if (xa - X[min(n, s * B + B) - 1] > best[k - 1]) break; scan_strip(X, SY, SP, s, B, n, a, xa, ya, k, best); }
    radius[(long long)c * n + order[(long long)c * n + a]] = nextafter(best[k - 1], 0.0);
}

__device__ __forceinline__ int count_within(const double* s, const int n, const double v, const double r) {
    // first index with s >= v or |s - v| <= r (monotone in the sorted order), then the first index past the run with s <= v or |s - v| <= r: the walks' "<=" count, the same float test
    int lo = 0, hi = n;
    while (lo < hi) { const int m = (lo + hi) >> 1; if (s[m] >= v || fabs(s[m] - v) <= r) hi = m; else lo = m + 1; }
    const int first = lo;
    hi = n;
    while (lo < hi) { const int m = (lo + hi) >> 1; if (s[m] <= v || fabs(s[m] - v) <= r) lo = m + 1; else hi = m; }
    return lo - first;
}

// dtype-ok: the KSG inputs carry a 1e-10 relative tie-breaking noise that float32 cannot hold; distances and digamma sums are double as in the host kernel
extern "C" __global__
void ksg_marginals(const double* __restrict__ xsorted, const double* __restrict__ xvals, const double* __restrict__ ysorted, const double* __restrict__ yvals, const double* __restrict__ radius,
                   const double* __restrict__ psi, const int n, const int p, double* __restrict__ out) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)n * p) return;
    const int c = (int)(t / n), i = (int)(t - (long long)c * n);
    const double r = radius[(long long)c * n + i];
    const int cx = count_within(xsorted + (long long)c * n, n, xvals[(long long)c * n + i], r);
    const int cy = count_within(ysorted, n, yvals[i], r);
    atomicAdd(&out[c], psi[cx] + psi[cy]);
}
"""
_MOD: dict = {}
_LOCK = threading.Lock()


def _fn(cp: Any, name: str) -> Any:
    """``name`` of the module compiled once per process."""
    with _LOCK:
        mod = _MOD.get("m")
        if mod is None:
            mod = _MOD["m"] = cp.RawModule(code=_SRC)
        return mod.get_function(name)


def kernel_radii(cp: Any, real: Any = None) -> Any:
    """The radius kernel (register-pressure registry)."""
    return _fn(cp, "ksg_radii_strips")


def kernel_marginals(cp: Any, real: Any = None) -> Any:
    """The marginal-count kernel (register-pressure registry)."""
    return _fn(cp, "ksg_marginals")


def mi_cc_columns_gpu(X: np.ndarray, y: np.ndarray, n_neighbors: int, psi: np.ndarray) -> np.ndarray:
    """Per-column Kraskov MI (nats, floored at 0) of the already scaled and noised ``X`` (n, p) against ``y`` (n,), ``psi`` the digamma table of ``_psi_table(n)``."""
    import cupy as cp

    n, p = X.shape
    k = int(n_neighbors)
    if k > MAX_K or n <= k:
        raise ValueError("ksg device route: k above MAX_K or too few rows")
    Xd = cp.asarray(np.ascontiguousarray(X.T))  # (p, n)
    yd = cp.asarray(y)
    order = cp.argsort(Xd, axis=1).astype(cp.int64)
    xs = cp.take_along_axis(Xd, order, axis=1)
    ys = yd[order]
    radius = cp.empty((p, n), dtype=cp.float64)  # Intentional float64: KSG distances
    grid = ((n * p + _THREADS - 1) // _THREADS,)
    B = STRIP
    S = (n + B - 1) // B
    pad = S * B - n
    ys_pad = cp.pad(ys, ((0, 0), (0, pad)), constant_values=np.inf).reshape(p, S, B)
    within = cp.argsort(ys_pad, axis=2)
    sy = cp.ascontiguousarray(cp.take_along_axis(ys_pad, within, axis=2))
    sp = cp.ascontiguousarray((within + (cp.arange(S, dtype=within.dtype) * B)[None, :, None]).astype(cp.int32))
    _fn(cp, "ksg_radii_strips")(grid, (_THREADS,), (xs, ys, sy, sp, order, np.int32(n), np.int32(p), np.int32(k), np.int32(B), np.int32(S), radius))  # launch-ok: one thread per (column, point)
    ysorted = cp.sort(yd)
    out = cp.zeros(p, dtype=cp.float64)  # Intentional float64: digamma sums
    psi_d = cp.asarray(psi)
    _fn(cp, "ksg_marginals")(grid, (_THREADS,), (xs, Xd, ysorted, yd, radius, psi_d, np.int32(n), np.int32(p), out))  # launch-ok: one thread per (column, point)
    mi = float(psi[n]) + float(psi[k]) - cp.asnumpy(out) / n
    return np.maximum(mi, 0.0)
