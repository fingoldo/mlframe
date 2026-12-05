"""GPU twin of ``_hinge_basis_fe._segmented_sse``: the residual SSE of the two-segment continuous piecewise-linear fit ``y ~ [1, x, max(x - tau, 0)]``,
for a batch of knots at once.

Kernel ``segmented_sse``: one thread per knot streams the rows once, accumulating the 3 x 3 normal matrix, the right-hand side and ``y'y`` in
double precision, then solves the 3 x 3 system by Cramer's rule and returns ``y'y - b'beta``. A singular design gives ``inf`` as on the host, so the
caller's argmin skips it. The normal equations are formed in double, as the host least-squares path is well-conditioned at that precision for the
scales this module sees. Block size from ``threads_for``. Returns ``None`` without a usable CUDA device.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void segmented_sse(const {ACC}* __restrict__ x, const {ACC}* __restrict__ y, const long long n, const {ACC}* __restrict__ taus,
        const int T, {ACC}* __restrict__ out)
{
    const int t = blockDim.x * blockIdx.x + threadIdx.x;
    if (t >= T) return;
    const {ACC} tau = taus[t];
    {ACC} G[3][3] = { {0, 0, 0}, {0, 0, 0}, {0, 0, 0} };
    {ACC} b[3] = {0, 0, 0};
    {ACC} yy = 0;
    for (long long i = 0; i < n; ++i) {
        const {ACC} a[3] = {({ACC})1, x[i], (x[i] - tau) > 0 ? (x[i] - tau) : ({ACC})0};
        for (int r = 0; r < 3; ++r) {
            b[r] += a[r] * y[i];
            for (int c = 0; c < 3; ++c) G[r][c] += a[r] * a[c];
        }
        yy += y[i] * y[i];
    }
    const {ACC} det = G[0][0] * (G[1][1] * G[2][2] - G[1][2] * G[2][1]) - G[0][1] * (G[1][0] * G[2][2] - G[1][2] * G[2][0])
                     + G[0][2] * (G[1][0] * G[2][1] - G[1][1] * G[2][0]);
    if (!(det > ({ACC})1e-12 * (G[0][0] * G[1][1] * G[2][2] + ({ACC})1e-300))) {
        out[t] = ({ACC})1 / ({ACC})0;
        return;
    }
    {ACC} beta[3];
    for (int k = 0; k < 3; ++k) {
        {ACC} M[3][3];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) M[r][c] = (c == k) ? b[r] : G[r][c];
        beta[k] = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                 + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0])) / det;
    }
    {ACC} fit = 0;
    for (int k = 0; k < 3; ++k) fit += beta[k] * b[k];
    out[t] = yy - fit;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any) -> Any:
    """The segmented SSE kernel, compiled once for double precision."""
    with _CACHE_LOCK:
        if "sse" not in _MODULES:
            # Intentional float64: the normal equations and the residual are formed in double precision
            _MODULES["sse"] = cp.RawModule(code=_SRC.replace("{ACC}", "double"), options=("--std=c++14",)).get_function("segmented_sse")
        return _MODULES["sse"]


def segmented_sse_dev(x: np.ndarray, y: np.ndarray, taus: "np.ndarray | list") -> "np.ndarray | None":
    """Device twin of ``_segmented_sse`` over the knots ``taus``: one SSE per knot (``inf`` for a degenerate design), or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the fit is evaluated at double precision on the host path too
    xh = np.ascontiguousarray(np.asarray(x, dtype=np.float64).ravel())
    yh = np.ascontiguousarray(np.asarray(y, dtype=np.float64).ravel())  # Intentional float64: the twin's statistic is compared with the host at double precision
    th = np.ascontiguousarray(np.asarray(taus, dtype=np.float64).ravel())
    n, T = xh.size, th.size
    kern = _kernel(cp)
    out = cp.empty(T, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    t = threads_for(kern, T)
    kern(((T + t - 1) // t,), (t,), (cp.asarray(xh), cp.asarray(yh), cp.int64(n), cp.asarray(th), cp.int32(T), out))
    return out.get()  # type: ignore[no-any-return]
