"""GPU twin of the marginal ``|corr(x, y)|`` screen in ``_stability_cluster._capped_numeric_idx``.

For every numeric column the kernel computes the column mean, population std and the NaN-free magnitude guard, then the absolute
covariance with the centred target, divided by the two standard deviations. A column whose std does not clear the
``32 * eps * max|x|`` floor scores 0, as on the host. One thread per column; the columns are read contiguously from a column-major copy.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void marginal_abs_corr_{REAL}(
        const {REAL}* __restrict__ X, const long long n, const int k,
        const {REAL}* __restrict__ yc, const {REAL} ysd, const {REAL} eps, {REAL}* __restrict__ out)
{
    const int j = (int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (j >= k) return;
    const {REAL}* col = X + (long long)j * n;
    {REAL} s = {REAL}(0.0);
    {REAL} amax = {REAL}(0.0);
    for (long long i = 0; i < n; ++i) {
        const {REAL} v = col[i];
        s += v;
        const {REAL} av = fabs(v);
        amax = av > amax ? av : amax;
    }
    const {REAL} mu = s / {REAL}(n);
    {REAL} ss = {REAL}(0.0);
    {REAL} cross = {REAL}(0.0);
    for (long long i = 0; i < n; ++i) {
        const {REAL} d = col[i] - mu;
        ss += d * d;
        cross += d * yc[i];
    }
    const {REAL} sd = sqrt(ss / {REAL}(n));
    const bool good = sd > {REAL}(32.0) * eps * amax;
    out[j] = (good && ysd > {REAL}(0.0)) ? fabs(cross / {REAL}(n)) / (sd * ysd) : {REAL}(0.0);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"marginal_abs_corr_{real}")
        return _MODULES_BY_REAL[real]


def marginal_abs_corr_dev(X_sub: Any, y: Any, real: str = "double") -> Any:
    """Device array ``(k,)``: the marginal ``|corr(x_j, y)|`` of the numeric submatrix ``X_sub`` (``(n, k)``), equal to the host screen's ``_marg_corr``."""
    import cupy as cp

    # Intentional float64: the screen ranks the columns by |corr| in double precision, matching the host ordering of the top-K cut
    dtype = cp.float64 if real == "double" else cp.float32
    X = cp.asfortranarray(cp.asarray(X_sub, dtype=dtype))
    n, k = int(X.shape[0]), int(X.shape[1])
    out = cp.zeros(k, dtype=dtype)
    if k == 0 or n == 0:
        return out
    # Intentional float64: the centred target and its std are formed on the host in double precision, as the host screen does
    yv = cp.asarray(y, dtype=cp.float64).ravel()
    yv = yv - yv.mean()
    # Intentional float64: the centred target and its std are formed on the host in double precision, as the host screen does
    ysd = float(yv.std())
    if ysd <= 0.0:
        return out
    # Intentional float64: the magnitude guard uses the double epsilon of the host screen when the module is double
    eps = float(np.finfo(np.float64 if real == "double" else np.float32).eps)
    threads = threads_for(_kernel(cp, real), k)
    grid = ((k + threads - 1) // threads,)
    _kernel(cp, real)(
        grid, (threads,),
        (X, cp.int64(n), np.int32(k), yv.astype(dtype), dtype(ysd), dtype(eps), out),
    )
    return out
