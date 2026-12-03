"""GPU twin of ``_fe_probe_ridge.fit_ridge_closed_form``: the ridge fit of ``y`` on ``X`` with an unpenalised intercept.

The host centres the columns and the target, forms the centred Gram matrix with ``alpha`` on its diagonal and the right-hand side, and solves. The
twin takes the column means on the device, then one fused kernel fills the ``p x (p + 1)`` block ``[Gram + alpha I | rhs]`` by thread ``(i, j)``,
summing over the rows. The solve and the finiteness test follow the host: a singular system or a non-finite weight gives ``None``.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for

_SRC = r"""
// block (i, j), j < p: centred Gram entry plus alpha on the diagonal; j == p: the centred right-hand side against the centred target
extern "C" __global__ void ridge_centred_gram_{REAL}(const {REAL}* __restrict__ X, const {REAL}* __restrict__ y, const long long n, const int p,
        const {REAL}* __restrict__ mu, const {REAL} ym, const {REAL} alpha, {REAL}* __restrict__ B)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long total = (long long)p * (p + 1);
    if (idx >= total) return;
    const int i = (int)(idx / (p + 1)), j = (int)(idx - (long long)i * (p + 1));
    // Intentional float64: statistic kept in double precision for the selection comparison
    // Intentional float64: the centred products are accumulated in double, the normal equations square the conditioning
    double acc = 0.0;
    if (j < p) {
        for (long long r = 0; r < n; ++r) acc += ((double)X[r * p + i] - (double)mu[i]) * ((double)X[r * p + j] - (double)mu[j]);
        if (i == j) acc += (double)alpha;
    } else {
        for (long long r = 0; r < n; ++r) acc += ((double)X[r * p + i] - (double)mu[i]) * ((double)y[r] - (double)ym);
    }
    B[idx] = ({REAL})acc;
}
"""

_MODULES_BY_REAL: dict = {}


def _kernel(cp: Any, real: str) -> Any:
    """The centred Gram kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES_BY_REAL:
        src = _SRC.replace("{REAL}", real)
        _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"ridge_centred_gram_{real}")
    return _MODULES_BY_REAL[real]


def fit_ridge_closed_form_dev(X: Any, y: Any, alpha: float, real: str = "double") -> "tuple[Any, float] | None":
    """Device twin of ``fit_ridge_closed_form(X, y, alpha)``: ``(weights, intercept)`` as a device array and a float, or ``None`` on a singular or non-finite fit."""
    import cupy as cp

    # Intentional float64: the normal equations square the conditioning of the columns, so they are formed and solved in double precision
    A = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float64 if real == "double" else cp.float32))
    if A.ndim == 1:
        A = A[:, None]
    # Intentional float64: the target is centred and solved in double precision
    t = cp.ascontiguousarray(cp.asarray(y, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    n, p = int(A.shape[0]), int(A.shape[1])
    mu = cp.ascontiguousarray(A.mean(axis=0))
    ym = A.dtype.type(float(t.mean()))
    B = cp.empty((p, p + 1), dtype=A.dtype)
    total = p * (p + 1)
    threads = threads_for(_kernel(cp, real), total)
    _kernel(cp, real)(((total + threads - 1) // threads,), (threads,), (A, t, cp.int64(n), cp.int32(p), mu, ym, A.dtype.type(float(alpha)), B))
    # Intentional float64: the solve runs in double precision
    B64 = B.astype(cp.float64)
    try:
        w = cp.linalg.solve(B64[:, :p], B64[:, p])
    except (np.linalg.LinAlgError, cp.linalg.LinAlgError):
        return None
    if not bool(cp.isfinite(w).all()):
        return None
    # Intentional float64: statistic kept in double precision for the selection comparison
    intercept = float(ym) - float(mu.astype(cp.float64) @ w)
    return w, intercept
