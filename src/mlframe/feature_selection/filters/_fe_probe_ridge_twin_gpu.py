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
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
// block (i, j), j < p: centred Gram entry plus alpha on the diagonal; j == p: the centred right-hand side against the centred target
extern "C" __global__ void ridge_centred_gram_{REAL}(const {REAL}* __restrict__ X, const {REAL}* __restrict__ y, const long long n, const int p,
        const {REAL}* __restrict__ mu, const {REAL} ym, const {REAL} alpha, {REAL}* __restrict__ B)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long total = (long long)p * (p + 1);
    if (idx >= total) return;
    const int i = (int)(idx / (p + 1)), j = (int)(idx - (long long)i * (p + 1));
    // Intentional float64: statistic kept in 64-bit precision for the selection comparison
    // Intentional float64: the centred products are accumulated in 64-bit, the normal equations square the conditioning
    {ACC} acc = 0.0;
    if (j < p) {
        for (long long r = 0; r < n; ++r) acc += (({ACC})X[r * p + i] - ({ACC})mu[i]) * (({ACC})X[r * p + j] - ({ACC})mu[j]);
        if (i == j) acc += ({ACC})alpha;
    } else {
        for (long long r = 0; r < n; ++r) acc += (({ACC})X[r * p + i] - ({ACC})mu[i]) * (({ACC})y[r] - ({ACC})ym);
    }
    B[idx] = ({REAL})acc;
}

// grid S row chunks, block p*(p+1) threads (i, j): each accumulates its chunk of the centred products and merges into the 64-bit buffer by atomicAdd
extern "C" __global__ void ridge_centred_gram_split_{REAL}(const {REAL}* __restrict__ X, const {REAL}* __restrict__ y, const long long n, const int p,
        const {REAL}* __restrict__ mu, const {REAL} ym, {ACC}* __restrict__ B)
{
    const int idx = threadIdx.x;
    if (idx >= p * (p + 1)) return;
    const int i = idx / (p + 1), j = idx - i * (p + 1);
    const {ACC} mi = ({ACC})mu[i], mj = (j < p) ? ({ACC})mu[j] : ({ACC})ym;
    {ACC} acc = 0.0;
    for (long long r = blockIdx.x; r < n; r += gridDim.x) {
        const {ACC} a = ({ACC})X[r * p + i] - mi;
        const {ACC} b = (j < p) ? (({ACC})X[r * p + j] - mj) : (({ACC})y[r] - mj);
        acc += a * b;
    }
    atomicAdd(&B[idx], acc);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()
_RAW: dict = {}


def _kernel(cp: Any, real: str, name: str = "ridge_centred_gram") -> Any:
    """The kernel ``name`` compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _RAW:
            _RAW[real] = cp.RawModule(code=_SRC.replace("{REAL}", real).replace("{ACC}", "double"), options=("--std=c++14",))
        if (real, name) not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[(real, name)] = _RAW[real].get_function(f"{name}_{real}")
        return _MODULES_BY_REAL[(real, name)]


def fit_ridge_closed_form_dev(X: Any, y: Any, alpha: float, real: str = "double", variant: str = "auto") -> "tuple[Any, float] | None":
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
    if variant == "split" or (variant == "auto" and p * (p + 1) <= 1024):
        # row chunks across blocks: the serial form launches 272 threads that each walk every row
        # Intentional float64: partial products merge into a double buffer
        Bd = cp.zeros(p * (p + 1), dtype=cp.float64)
        _kernel(cp, real, "ridge_centred_gram_split")((256,), (p * (p + 1),), (A, t, cp.int64(n), cp.int32(p), mu, ym, Bd))
        B = Bd.reshape(p, p + 1)
        B[cp.arange(p), cp.arange(p)] += float(alpha)
        B = B.astype(A.dtype)
    else:
        B = cp.empty((p, p + 1), dtype=A.dtype)
        total = p * (p + 1)
        threads = threads_for(_kernel(cp, real), total)
        _kernel(cp, real)(((total + threads - 1) // threads,), (threads,), (A, t, cp.int64(n), cp.int32(p), mu, ym, A.dtype.type(float(alpha)), B))
    # Intentional float64: the solve runs in double precision
    B64 = B.astype(cp.float64)
    try:
        w = cp.linalg.solve(B64[:, :p], B64[:, p])
    except (np.linalg.LinAlgError, cp.linalg.LinAlgError) as exc:
        logger.debug("fit_ridge_closed_form_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    if not bool(cp.isfinite(w).all()):
        return None
    # Intentional float64: statistic kept in double precision for the selection comparison
    intercept = float(ym) - float(mu.astype(cp.float64) @ w)
    return w, intercept
