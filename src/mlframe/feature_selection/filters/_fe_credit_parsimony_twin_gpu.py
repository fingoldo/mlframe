"""GPU twin of ``_fe_credit_parsimony.oof_squared_error``: the per-row out-of-fold squared error of a ridge fit on the intercept and the design.

The host forms, for every fold, the training Gram and moment as the total minus the held-out part. The twin does both in one fused kernel: thread
``(f, i, j)`` sums ``Z[r, i] * Z[r, j]`` over the rows outside fold ``f``, where ``Z = [1, design, y]``, so the moment is the last column of the
block. The per-fold ridge systems are solved in one batched call, and a second kernel gives every row's squared error under its own fold's
weights. The penalty is the host's ``RIDGE * n`` on the slopes, none on the intercept.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import threading

_SRC = r"""
// block (f, i, j): sum over the rows outside fold f of Z[r, i] * Z[r, j]; Z has width p1 (the intercept, the design, then y)
extern "C" __global__ void parsimony_fold_gram_{REAL}(const {REAL}* __restrict__ Z, const int* __restrict__ folds,
        const long long n, const int p1, const int F, {REAL}* __restrict__ T)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    const long long total = (long long)F * p1 * p1;
    if (idx >= total) return;
    const int f = (int)(idx / ((long long)p1 * p1));
    const int rem = (int)(idx - (long long)f * p1 * p1);
    const int i = rem / p1, j = rem - i * p1;
    // Intentional float64: statistic kept in 64-bit precision for the selection comparison
    // Intentional float64: the fold Gram is accumulated in 64-bit, as the host solves in 64-bit
    {ACC} acc = 0.0;
    for (long long r = 0; r < n; ++r) {
        if (folds[r] != f) acc += ({ACC})Z[r * p1 + i] * ({ACC})Z[r * p1 + j];
    }
    T[idx] = ({REAL})acc;
}

// row r: squared error of y under its own fold's weights W (F, p) on [1, design]
extern "C" __global__ void parsimony_row_sqerr_{REAL}(const {REAL}* __restrict__ Z, const int* __restrict__ folds,
        const long long n, const int p1, const {REAL}* __restrict__ W, {REAL}* __restrict__ out)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    const int f = folds[r];
    const int p = p1 - 1;
    // Intentional float64: statistic kept in 64-bit precision for the selection comparison
    // Intentional float64: the prediction is accumulated in 64-bit
    {ACC} pred = 0.0;
    for (int i = 0; i < p; ++i) pred += ({ACC})Z[r * p1 + i] * ({ACC})W[f * p + i];
    const {ACC} e = ({ACC})Z[r * p1 + p] - pred;
    out[r] = ({REAL})(e * e);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernels(cp: Any, real: str) -> tuple:
    """The two kernels compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES_BY_REAL[real] = (mod.get_function(f"parsimony_fold_gram_{real}"), mod.get_function(f"parsimony_row_sqerr_{real}"))
        return _MODULES_BY_REAL[real]  # type: ignore[no-any-return]


def _launch(kern: Any, total: int) -> tuple:
    """Grid and block for ``total`` work items."""
    threads = 128
    return ((total + threads - 1) // threads,), (threads,)


def oof_squared_error_dev(design: Any, y: Any, folds: Any, ridge: float, folds_count: int, real: str = "double") -> Any:
    """Device twin of ``oof_squared_error(design, y, folds)``: ``(n,)`` device array of the per-row out-of-fold squared errors.

    ``ridge`` is the host's ``RIDGE`` and ``folds_count`` its ``FOLDS``, passed so the twin does not import the host module."""
    import cupy as cp

    # Intentional float64: statistic kept in double precision for the selection comparison
    dtype = cp.float64 if real == "double" else cp.float32
    # Intentional float64: the design and target are formed in double precision, as the host solves in double
    d_d = cp.ascontiguousarray(cp.asarray(design, dtype=dtype))
    n, k = int(d_d.shape[0]), int(d_d.shape[1])
    y_d = cp.ascontiguousarray(cp.asarray(y, dtype=dtype).ravel())
    f_d = cp.ascontiguousarray(cp.asarray(folds, dtype=cp.int32).ravel())
    p1 = k + 2  # the intercept, the design and the target
    Z = cp.empty((n, p1), dtype=dtype)
    Z[:, 0] = 1.0
    Z[:, 1 : k + 1] = d_d
    Z[:, k + 1] = y_d
    Z = cp.ascontiguousarray(Z)
    F = int(folds_count)
    p = k + 1
    T = cp.empty((F, p1, p1), dtype=dtype)
    k_gram, k_row = _kernels(cp, real)
    g, b = _launch(k_gram, F * p1 * p1)
    k_gram(g, b, (Z, f_d, cp.int64(n), cp.int32(p1), cp.int32(F), T))
    # Intentional float64: the penalty and the batched solve are in double precision
    pen = np.zeros((p, p), dtype=np.float64)
    pen[1:, 1:] = float(ridge) * n * np.eye(k)
    # Intentional float64: statistic kept in double precision for the selection comparison
    A = T[:, :p, :p].astype(cp.float64) + cp.asarray(pen)
    # Intentional float64: statistic kept in double precision for the selection comparison
    rhs = T[:, :p, p].astype(cp.float64)
    W = cp.linalg.solve(A, rhs[..., None])[..., 0]
    out = cp.empty(n, dtype=dtype)
    g, b = _launch(k_row, n)
    k_row(g, b, (Z, f_d, cp.int64(n), cp.int32(p1), cp.ascontiguousarray(W.astype(dtype)), out))
    return out
