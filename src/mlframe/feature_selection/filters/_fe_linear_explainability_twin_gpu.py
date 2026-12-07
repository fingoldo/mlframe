"""GPU twin of the normal-equation sums behind ``_fe_linear_explainability.raws_linearly_explain_y``: ``X^T X`` and ``X^T y`` of the design.

The linear probe solves the least-squares problem through these two sums, the O(n p^2) step of every fit it makes. The twin accumulates both
in one fused launch (one thread per row, ``atomicAdd`` into the lower triangle of the Gram matrix and into the cross-product vector) and
mirrors the triangle on the device. The probe's fold logic and R^2 decision stay on the host. Type-generic source: ``{REAL}`` is the input
type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any

from pyutilz.performance.gpu_hw_launch import block_size_for
import threading

_SRC = r"""
extern "C" __global__ void normal_eq_{REAL}(
        const {REAL}* __restrict__ X, const {REAL}* __restrict__ y, const long long n, const int p,
        {REAL}* __restrict__ gram, {REAL}* __restrict__ xty)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL}* row = X + i * p;
    const {REAL} yi = y[i];
    for (int a = 0; a < p; ++a) {
        atomicAdd(&xty[a], row[a] * yi);
        for (int b = 0; b <= a; ++b) atomicAdd(&gram[a * p + b], row[a] * row[b]);
    }
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The normal-equation kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"normal_eq_{real}")
        return _MODULES_BY_REAL[real]


def linear_normal_equations_dev(X: Any, y: Any, real: str = "double") -> "tuple[Any, Any]":
    """``(X^T X, X^T y)`` of the design ``X`` (n, p) and the target ``y`` (n,), both device arrays, equal to the host ``X.T @ X`` and ``X.T @ y``.

    Callers pass finite values (the probe zeroes non-finite entries before the fit), as the host does."""
    import cupy as cp

    # Intentional float64: the normal equations are accumulated in double by default; the float module serves float32 designs
    dtype = cp.float64 if real == "double" else cp.float32
    X_d = cp.asarray(X, dtype=dtype)
    n = int(X_d.shape[0])
    X_d = cp.ascontiguousarray(X_d.reshape(n, -1))
    p = int(X_d.shape[1])
    y_d = cp.ascontiguousarray(cp.asarray(y, dtype=dtype).ravel())
    gram_low = cp.zeros((p, p), dtype=dtype)
    xty = cp.zeros(p, dtype=dtype)
    if n == 0 or p == 0:
        return gram_low, xty
    kern = _kernel(cp, real)
    threads = block_size_for(kern, work_items=n)  # from the device, not a literal
    grid = ((n + threads - 1) // threads,)
    kern(grid, (threads,), (X_d, y_d, cp.int64(n), cp.int32(p), gram_low, xty))
    gram = gram_low + gram_low.T - cp.diag(cp.diag(gram_low))
    return gram, xty
