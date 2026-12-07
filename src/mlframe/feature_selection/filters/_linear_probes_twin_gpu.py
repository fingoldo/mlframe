"""GPU twin of ``_linear_probes._logistic_loss_and_residual``: the binary L2-logistic loss terms and residuals in one fused launch.

The host function is the per-iteration body of the binary L-BFGS fit of ``ScaledLogistic``: for every row it returns the log-loss term
``log(1 + e^z) - y z`` and the residual ``sigmoid(z) - y``, both evaluated with the stable split on the sign of ``z``. The twin computes the same two
vectors on the device, one thread per row, and reduces the loss on the device. The sign split is kept, so the exponentials never overflow.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar; the parity test checks the loss
and the residual against the host function on both REAL types.
"""

from __future__ import annotations

from typing import Any

from pyutilz.performance.gpu_hw_launch import block_size_for
import threading

_SRC = r"""
extern "C" __global__ void logistic_loss_resid_{REAL}(
        const {REAL}* __restrict__ z, const {REAL}* __restrict__ y, const long long n,
        {REAL}* __restrict__ loss, {REAL}* __restrict__ resid)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} zi = z[i];
    const {REAL} yi = y[i];
    const {REAL} e = exp(-fabs(zi));
    const {REAL} pos = zi > {REAL}(0.0) ? zi : {REAL}(0.0);
    loss[i] = pos + log1p(e) - yi * zi;
    const {REAL} mu = (zi >= {REAL}(0.0)) ? {REAL}(1.0) / ({REAL}(1.0) + e) : e / ({REAL}(1.0) + e);
    resid[i] = mu - yi;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"logistic_loss_resid_{real}")
        return _MODULES_BY_REAL[real]


def logistic_loss_and_residual_dev(z: Any, y: Any, real: str = "double") -> "tuple[float, Any]":
    """``(sum_i log(1 + e^z_i) - y_i z_i, device array of sigmoid(z_i) - y_i)``, the device twin of ``_linear_probes._logistic_loss_and_residual``.

    ``z`` is the score vector and ``y`` the label codes (0 or 1) of the same length; both may be host or device arrays."""
    import cupy as cp

    # Intentional float64: the loss is a sum over rows that the L-BFGS line search compares at 1e-8 gradient tolerance
    dtype = cp.float64 if real == "double" else cp.float32
    z_d = cp.ascontiguousarray(cp.asarray(z, dtype=dtype).ravel())
    y_d = cp.ascontiguousarray(cp.asarray(y, dtype=dtype).ravel())
    n = int(z_d.shape[0])
    loss = cp.empty(n, dtype=dtype)
    resid = cp.empty(n, dtype=dtype)
    if n == 0:
        return 0.0, resid
    kern = _kernel(cp, real)
    threads = block_size_for(kern, work_items=n)  # from the device (registers of this kernel), not a literal
    grid = ((n + threads - 1) // threads,)
    kern(grid, (threads,), (z_d, y_d, cp.int64(n), loss, resid))
    total = float(cp.sum(loss, dtype=dtype))
    return total, resid


__all__ = ["logistic_loss_and_residual_dev"]
