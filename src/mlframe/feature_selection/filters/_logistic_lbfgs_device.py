"""Device objective of the binary L-BFGS fit of ``_linear_probes.ScaledLogistic``.

The host fit hands scipy's L-BFGS-B an objective that forms the scores ``A w + b``, the loss terms and residuals, and the gradient ``A^T r`` from the standardised
``(n, p)`` design in host memory: two BLAS matrix-vector products a call, 1.4 ms at 1333 x 1000 (the retention gate's wide 3-fold probe), and about seventy calls a fold.
Here the design is standardised once on the device (``(x - mean) / scale`` in double from the host's own ``mean`` and ``scale``, the same IEEE operations, so the device
design equals the host one bit for bit) and every objective call runs on it: one upload of the ``p + 1`` coefficients, the two products (cuBLAS), the fused loss / residual
kernel of ``_linear_probes_twin_gpu`` and one read-back of the gradient, the residual sum and the loss sum (0.45 ms a call). scipy's minimiser itself is unchanged, so the
iterates follow the host's up to the summation order of the products (coefficients within 3e-13 of the host fit at 1333 x 1000).

Measured against the host fit (GTX 1050 Ti, whole ``ScaledLogistic.fit``): 1333 x 1000 0.102 s against 0.406 s, 100000 x 50 0.112 against 0.171, 30000 x 200 0.119
against 0.157, 10000 x 100 0.025 against 0.032. The kernel tuning cache entry in ``_logistic_lbfgs_ktc`` picks the side per shape.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def minimise_binary_device(X: np.ndarray, mean: np.ndarray, scale: np.ndarray, codes: np.ndarray, C: float, options: dict) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    """``(coef (1, p), intercept (1,))`` of the binary penalised log-loss fit of ``ScaledLogistic._minimise`` with the objective on the device; ``None`` when the device
    cannot hold the design (the host fit answers)."""
    import cupy as cp
    from scipy.optimize import minimize

    from ._device_budget import fits
    from ._linear_probes_twin_gpu import _kernel

    n, p = int(X.shape[0]), int(X.shape[1])
    # Intentional float64: the design, the scores and the gradient are double as in the host fit, compared at a 1e-8 gradient tolerance
    need = n * p * 8 + n * np.dtype(X.dtype).itemsize * p + 4 * n * 8
    if not fits(cp, need):
        return None
    A = cp.asarray(np.ascontiguousarray(X)).astype(cp.float64)  # Intentional float64: the standardised design is double as on the host
    A -= cp.asarray(mean, dtype=cp.float64)  # Intentional float64: the host's own column means
    A /= cp.asarray(scale, dtype=cp.float64)  # Intentional float64: the host's own column scales
    y = cp.asarray(codes, dtype=cp.float64)  # Intentional float64: the label codes enter the double loss
    loss = cp.empty(n, dtype=cp.float64)  # Intentional float64: per-row loss terms of the double objective
    resid = cp.empty(n, dtype=cp.float64)  # Intentional float64: per-row residuals of the double objective
    theta_d = cp.empty(p + 1, dtype=cp.float64)  # Intentional float64: the coefficients of the double objective
    out = cp.empty(p + 2, dtype=cp.float64)  # Intentional float64: gradient, residual sum and loss sum read back together
    kernel = _kernel(cp, "double")
    blocks = ((n + 255) // 256,)

    def binary(theta: np.ndarray) -> "tuple[float, np.ndarray]":
        """Binary penalised log loss and its gradient on the device design; ``theta = [w, b]``."""
        theta_d.set(theta)
        z = A @ theta_d[:p]
        z += theta_d[p]
        kernel(blocks, (256,), (z, y, np.int64(n), loss, resid))  # launch-ok: one thread a row, the block of the twin kernel
        out[:p] = resid @ A
        out[p] = resid.sum()
        out[p + 1] = loss.sum()
        h = out.get()
        w = theta[:p]
        grad = h[: p + 1]
        grad[:p] += w / C
        return float(h[p + 1]) + 0.5 * float(w @ w) / C, grad

    res = minimize(binary, np.zeros(p + 1), jac=True, method="L-BFGS-B", options=options)
    return res.x[:p].reshape(1, -1), np.asarray([res.x[p]])


__all__ = ["minimise_binary_device"]
