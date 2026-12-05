"""GPU twin of the RBF Gram matrix of ``_renyi_alpha._rbf_gram``: ``K[i, j] = exp(-||x_i - x_j||^2 / (2 sigma^2))`` for a ``(n, d)`` block, in one
fused launch.

The block is centred on the device first (the kernel depends only on differences), then one thread per cell sums the squared differences over the
``d`` columns directly and writes the exponential. The direct difference has no cancellation, so it agrees with the host expansion
``|a|^2 + |b|^2 - 2 a.b`` to rounding. The bandwidth is Silverman's rule from the host helper, unless the caller passes ``sigma``. The Gram matrix
is returned in double precision, because the Rényi entropy it feeds holds a 1e-9 offset-invariance contract. Returns None when no CUDA device is
available, or when the ``n x n`` matrix would take more than half of the free device memory; the host path stays.

Type-generic source: ``{REAL}`` is the type of the staged block, the distances and the Gram matrix. It is double: the Rényi entropy the Gram matrix feeds holds a 1e-9
offset-invariance contract that float32 cannot meet.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void rbf_gram_{REAL}(const {REAL}* __restrict__ X, {REAL}* __restrict__ K, const long long n, const int d, const {REAL} inv_two_s2)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;
    const long long i = idx / n;
    const long long j = idx % n;
    {REAL} d2 = ({REAL})0;
    for (int k = 0; k < d; ++k) {
        const {REAL} diff = X[i * d + k] - X[j * d + k];
        d2 += diff * diff;
    }
    K[idx] = exp(-d2 * inv_two_s2);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real``; only ``"double"`` is ever requested (see the module docstring)."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"rbf_gram_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _sigma_dev(X: Any) -> float:
    """Silverman's bandwidth of the device block ``X`` (the rule of ``_renyi_alpha._silverman_sigma``)."""
    n, d = int(X.shape[0]), int(X.shape[1])
    std = float(X.std(axis=0).mean())
    if std <= 0.0 or n <= 1:
        return 1.0
    return float(std * (n ** (-1.0 / (d + 4))))


def rbf_gram_gpu(x: Any, sigma: Optional[float] = None) -> "np.ndarray | None":
    """Device form of ``_rbf_gram(x, sigma)`` for a host or device block: the ``(n, n)`` double Gram matrix on the host, or None without a CUDA device or without memory for it."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    x64 = cp.asarray(x, dtype=cp.float64)  # Intentional float64: the block is read in double, as the host reads it; the Gram matrix must hold the 1e-9 contract
    if x64.ndim == 1:
        x64 = x64.reshape(-1, 1)
    n, d = int(x64.shape[0]), int(x64.shape[1])
    if sigma is None:
        sigma = _sigma_dev(x64)
    sigma = max(float(sigma), 1e-12)
    free_bytes, _ = cp.cuda.runtime.memGetInfo()
    if n * n * 8 > free_bytes // 2:
        return None
    real = "double"
    Xd = cp.ascontiguousarray(x64 - x64.mean(axis=0, keepdims=True))
    # Intentional float64: the Gram matrix is written in double, as the Rényi entropy it feeds needs the 1e-9 contract
    K = cp.empty((n, n), dtype=cp.float64)
    k = _kernel(cp, real)
    total = n * n
    threads = threads_for(k, total)
    k(((total + threads - 1) // threads,), (threads,), (Xd, K, np.int64(n), np.int32(d), np.float64(1.0 / (2.0 * sigma * sigma))))  # Intentional float64: the twin's statistic is compared with the host at double precision
    return K.get()  # type: ignore[no-any-return]


__all__ = ["rbf_gram_gpu"]
