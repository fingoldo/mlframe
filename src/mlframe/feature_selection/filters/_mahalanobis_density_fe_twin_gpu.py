"""GPU twin of ``_mahalanobis_density_fe._score_from_frozen``: one fused kernel, one thread per row, computing the Mahalanobis distance from a frozen mean and inverse covariance.

Kernel ``mahal_scores_{REAL}``: the row is centred on ``mu`` and the quadratic form ``delta' S delta`` is accumulated in ``{ACC}``, then the square root is written at
``{REAL}``, the policy dtype the host returns. Block size comes from ``threads_for``. Returns ``None`` when no CUDA device is usable. ``X_cols`` goes up in row blocks of at most
``_BLOCK_BYTES`` (the rows are independent).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._device_blocks import item_blocks
from ._fe_usability_signal import _crit_np_dtype
from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_BLOCK_BYTES = 256 << 20  # device bytes of one row block of X_cols and its scores

_SRC = r"""
extern "C" __global__ void mahal_scores_{REAL}(const {ACC}* __restrict__ X, const {ACC}* __restrict__ mu, const {ACC}* __restrict__ S,
        const long long n, const int p, {REAL}* __restrict__ out)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    {ACC} d2 = 0;
    for (int i = 0; i < p; ++i) {
        const {ACC} di = X[r * p + i] - mu[i];
        {ACC} row = 0;
        for (int j = 0; j < p; ++j) row += S[i * p + j] * (X[r * p + j] - mu[j]);
        d2 += di * row;
    }
    out[r] = ({REAL})sqrt(d2 > 0 ? d2 : ({ACC})0);
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str, acc: str) -> Any:
    """The score kernel compiled for the output type ``real`` (accumulator ``acc``), one module per pair."""
    with _CACHE_LOCK:
        key = (real, acc)
        if key not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", acc)
            _MODULES[key] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"mahal_scores_{real}")
        return _MODULES[key]


def mahalanobis_scores_dev(X_cols: np.ndarray, mu: np.ndarray, sigma_inv: np.ndarray) -> "np.ndarray | None":
    """Device twin of ``_score_from_frozen``: the ``(n,)`` distances at the policy dtype, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    f = cp.float64  # Intentional float64: the frozen statistics and the centred row are double precision, as in the host payload
    X = X_cols if hasattr(X_cols, "shape") else np.asarray(X_cols)
    n, p = int(X.shape[0]), int(X.shape[1])
    out_dtype = _crit_np_dtype()
    # Intentional float64: the accumulator of the quadratic form is double precision
    acc = "double"
    real = "double" if np.dtype(out_dtype) == np.float64 else "float"  # Intentional float64: the twin's statistic is compared with the host at double precision
    kern = _kernel(cp, real, acc)
    d_mu = cp.ascontiguousarray(cp.asarray(mu, dtype=f))
    d_S = cp.ascontiguousarray(cp.asarray(sigma_inv, dtype=f))
    host = np.empty(n, dtype=np.float64 if real == "double" else np.float32)  # Intentional float64: the twin's statistic is compared with the host at double precision
    # row blocks: the rows are independent, so the device holds at most _BLOCK_BYTES of X (and its scores) at once whatever n is
    for r0, r1 in item_blocks(cp, n, (p + 1) * 8, _BLOCK_BYTES):
        d_X = cp.ascontiguousarray(cp.asarray(X[r0:r1], dtype=f))
        out = cp.empty(r1 - r0, dtype=cp.float64 if real == "double" else cp.float32)  # Intentional float64: the twin's statistic is compared with the host at double precision
        t = threads_for(kern, r1 - r0)
        kern(((r1 - r0 + t - 1) // t,), (t,), (d_X, d_mu, d_S, cp.int64(r1 - r0), cp.int32(p), out))
        host[r0:r1] = out.get()
    return host.astype(out_dtype, copy=False)
