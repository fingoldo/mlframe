"""GPU twin of ``_random_fourier_features_fe._apply_rff_params``: the closed-form random Fourier expansion ``sqrt(2/m) * cos((X @ W) / bandwidth + b)``
of a ``(n, p)`` block into ``(n, m)`` columns, in one fused launch.

One thread per output cell: it accumulates the ``p`` products of its row of ``X`` with its column of ``W`` in double precision, adds the phase,
and writes the cosine. Nothing ``(n, m)`` in double is staged on the device beyond the output. Returns None when no CUDA device is available,
so the host path stays.

Type-generic source: ``{REAL}`` is the type of the block ``X`` and of the output, taken from the criterion dtype; ``{ACC}`` is the type of the
projection, the phase and the cosine.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._fe_usability_signal import _crit_np_dtype
from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void rff_apply_{REAL}(const {REAL}* __restrict__ X, const {ACC}* __restrict__ W, const {ACC}* __restrict__ b, {REAL}* __restrict__ out,
                                           const long long n, const int p, const int m, const {ACC} inv_bw, const {ACC} scale)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * (long long)m) return;
    const long long i = idx / m;
    const int j = (int)(idx % m);
    {ACC} acc = ({ACC})0;
    for (int k = 0; k < p; ++k) {
        acc += ({ACC})X[i * p + k] * W[(long long)k * m + j];
    }
    const {ACC} z = acc * inv_bw + b[j];
    out[idx] = ({REAL})(cos(z) * scale);
}
"""

_MODULES_BY_REAL: dict = {}


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES_BY_REAL:
        src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
        _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"rff_apply_{real}")
    return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception:
        return None


def apply_rff_params_gpu(X: Any, W: Any, b: Any, bandwidth: float) -> "np.ndarray | None":
    """Device form of ``_apply_rff_params(X, W, b, bandwidth)``: the ``(n, m)`` expansion on the host, or None without a CUDA device."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    dtype = _crit_np_dtype()
    real = "float" if dtype == np.float32 else "double"
    X_host = np.asarray(X, dtype=dtype)
    if X_host.ndim == 1:
        X_host = X_host[:, None]
    n, p = X_host.shape
    W_host = np.asarray(W, dtype=np.float64)
    m = int(W_host.shape[1])
    if n < 1:
        return np.empty((0, m), dtype=dtype)
    Xd = cp.ascontiguousarray(cp.asarray(X_host))
    # Intentional float64: the projection is summed in double, as the host does (W64), so the device and host expansions agree
    Wd = cp.ascontiguousarray(cp.asarray(W_host, dtype=cp.float64))
    # Intentional float64: the phase offsets are added in double, as the host adds them to the double projection
    bd = cp.ascontiguousarray(cp.asarray(np.asarray(b, dtype=np.float64).ravel()))
    out = cp.empty((n, m), dtype=dtype)
    k = _kernel(cp, real)
    total = n * m
    threads = threads_for(k, total)
    scale = float(np.sqrt(2.0 / m))
    k(
        ((total + threads - 1) // threads,),
        (threads,),
        (Xd, Wd, bd, out, np.int64(n), np.int32(p), np.int32(m), np.float64(1.0 / float(bandwidth)), np.float64(scale)),
    )
    return out.get()


__all__ = ["apply_rff_params_gpu"]
