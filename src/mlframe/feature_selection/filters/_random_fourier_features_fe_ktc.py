"""Kernel-tuning entry of the random Fourier expansion ``sqrt(2/m) * cos((X @ W) / bandwidth + b)`` of a ``(n, p)`` block: a fused parallel njit pass against the device twin, swept in
every placement. The key is the row count."""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from ._fe_usability_signal import _crit_np_dtype
from ._ktc_entry import column_entry
from ._random_fourier_features_fe_twin_gpu import apply_rff_params_gpu as _dev_fn

# literal-set-ok: row grid of this kernel's own sweep, chosen for its cost curve, not a setting shared with the other sweeps
_SWEEP_ROWS = [10_000, 100_000, 1_000_000]
_SWEEP_P = 4
_SWEEP_M = 64


@njit(cache=True, nogil=True, parallel=True)
def _rff_njit(X, W, b, bandwidth, scale, out):
    """``out[i, j] = scale * cos(sum_k X[i, k] * W[k, j] / bandwidth + b[j])`` with the projection summed in double, parallel over rows."""
    n, p = X.shape
    m = W.shape[1]
    for i in prange(n):
        for j in range(m):
            acc = 0.0
            for k in range(p):
                acc += X[i, k] * W[k, j]
            out[i, j] = np.cos(acc / bandwidth + b[j]) * scale


def _host(X, W, b, bandwidth) -> np.ndarray:
    """The host ``(n, m)`` expansion of the ``(n, p)`` block in the criterion dtype."""
    from mlframe._numba_parallel_guard import parallel_kernel_entry

    f = np.float64  # Intentional float64: the projection runs in double precision
    dtype = _crit_np_dtype()
    Xc = np.ascontiguousarray(X, dtype=dtype)
    if Xc.ndim == 1:
        Xc = Xc[:, None]
    Wc = np.ascontiguousarray(W, dtype=f)
    out = np.empty((Xc.shape[0], Wc.shape[1]), dtype=dtype)
    with parallel_kernel_entry():
        _rff_njit(Xc, Wc, np.ascontiguousarray(b, dtype=f).ravel(), float(bandwidth), math.sqrt(2.0 / Wc.shape[1]), out)
    return out


def _dev(X, W, b, bandwidth):
    """The device ``(n, m)`` expansion (None without a device)."""
    return _dev_fn(X, W, b, float(bandwidth))


def _sweep_inputs(dims: dict) -> tuple:
    """A ``(n, 4)`` block in the criterion dtype with frozen projection and phases (fixed seed) and a bandwidth of 1.5."""
    rng = np.random.default_rng(0)
    n = int(dims["n_samples"])
    return rng.standard_normal((n, _SWEEP_P)).astype(_crit_np_dtype()), rng.standard_normal((_SWEEP_P, _SWEEP_M)), rng.uniform(0.0, 2.0 * np.pi, _SWEEP_M), 1.5


_SPEC, _auto = column_entry(__name__, "random_fourier_apply_backend", _host, _dev, _sweep_inputs, _SWEEP_ROWS, rtol=1e-5, atol=1e-6, salt=1)


def apply_rff_params_auto(X: np.ndarray, W: np.ndarray, b: np.ndarray, bandwidth: float) -> np.ndarray:
    """The ``(n, m)`` random Fourier expansion of the block ``X`` on the side the cache picks for the row count."""
    return np.asarray(_auto(X, W, b, float(bandwidth)), dtype=_crit_np_dtype())


__all__ = ["_SPEC", "_SWEEP_ROWS", "apply_rff_params_auto"]
