"""GPU twin of ``_ledoit_wolf.ledoit_wolf_fit``: the Ledoit-Wolf shrunk covariance and its pseudo-inverse, five fused kernels on the device.

The kernels: ``ledoit_means_{REAL}`` (one thread per column), ``ledoit_gram_{REAL}`` (one thread per Gram entry, which also accumulates the
shrinkage moments), ``ledoit_row_moments_{REAL}`` (one thread per row, the row sums of squares), ``ledoit_covariance_{REAL}`` (the shrunk
matrix, one thread per entry) and ``ledoit_precision_{REAL}`` (the pseudo-inverse from the eigenvectors, one thread per entry). The shrinkage
scalar is computed on the host from the three moments, and the Hermitian eigendecomposition is the cuSOLVER call ``cp.linalg.eigh``.

Block sizes come from ``threads_for``. The statistic is double precision throughout, so the type is fixed to double: the shrinkage sums fourth
powers of the data. Returns ``None`` when no CUDA device is usable, so the host path stays.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._gpu_policy import cuda_available_for_run, gpu_globally_disabled
from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void ledoit_means_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, {REAL}* __restrict__ mu)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= p) return;
    {ACC} s = 0;
    for (long long r = 0; r < n; ++r) s += ({ACC})X[r * p + i];
    mu[i] = ({REAL})(s / ({ACC})n);
}

extern "C" __global__ void ledoit_gram_{REAL}(const {REAL}* __restrict__ X, const {REAL}* __restrict__ mu, const long long n, const int p,
        {REAL}* __restrict__ G, {ACC}* __restrict__ moments)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= (long long)p * p) return;
    const int i = (int)(idx / p), j = (int)(idx - (long long)i * p);
    {ACC} acc = 0;
    for (long long r = 0; r < n; ++r) acc += (({ACC})X[r * p + i] - ({ACC})mu[i]) * (({ACC})X[r * p + j] - ({ACC})mu[j]);
    G[idx] = ({REAL})acc;
    atomicAdd(&moments[1], acc * acc);
    if (i == j) atomicAdd(&moments[2], acc);
}

extern "C" __global__ void ledoit_row_moments_{REAL}(const {REAL}* __restrict__ X, const {REAL}* __restrict__ mu, const long long n, const int p,
        {ACC}* __restrict__ moments)
{
    const long long r = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (r >= n) return;
    {ACC} s = 0;
    for (int i = 0; i < p; ++i) {
        const {ACC} c = ({ACC})X[r * p + i] - ({ACC})mu[i];
        s += c * c;
    }
    atomicAdd(&moments[0], s * s);
}

extern "C" __global__ void ledoit_covariance_{REAL}(const {REAL}* __restrict__ G, const long long n, const int p, const {ACC} shrink,
        const {ACC} mu, {REAL}* __restrict__ C)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= (long long)p * p) return;
    const int i = (int)(idx / p), j = (int)(idx - (long long)i * p);
    {ACC} v = (({ACC})1 - shrink) * ({ACC})G[idx] / ({ACC})n;
    if (i == j) v += shrink * mu;
    C[idx] = ({REAL})v;
}

extern "C" __global__ void ledoit_precision_{REAL}(const {REAL}* __restrict__ V, const {ACC}* __restrict__ inv_w, const int p, {REAL}* __restrict__ P)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= (long long)p * p) return;
    const int i = (int)(idx / p), j = (int)(idx - (long long)i * p);
    {ACC} acc = 0;
    for (int k = 0; k < p; ++k) acc += ({ACC})V[i * p + k] * inv_w[k] * ({ACC})V[j * p + k];
    P[idx] = ({REAL})acc;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_KERNEL_NAMES = ("ledoit_means", "ledoit_gram", "ledoit_row_moments", "ledoit_covariance", "ledoit_precision")


def _kernels(cp: Any, real: str) -> dict:
    """The five kernels compiled for ``real``, one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", real)
            mod = cp.RawModule(code=src, options=("--std=c++14",))
            _MODULES[real] = {name: mod.get_function(f"{name}_{real}") for name in _KERNEL_NAMES}
        return _MODULES[real]  # type: ignore[no-any-return]


def ledoit_wolf_fit_dev(X: Any, variant: str = "blas") -> "tuple[np.ndarray, np.ndarray, np.ndarray, float] | None":
    """``(location, covariance, precision, shrinkage)`` as host arrays, the same tuple as ``ledoit_wolf_fit``, or ``None`` without a usable device."""
    if gpu_globally_disabled() or not cuda_available_for_run():
        return None
    import cupy as cp

    # Intentional float64: the shrinkage sums fourth powers of the data, which overflow single precision for large columns
    A = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float64))
    if A.ndim != 2:
        raise ValueError(f"ledoit_wolf_fit_dev: expected a 2-D array, got shape {A.shape}")
    n, p = int(A.shape[0]), int(A.shape[1])
    # Intentional float64: the kernels are compiled for double precision, the type the shrinkage statistics need
    real = "double"
    K = _kernels(cp, real)
    # Intentional float64: all statistics and the shrinkage scalar are double precision
    mu = cp.empty(p, dtype=cp.float64)
    G = cp.empty((p, p), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    C = cp.empty((p, p), dtype=cp.float64)
    P = cp.empty((p, p), dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    moments = cp.zeros(3, dtype=cp.float64)
    if variant == "serial":
        t = threads_for(K["ledoit_means"], p)
        K["ledoit_means"](((p + t - 1) // t,), (t,), (A, cp.int64(n), cp.int32(p), mu))
        t = threads_for(K["ledoit_gram"], p * p)
        K["ledoit_gram"](((p * p + t - 1) // t,), (t,), (A, mu, cp.int64(n), cp.int32(p), G, moments))
    else:
        # the column means and the centred Gram matrix by one reduction and one cuBLAS product: the serial kernels ran p and p * p threads over every row
        mu = A.mean(axis=0)
        Cc = A - mu
        G = Cc.T @ Cc
        moments[1] = (G * G).sum()
        moments[2] = cp.trace(G)
    t = threads_for(K["ledoit_row_moments"], n)
    K["ledoit_row_moments"](((n + t - 1) // t,), (t,), (A, mu, cp.int64(n), cp.int32(p), moments))
    m = moments.get()
    beta_acc, delta_acc, trace_gram = float(m[0]), float(m[1]) / n**2, float(m[2])
    # Intentional float64: the host scalar mu is the mean eigenvalue of the empirical covariance
    mu_scalar = trace_gram / n / p
    if p == 1:
        shrinkage = 0.0
    else:
        beta_raw = 1.0 / (p * n) * (beta_acc / n - delta_acc)
        delta = delta_acc - 2.0 * mu_scalar * (trace_gram / n) + p * mu_scalar**2
        delta /= p
        beta = min(beta_raw, delta)
        shrinkage = 0.0 if beta == 0.0 else beta / delta
    t = threads_for(K["ledoit_covariance"], p * p)
    K["ledoit_covariance"](((p * p + t - 1) // t,), (t,), (G, cp.int64(n), cp.int32(p), cp.float64(shrinkage), cp.float64(mu_scalar), C))  # Intentional float64: the twin's statistic is compared with the host at double precision
    # Intentional float64: the eigendecomposition of the Hermitian covariance, numpy's pinv(hermitian=True) cutoff
    w, V = cp.linalg.eigh(C)
    w_h = w.get()
    cutoff = 1e-15 * float(np.abs(w_h).max())
    inv_w = np.where(np.abs(w_h) > cutoff, 1.0 / np.where(np.abs(w_h) > cutoff, w_h, 1.0), 0.0)
    t = threads_for(K["ledoit_precision"], p * p)
    K["ledoit_precision"](((p * p + t - 1) // t,), (t,), (cp.ascontiguousarray(V), cp.asarray(inv_w, dtype=cp.float64), cp.int32(p), P))  # Intentional float64: the twin's statistic is compared with the host at double precision
    return mu.get(), C.get(), P.get(), float(shrinkage)
