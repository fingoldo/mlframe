"""GPU twin of ``_sliced_inverse_regression_fe._sir_fit``: the top SIR eigendirections of ``X`` against the slice labels.

Fused kernels build the centred covariance ``Sigma`` and the between-slice-mean covariance ``M`` (one thread per ``(i, j)`` entry, the rows
and the slices summed inside the thread), after one block-per-column mean kernel and one thread-per-(slice, column) mean kernel. The
generalized eigenproblem ``M v = lambda Sigma v`` is then solved with the ridged ``Sigma`` by Cholesky whitening: ``A = L^-1 M L^-T``,
``eigh(A)``, ``v = L^-T u``. Those factorizations are cuSOLVER calls through cupy, not compute composed from cupy operations.

``{REAL}`` is the value type of ``X``; the statistics are ``{ACC}`` (float64, Intentional float64 below: the generalized eigenproblem of a
covariance needs double precision). The slice labels are mapped to ``0..H-1`` on the host (a label vector, not a value column).
Block sizes come from ``threads_for``. Returns ``(x_mean, directions)`` as device arrays, or ``None`` for degenerate input or without CUDA.
Eigenvector signs are not fixed by the solver, so parity is checked on the subspace.
"""

from __future__ import annotations

from typing import Any, Optional


from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void sir_colmean_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, {ACC}* __restrict__ mean)
{
    extern __shared__ {ACC} sh[];
    const int j = blockIdx.x, T = blockDim.x, tid = threadIdx.x;
    {ACC} s = 0;
    for (long long r = tid; r < n; r += T) s += ({ACC})X[r * p + j];
    sh[tid] = s;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) { if (tid < st) sh[tid] += sh[tid + st]; __syncthreads(); }
    if (tid == 0) mean[j] = sh[0] / ({ACC})n;
}

extern "C" __global__ void sir_slice_mean_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, const int H,
        const int* __restrict__ lab, const {ACC}* __restrict__ cnt, {ACC}* __restrict__ smean)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= H * p) return;
    const int h = idx / p, i = idx % p;
    {ACC} s = 0;
    for (long long r = 0; r < n; ++r) if (lab[r] == h) s += ({ACC})X[r * p + i];
    smean[idx] = s / cnt[h];
}

extern "C" __global__ void sir_mats_{REAL}(const {REAL}* __restrict__ X, const long long n, const int p, const int H,
        const {ACC}* __restrict__ mean, const {ACC}* __restrict__ smean, const {ACC}* __restrict__ cnt,
        {ACC}* __restrict__ Sigma, {ACC}* __restrict__ M)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= p * p) return;
    const int i = idx / p, j = idx % p;
    {ACC} s = 0;
    for (long long r = 0; r < n; ++r) s += (({ACC})X[r * p + i] - mean[i]) * (({ACC})X[r * p + j] - mean[j]);
    Sigma[idx] = s / ({ACC})n;
    {ACC} m = 0;
    for (int h = 0; h < H; ++h) {
        const {ACC} di = smean[h * p + i] - mean[i], dj = smean[h * p + j] - mean[j];
        m += (cnt[h] / ({ACC})n) * di * dj;
    }
    M[idx] = m;
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _cupy() -> Any:
    """Return the cupy module when at least one CUDA device is available, otherwise None."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception as exc:
        logger.debug("_cupy: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _module(cp: Any, real: str) -> Any:
    """Compile the kernel source for the value type ``real`` once and return the cached RawModule."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES[real] = cp.RawModule(code=src, options=("--std=c++14",))
        return _MODULES[real]


def _kernel(cp: Any, real: str, name: str) -> Any:
    """Return the function ``{name}_{real}`` from the compiled module for the value type ``real``."""
    return _module(cp, real).get_function(f"{name}_{real}")


def _block(kernel: Any, work: int) -> int:
    """Return a block size for ``kernel`` covering ``work`` items: at least 32, at most 1024, rounded down to a power of two."""
    t = max(32, int(threads_for(kernel, max(1, int(work)))))
    return min(1024, 1 << (t.bit_length() - 1))


def sir_fit_dev(X: Any, slice_ids: Any, n_directions: int, real: str = "double") -> Optional[tuple]:
    """Device twin of ``_sir_fit``'s eigen-solve: ``(x_mean, directions)`` device arrays in double, or ``None``."""
    cp = _cupy()
    if cp is None:
        return None
    # Intentional float64: the value type is float64 by default, matching the host covariance
    Xd = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float64 if real == "double" else cp.float32))
    n, p = int(Xd.shape[0]), int(Xd.shape[1])
    uniq, inv = cp.unique(cp.asarray(slice_ids).ravel(), return_inverse=True)
    H = int(uniq.shape[0])
    if H < 2:
        return None
    # Intentional float64: statistics and the covariance pipeline are kept in double precision
    cnt = cp.bincount(inv.ravel(), minlength=H).astype(cp.float64)
    lab = inv.ravel().astype(cp.int32)

    mean = cp.empty(p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    mk = _kernel(cp, real, "sir_colmean")
    Tm = _block(mk, n)
    mk((p,), (Tm,), (Xd, cp.int64(n), cp.int32(p), mean), shared_mem=8 * Tm)

    smean = cp.empty(H * p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    sk = _kernel(cp, real, "sir_slice_mean")
    th = _block(sk, H * p)
    sk(((H * p + th - 1) // th,), (th,), (Xd, cp.int64(n), cp.int32(p), cp.int32(H), lab, cnt, smean))

    Sigma = cp.empty(p * p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    M = cp.empty(p * p, dtype=cp.float64)
    mt = _kernel(cp, real, "sir_mats")
    tm = _block(mt, p * p)
    mt(((p * p + tm - 1) // tm,), (tm,), (Xd, cp.int64(n), cp.int32(p), cp.int32(H), mean, smean, cnt, Sigma, M))

    Sigma = Sigma.reshape(p, p)
    M = M.reshape(p, p)
    trace = float(cp.trace(Sigma))
    if trace <= 1e-12:
        return None
    S = Sigma + (1e-8 * trace / p) * cp.eye(p, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    try:
        L = cp.linalg.cholesky(S)
    except Exception as exc:
        logger.debug("sir_fit_dev: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    Z = cp.linalg.solve(L, M)
    A = cp.linalg.solve(L, Z.T).T
    A = (A + A.T) * 0.5
    eigvals, U = cp.linalg.eigh(A)
    order = cp.argsort(eigvals)[::-1]
    k = min(int(n_directions), p)
    V = cp.linalg.solve(L.T, U[:, order[:k]])
    if not bool(cp.isfinite(V).all()):
        return None
    return mean, V


__all__ = ["sir_fit_dev"]
