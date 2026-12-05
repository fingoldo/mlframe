"""GPU twin of ``_pid_decomposition._mi_x_pair_y_njit``: the plug-in mutual information ``I({X_1, X_2}; Y)`` of a ``(K_x1, K_x2, K_y)`` count tensor, in
one fused launch.

A single block runs the whole plug-in estimate on a small joint (the tensor is the table of one candidate pair, a few thousand cells at most):
the total count is a shared-memory tree reduction; the ``p(y)`` and ``p(x1, x2)`` marginals are each owned by one thread that sums its own row of
the tensor, so their order is fixed; the mutual information is a tree reduction of the per-cell terms. The joint must fit the block's shared memory
(``K_y + K_x1 K_x2 + blockDim`` doubles, within 48 KB), and the wrapper returns None above that, or without a CUDA device. The host path stays.

Type-generic source: ``{REAL}`` is the type of the joint tensor and of the result; ``{ACC}`` is the type of the probabilities, the marginals and the
logarithms. Both are double, because the plug-in MI is a selection statistic that the host computes in double.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SHARED_BYTES_MAX = 48 * 1024

_SRC = r"""
extern "C" __global__ void mi_x_pair_y_{REAL}(const {REAL}* __restrict__ joint, const long long K1, const long long K2, const long long Ky, {REAL}* __restrict__ out)
{
    extern __shared__ {ACC} shm[];
    {ACC}* py = shm;
    {ACC}* pxx = py + Ky;
    {ACC}* red = pxx + K1 * K2;
    const int tid = threadIdx.x;
    const long long cells = K1 * K2 * Ky;
    const long long ij_total = K1 * K2;

    {ACC} part = ({ACC})0;
    for (long long c = tid; c < cells; c += blockDim.x) part += ({ACC})joint[c];
    red[tid] = part;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const {ACC} N = red[0];
    if (!(N > ({ACC})0)) {
        if (tid == 0) out[0] = ({REAL})0;
        return;
    }
    for (long long k = tid; k < Ky; k += blockDim.x) {
        {ACC} s = ({ACC})0;
        for (long long ij = 0; ij < ij_total; ++ij) s += ({ACC})joint[ij * Ky + k] / N;
        py[k] = s;
    }
    for (long long ij = tid; ij < ij_total; ij += blockDim.x) {
        {ACC} s = ({ACC})0;
        for (long long k = 0; k < Ky; ++k) s += ({ACC})joint[ij * Ky + k] / N;
        pxx[ij] = s;
    }
    __syncthreads();

    {ACC} term = ({ACC})0;
    for (long long c = tid; c < cells; c += blockDim.x) {
        const long long ij = c / Ky;
        const long long k = c % Ky;
        const {ACC} pj = ({ACC})joint[c] / N;
        if (pxx[ij] > ({ACC})0 && pj > ({ACC})0 && py[k] > ({ACC})0) term += pj * log(pj / (pxx[ij] * py[k]));
    }
    red[tid] = term;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    if (tid == 0) out[0] = ({REAL})fmax(red[0], ({ACC})0);
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"mi_x_pair_y_{real}")
        return _MODULES_BY_REAL[real]


def _cupy_or_none() -> Any:
    """The cupy module when a CUDA device is present, else None."""
    try:
        import cupy as cp

        return cp if cp.cuda.runtime.getDeviceCount() > 0 else None
    except Exception as exc:
        logger.debug("_cupy_or_none: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def mi_x_pair_y_gpu(joint: Any) -> "float | None":
    """Device form of ``_mi_x_pair_y_njit(joint)``: the plug-in ``I({X_1, X_2}; Y)`` in nats as a Python float, or None without a CUDA device or when
    the joint does not fit one block's shared memory."""
    cp = _cupy_or_none()
    if cp is None:
        return None
    real = "double"
    # Intentional float64: the plug-in MI is a selection statistic computed in double, as the host kernel is
    J = cp.ascontiguousarray(cp.asarray(joint, dtype=cp.float64))
    K1, K2, Ky = (int(v) for v in J.shape)
    if J.size == 0:
        return 0.0
    k = _kernel(cp, real)
    threads = threads_for(k, int(J.size))
    threads = 1 << (int(threads).bit_length() - 1)
    shared = 8 * (Ky + K1 * K2 + threads)
    if shared > _SHARED_BYTES_MAX:
        return None
    Jd = J.ravel()
    # Intentional float64: the result is returned in double, as the host returns it
    out = cp.empty(1, dtype=cp.float64)
    k((1,), (threads,), (Jd, np.int64(K1), np.int64(K2), np.int64(Ky), out), shared_mem=shared)
    return float(out.get()[0])


__all__ = ["mi_x_pair_y_gpu"]
