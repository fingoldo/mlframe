"""GPU twin of ``bases._fourier_eval_njit``: the Fourier basis sum ``sum_k a_k sin(2 pi k z) + b_k cos(2 pi k z)`` in one fused launch.

Each thread evaluates one sample ``z[i]`` over all harmonics ``k = 1..K`` from registers and writes ``out[i]``. ``c`` packs
``[a_1, b_1, ..., a_K, b_K]`` as on the host. Type-generic source: ``{REAL}`` is the value type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._twin_launch import threads_for
import threading

_SRC = r"""
extern "C" __global__ void fourier_eval_{REAL}(
        const {REAL}* __restrict__ z, const {REAL}* __restrict__ c, const long long n, const int K, {REAL}* __restrict__ out)
{
    const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= n) return;
    const {REAL} two_pi = {REAL}(6.283185307179586476925286766559);
    const {REAL} zi = z[i];
    {REAL} s = {REAL}(0.0);
    for (int k = 1; k <= K; ++k) {
        const {REAL} a = two_pi * {REAL}(k) * zi;
        s += c[2 * (k - 1)] * sin(a) + c[2 * (k - 1) + 1] * cos(a);
    }
    out[i] = s;
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"fourier_eval_{real}")
        return _MODULES_BY_REAL[real]


def fourier_eval_dev(z: Any, c: Any, real: str = "double") -> Any:
    """Device array of length ``n``: ``_fourier_eval_njit(z, c)`` (``z`` the rescaled input, ``c`` the length-``2K`` coefficient vector)."""
    import cupy as cp

    # Intentional float64: the host kernel accumulates in float64 and the Fourier basis feeds the MI scores, so the double module is the default
    dtype = cp.float64 if real == "double" else cp.float32
    z_d = cp.ascontiguousarray(cp.asarray(z, dtype=dtype).ravel())
    c_d = cp.ascontiguousarray(cp.asarray(c, dtype=dtype).ravel())
    n = int(z_d.shape[0])
    K = int(c_d.shape[0]) // 2
    out = cp.empty(n, dtype=dtype)
    if n == 0:
        return out
    if K == 0:
        out[:] = 0
        return out
    threads = threads_for(_kernel(cp, real), n)
    grid = ((n + threads - 1) // threads,)
    _kernel(cp, real)(grid, (threads,), (z_d, c_d, cp.int64(n), np.int32(K), out))
    return out
