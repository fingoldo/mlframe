"""GPU twin of ``_unary_credit_stats.robust_scaled``: the column less its median over its robust spread, clipped at +-5.

The median and the quartiles are the linear-method order statistics of the column, taken by the fused rank selection of
``_target_encoding_order_stats_twin_gpu`` (keys and one device sort of the keys). The spread decision (interquartile range over 1.349 against
``SPREAD_FLOOR``, else the standard deviation floored) is a scalar choice made on the host from those statistics. The two fused kernels do
the work over the rows: a block reduces the two-pass standard deviation, and an elementwise kernel writes ``clip((x - median) / spread,
-5, 5)`` in one pass.

``{REAL}`` is the value type (``real`` argument, default double); the accumulators and the scale are ``{ACC}``, double (Intentional
double: the scale of a near-constant column is compared with ``SPREAD_FLOOR = 1e-12``, which needs double resolution). Block sizes come from
``threads_for``. Returns a device array, or ``None`` without CUDA.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._target_encoding_order_stats_twin_gpu import keys_of, key_to_double, select_keys
from ._twin_launch import threads_for
from ._unary_credit_stats import SPREAD_FLOOR
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void robust_std_{REAL}(const {REAL}* __restrict__ x, const long long n, {ACC}* __restrict__ st)
{
    extern __shared__ {ACC} sh[];
    const int T = blockDim.x, tid = threadIdx.x;
    {ACC} s = 0;
    for (long long r = tid; r < n; r += T) s += ({ACC})x[r];
    sh[tid] = s;
    __syncthreads();
    for (int k = T / 2; k > 0; k >>= 1) { if (tid < k) sh[tid] += sh[tid + k]; __syncthreads(); }
    const {ACC} mu = sh[0] / ({ACC})n;
    __syncthreads();
    {ACC} q = 0;
    for (long long r = tid; r < n; r += T) { const {ACC} d = ({ACC})x[r] - mu; q += d * d; }
    sh[tid] = q;
    __syncthreads();
    for (int k = T / 2; k > 0; k >>= 1) { if (tid < k) sh[tid] += sh[tid + k]; __syncthreads(); }
    if (tid == 0) st[0] = sqrt(sh[0] / ({ACC})n);
}

extern "C" __global__ void robust_apply_{REAL}(const {REAL}* __restrict__ x, const long long n, const {ACC}* __restrict__ st, {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    const {ACC} v = (({ACC})x[idx] - st[0]) / st[1];
    out[idx] = ({REAL})fmin(({ACC})5, fmax(({ACC})-5, v));
}
"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _cupy() -> Any:
    """Return the cupy module when a CUDA device is visible, else None."""
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
        return cp
    except Exception as exc:
        logger.debug("_cupy: %s: %s; the host path serves", type(exc).__name__, exc)
        return None


def _module(cp: Any, real: str) -> Any:
    """Compile the fused source once per value type and cache the RawModule in _MODULES."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            src = _SRC.replace("{REAL}", real).replace("{ACC}", "double")
            _MODULES[real] = cp.RawModule(code=src, options=("--std=c++14",))
        return _MODULES[real]


def _block(kernel: Any, work: int) -> int:
    """Block size for a launch over ``work`` items: the occupancy size from ``threads_for``, clamped to 32..1024 and rounded down to a power of two."""
    t = max(32, int(threads_for(kernel, max(1, int(work)))))
    return min(1024, 1 << (t.bit_length() - 1))


def _order_value(cp: Any, keys: Any, n: int, q: float, real: str) -> float:
    """Linear-method quantile ``q`` of the column, from the selected order statistics of its two neighbouring ranks."""
    h = (n - 1) * q
    lo = int(np.floor(h))
    hi = min(lo + 1, n - 1)
    kl, kh = select_keys(cp, keys, n, [lo, hi], real)
    vl, vh = key_to_double(kl), key_to_double(kh)
    return vl + (h - lo) * (vh - vl)


def robust_scaled_dev(x: Any, real: str = "double") -> Optional[Any]:
    """Device twin of ``robust_scaled(x)``: the robustly scaled column as a device array, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    # Intentional float64: the column is read as double, matching the host's float64 regression of the credit test
    x_d = cp.ascontiguousarray(cp.asarray(x, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    n = int(x_d.size)
    _, keys = keys_of(cp, x_d, real)
    med = _order_value(cp, keys, n, 0.5, real)
    q75 = _order_value(cp, keys, n, 0.75, real)
    q25 = _order_value(cp, keys, n, 0.25, real)
    std_k = _module(cp, real).get_function(f"robust_std_{real}")
    T = _block(std_k, n)
    # Intentional float64: the standard deviation and the scale are kept in double precision
    st = cp.zeros(2, dtype=cp.float64)
    std_k((1,), (T,), (x_d, cp.int64(n), st), shared_mem=8 * T)
    std = float(cp.asnumpy(st)[0])
    spread = (q75 - q25) / 1.349
    scale = spread if spread > SPREAD_FLOOR else max(std, SPREAD_FLOOR)
    st[0] = med
    st[1] = scale
    out = cp.empty(n, dtype=x_d.dtype)
    app = _module(cp, real).get_function(f"robust_apply_{real}")
    t = _block(app, n)
    app(((n + t - 1) // t,), (t,), (x_d, cp.int64(n), st, out))
    return out


__all__ = ["robust_scaled_dev"]
