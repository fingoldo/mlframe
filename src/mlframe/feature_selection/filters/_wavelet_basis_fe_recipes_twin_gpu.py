"""GPU twin of ``_wavelet_basis_fe_recipes._heldout_r2``: the squared Pearson correlation of a leg with the target on the ``%3`` held-out stride.

One fused block walks the held-out rows (``idx % 3 == 0``, that is ``m = ceil(n / 3)`` rows) by grid-stride loops: a first pass reduces the
two means, a second pass reduces the centred products and squares in the same kernel, and thread 0 writes the squared correlation, or 0.0
for the host's degenerate cases (fewer than 10 rows, a standard deviation below 1e-12).

``{REAL}`` is the value type (``real`` argument, default float64). The accumulators are ``{ACC}`` (Intentional float64: the centred sums of
squares are formed in double precision, as the host's two-pass correlation does). Block size from ``threads_for``. Returns a Python float,
or ``None`` without CUDA.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
extern "C" __global__ void heldout_r2_{REAL}(const {REAL}* __restrict__ v, const {REAL}* __restrict__ y, const long long n, {ACC}* __restrict__ out)
{
    extern __shared__ {ACC} sh[];
    const int T = blockDim.x, tid = threadIdx.x;
    const long long m = (n + 2) / 3;
    {ACC} sa = 0, sb = 0;
    for (long long k = tid; k < m; k += T) { sa += ({ACC})v[3 * k]; sb += ({ACC})y[3 * k]; }
    sh[tid] = sa;
    sh[T + tid] = sb;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) {
        if (tid < st) { sh[tid] += sh[tid + st]; sh[T + tid] += sh[T + tid + st]; }
        __syncthreads();
    }
    const {ACC} ma = sh[0] / ({ACC})m, mb = sh[T] / ({ACC})m;
    __syncthreads();
    {ACC} saa = 0, sbb = 0, sab = 0;
    for (long long k = tid; k < m; k += T) {
        const {ACC} da = ({ACC})v[3 * k] - ma, db = ({ACC})y[3 * k] - mb;
        saa += da * da;
        sbb += db * db;
        sab += da * db;
    }
    sh[tid] = saa;
    sh[T + tid] = sbb;
    sh[2 * T + tid] = sab;
    __syncthreads();
    for (int st = T / 2; st > 0; st >>= 1) {
        if (tid < st) {
            sh[tid] += sh[tid + st];
            sh[T + tid] += sh[T + tid + st];
            sh[2 * T + tid] += sh[2 * T + tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const {ACC} sxx = sh[0], syy = sh[T], sxy = sh[2 * T];
        const {ACC} sda = sqrt(sxx / ({ACC})m), sdb = sqrt(syy / ({ACC})m);
        out[0] = ({ACC})m;
        out[1] = 0;
        if (m >= 10 && sda >= ({ACC})1e-12 && sdb >= ({ACC})1e-12) {
            const {ACC} r = sxy / sqrt(sxx * syy);
            out[1] = r * r;
        }
    }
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


def heldout_r2_dev(v: Any, y: Any, real: str = "double") -> Optional[float]:
    """Device twin of ``_heldout_r2(v, y)``: the held-out squared correlation as a Python float, or ``None`` without CUDA."""
    cp = _cupy()
    if cp is None:
        return None
    # Intentional float64: the value type is float64 by default, matching the host's double reductions
    vv = cp.ascontiguousarray(cp.asarray(v, dtype=cp.float64 if real == "double" else cp.float32).ravel())
    yy = cp.ascontiguousarray(cp.asarray(y, dtype=cp.float64 if real == "double" else cp.float32).ravel())  # Intentional float64: the twin's statistic is compared with the host at double precision
    n = int(vv.size)
    if n != int(yy.size):
        raise ValueError("v and y must have the same length")
    kern = _module(cp, real).get_function(f"heldout_r2_{real}")
    m = (n + 2) // 3
    t = max(32, int(threads_for(kern, max(1, m))))
    T = min(1024, 1 << (t.bit_length() - 1))
    # Intentional float64: the output pair is read back in double precision
    out = cp.zeros(2, dtype=cp.float64)
    kern((1,), (T,), (vv, yy, cp.int64(n), out), shared_mem=24 * T)
    res = cp.asnumpy(out)
    if int(res[0]) < 10:
        return 0.0
    return float(res[1])


__all__ = ["heldout_r2_dev"]
