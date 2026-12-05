"""GPU twin of ``_cluster_aggregate.apply_method_nonlinear``: row reducer for the non-linear cluster aggregators: row median, signed max-abs, signed l2 sum; one thread per row.

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``.
"""

from __future__ import annotations

from typing import Any

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_SRC = r"""
__device__ {ACC} blk_sum({ACC} v, {ACC}* red)
{
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    red[tid] = v;
    __syncthreads();
    int p = 1;
    while (p * 2 <= bd) p *= 2;
    if (tid + p < bd) red[tid] += red[tid + p];
    __syncthreads();
    for (int st = p / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const {ACC} r = red[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void apply_nonlinear(const {REAL}* Z, const long long n, const int K, const int method, {REAL}* scratch, {REAL}* out)
{
// coalescing-ok: one thread per row of a row-major matrix built for this call; a copy made for one call costs more than the strided read (twin_wiring_candidates.md, strided-read table); a shared column-major copy is read by joint_counts_cm
    for (long long r = (long long)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += (long long)gridDim.x * blockDim.x) {
        const {REAL}* row = Z + r * (long long)K;
        if (method == 0) {
            {REAL}* s = scratch + r * (long long)K;
            for (int j = 0; j < K; ++j) s[j] = row[j];
            for (int j = 1; j < K; ++j) {
                const {REAL} key = s[j];
                int t = j - 1;
                while (t >= 0 && s[t] > key) { s[t + 1] = s[t]; --t; }
                s[t + 1] = key;
            }
            out[r] = (K % 2 == 1) ? s[K / 2] : ({REAL})0.5 * (s[K / 2 - 1] + s[K / 2]);
        } else if (method == 1) {
            int idx = 0;
            {REAL} best = -1.0;
            for (int j = 0; j < K; ++j) {
                const {REAL} a = fabs(row[j]);
                if (a > best) { best = a; idx = j; }
            }
            const {REAL} sg = row[idx];
            const {REAL} sign = sg < ({REAL})0 ? ({REAL})-1 : ({REAL})1;
            out[r] = sign * best;
        } else {
            {REAL} s = 0.0;
            for (int j = 0; j < K; ++j) {
                const {REAL} v = row[j];
                const {REAL} sg = v > ({REAL})0 ? ({REAL})1 : (v < ({REAL})0 ? ({REAL})-1 : ({REAL})0);
                s += sg * v * v;
            }
            out[r] = s;
        }
    }
}

"""

_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, name: str) -> Any:
    """The fused kernel compiled once; ``{REAL}`` and ``{ACC}`` are double on every device."""
    with _CACHE_LOCK:
        if name not in _MODULES:
            code = _SRC.replace("{ACC}", "double").replace("{REAL}", "double")
            _MODULES[name] = cp.RawModule(code=code, options=("--std=c++14",)).get_function(name)
        return _MODULES[name]


def _cuda(cp: Any) -> bool:
    """Return True when the given cupy module reports at least one CUDA device; False on any error."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception as exc:
        logger.debug("_cuda: %s: %s; the host path serves", type(exc).__name__, exc)
        return False


def apply_method_nonlinear_dev(Z, method):
    """Device form of ``_apply_method_nonlinear``: reduce each row of ``Z`` with the chosen non-linear aggregator, giving a host double array of length ``n``.

    ``method`` is one of ``median``, ``median_z``, ``signed_max_abs`` or ``signed_l2_sum``; an unknown name raises ``ValueError``.
    Returns None when cupy or a CUDA device is unavailable.
    """
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    codes = {"median": 0, "median_z": 0, "signed_max_abs": 1, "signed_l2_sum": 2}
    if method not in codes:
        raise ValueError(f"unknown non-linear cluster-aggregate method {method!r}")
    dz = cp.ascontiguousarray(cp.asarray(Z, dtype=cp.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    n, K = int(dz.shape[0]), int(dz.shape[1])
    out = cp.zeros(n, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    if n == 0 or K == 0:
        return out.get()
    scratch = cp.zeros(n * K if codes[method] == 0 else 1, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp, "apply_nonlinear")
    threads = threads_for(kernel, n)
    kernel(((n + threads - 1) // threads,), (threads,), (dz, cp.int64(n), cp.int32(K), cp.int32(codes[method]), scratch, out))
    return out.get()


__all__ = ["apply_method_nonlinear_dev"]
