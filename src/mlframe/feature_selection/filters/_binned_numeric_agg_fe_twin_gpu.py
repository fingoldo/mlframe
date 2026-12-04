"""GPU twin of ``_binned_numeric_agg_fe.centered_moments``: two-pass mean and centred sums of squares, cubes and fourth powers over one column, one fused block (or, from ``_MULTI_BLOCK_MIN_ROWS`` rows, a grid-stride launch per pass with the partials summed in block order).

Type-generic source: ``{REAL}`` is the value type and ``{ACC}`` the accumulator; both are double here because the host statistic is compared at
double precision. Block size comes from ``threads_for``.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.
"""

from __future__ import annotations

from typing import Any

from ._twin_launch import threads_for
import threading
import logging

logger = logging.getLogger(__name__)

_MAX_BLOCKS = 256
_MULTI_BLOCK_MIN_ROWS = 1 << 16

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

extern "C" __global__ void centered_moments(const {REAL}* v, const long long n, {ACC}* out)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} s = 0.0;
    for (long long i = tid; i < n; i += bd) s += ({ACC})v[i];
    s = blk_sum(s, red);
    const {ACC} mean = s / ({ACC})n;
    {ACC} s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (long long i = tid; i < n; i += bd) {
        const {ACC} d = ({ACC})v[i] - mean;
        const {ACC} d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    s2 = blk_sum(s2, red);
    s3 = blk_sum(s3, red);
    s4 = blk_sum(s4, red);
    if (tid == 0) { out[0] = mean; out[1] = s2; out[2] = s3; out[3] = s4; }
}

// the multi-block form: a grid-stride launch per pass, one partial per block, summed in block order on the host (deterministic, no floating-point atomics)
extern "C" __global__ void centered_sum_blocks(const {REAL}* v, const long long n, {ACC}* part)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} s = 0.0;
    for (long long i = (long long)blockIdx.x * bd + tid; i < n; i += (long long)gridDim.x * bd) s += ({ACC})v[i];
    s = blk_sum(s, red);
    if (tid == 0) part[blockIdx.x] = s;
}

extern "C" __global__ void centered_moments_blocks(const {REAL}* v, const long long n, const {ACC} mean, {ACC}* part)
{
    extern __shared__ {ACC} red[];
    const int tid = threadIdx.x;
    const int bd = blockDim.x;
    {ACC} s2 = 0.0, s3 = 0.0, s4 = 0.0;
    for (long long i = (long long)blockIdx.x * bd + tid; i < n; i += (long long)gridDim.x * bd) {
        const {ACC} d = ({ACC})v[i] - mean;
        const {ACC} d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    s2 = blk_sum(s2, red);
    s3 = blk_sum(s3, red);
    s4 = blk_sum(s4, red);
    if (tid == 0) { part[3 * blockIdx.x] = s2; part[3 * blockIdx.x + 1] = s3; part[3 * blockIdx.x + 2] = s4; }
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


def centered_moments_dev(vf):
    """Device form of ``centered_moments``: return ``(mean, m2, m3, m4)`` of the 1-D column ``vf`` as floats, or None for empty input or without CUDA."""
    try:
        import cupy as cp
    except ImportError:
        return None
    if not _cuda(cp):
        return None
    dv = cp.ascontiguousarray(cp.asarray(vf, dtype=cp.float64))  # Intentional float64: the twin's statistic is compared with the host at double precision
    n = int(dv.shape[0])
    if n == 0:
        return None
    if n >= _MULTI_BLOCK_MIN_ROWS:
        return _centered_moments_blocks(cp, dv, n)
    out = cp.zeros(4, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    kernel = _kernel(cp, "centered_moments")
    threads = threads_for(kernel, n)
    kernel((1,), (threads,), (dv, cp.int64(n), out), shared_mem=threads * 8)
    o = out.get()
    return float(o[0]), float(o[1]), float(o[2]), float(o[3])


def _centered_moments_blocks(cp: Any, dv: Any, n: int) -> tuple:
    """The two passes as grid-stride launches over ``_MAX_BLOCKS`` blocks at most; the per-block partials are summed in block order on the host."""
    k_sum = _kernel(cp, "centered_sum_blocks")
    k_mom = _kernel(cp, "centered_moments_blocks")
    threads = threads_for(k_sum, n)
    blocks = int(max(1, min(_MAX_BLOCKS, (n + 4 * threads - 1) // (4 * threads))))
    part1 = cp.zeros(blocks, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    k_sum((blocks,), (threads,), (dv, cp.int64(n), part1), shared_mem=threads * 8)
    mean = float(part1.get().sum()) / n
    part2 = cp.zeros(3 * blocks, dtype=cp.float64)  # Intentional float64: the twin's statistic is compared with the host at double precision
    k_mom((blocks,), (threads,), (dv, cp.int64(n), cp.float64(mean), part2), shared_mem=threads * 8)  # Intentional float64: the mean is passed as the accumulator type
    s2, s3, s4 = (float(x) for x in part2.get().reshape(blocks, 3).sum(axis=0))
    return mean, s2, s3, s4


__all__ = ["centered_moments_dev"]
