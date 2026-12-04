"""GPU twin of ``_fe_usability_signal.abs_pearson``: ``|Pearson corr|`` of ``y`` and ``v`` over the jointly finite rows, in one block (or, from ``_MULTI_BLOCK_MIN_ROWS`` rows, a grid-stride launch per pass with the partials combined in block order).

The kernel makes two passes over the rows, both in ``{REAL}``: the finite count and the sums give the means, then the mean-centred cross and
squared sums give the correlation. Each block reduction is a sequential sum by thread 0 over the block's partials, so any block size works.
Returns 0 for fewer than two valid rows or a constant side. Returns ``None`` without CUDA.

Type-generic source: ``{REAL}`` is the accumulator and the input type, one compiled module per type.

Device memory: one column per call (a column block of width one) with the vectors of the same length that the kernel needs, so the footprint is the row count of the call times a few words and does not depend on how many columns the caller scores; the caller's row block bounds it.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._twin_launch import threads_for
import threading

_SRC = r"""
__device__ {REAL} block_sum({REAL} x, {REAL}* sh)
{
    const int t = threadIdx.x;
    sh[t] = x;
    __syncthreads();
    if (t == 0) {
        {REAL} s = ({REAL})0;
        for (int k = 0; k < (int)blockDim.x; ++k) s += sh[k];
        sh[0] = s;
    }
    __syncthreads();
    const {REAL} r = sh[0];
    __syncthreads();
    return r;
}

extern "C" __global__ void abs_pearson_{REAL}(const {REAL}* __restrict__ y, const {REAL}* __restrict__ v, const long long n, {REAL}* __restrict__ out)
{
    extern __shared__ unsigned char smem[];
    {REAL}* sh = ({REAL}*)smem;
    const int t = threadIdx.x, bd = blockDim.x;
    {REAL} c = 0, sy = 0, sv = 0;
    for (long long i = t; i < n; i += bd) {
        const {REAL} a = y[i], b = v[i];
        if (isfinite(a) && isfinite(b)) { c += 1; sy += a; sv += b; }
    }
    c = block_sum(c, sh);
    sy = block_sum(sy, sh);
    sv = block_sum(sv, sh);
    const {REAL} my = sy / c, mv = sv / c;
    {REAL} sxx = 0, syy = 0, sxy = 0;
    for (long long i = t; i < n; i += bd) {
        const {REAL} a = y[i], b = v[i];
        if (isfinite(a) && isfinite(b)) {
            const {REAL} da = a - my, db = b - mv;
            sxx += da * da;
            syy += db * db;
            sxy += da * db;
        }
    }
    sxx = block_sum(sxx, sh);
    syy = block_sum(syy, sh);
    sxy = block_sum(sxy, sh);
    if (t == 0) {
        {REAL} r = 0;
        if (c >= 2 && sxx > 0 && syy > 0) r = fabs(sxy / sqrt(sxx * syy));
        out[0] = r;
    }
}

// the multi-block form: a grid-stride launch per pass, one partial triple per block, combined in block order on the host (deterministic, no floating-point atomics)
extern "C" __global__ void abs_pearson_sums_{REAL}(const {REAL}* __restrict__ y, const {REAL}* __restrict__ v, const long long n, {REAL}* __restrict__ part)
{
    extern __shared__ unsigned char smem[];
    {REAL}* sh = ({REAL}*)smem;
    const int t = threadIdx.x, bd = blockDim.x;
    {REAL} c = 0, sy = 0, sv = 0;
    for (long long i = (long long)blockIdx.x * bd + t; i < n; i += (long long)gridDim.x * bd) {
        const {REAL} a = y[i], b = v[i];
        if (isfinite(a) && isfinite(b)) { c += 1; sy += a; sv += b; }
    }
    c = block_sum(c, sh);
    sy = block_sum(sy, sh);
    sv = block_sum(sv, sh);
    if (t == 0) { part[3 * blockIdx.x] = c; part[3 * blockIdx.x + 1] = sy; part[3 * blockIdx.x + 2] = sv; }
}

extern "C" __global__ void abs_pearson_cross_{REAL}(const {REAL}* __restrict__ y, const {REAL}* __restrict__ v, const long long n, const {REAL} my, const {REAL} mv,
        {REAL}* __restrict__ part)
{
    extern __shared__ unsigned char smem[];
    {REAL}* sh = ({REAL}*)smem;
    const int t = threadIdx.x, bd = blockDim.x;
    {REAL} sxx = 0, syy = 0, sxy = 0;
    for (long long i = (long long)blockIdx.x * bd + t; i < n; i += (long long)gridDim.x * bd) {
        const {REAL} a = y[i], b = v[i];
        if (isfinite(a) && isfinite(b)) {
            const {REAL} da = a - my, db = b - mv;
            sxx += da * da;
            syy += db * db;
            sxy += da * db;
        }
    }
    sxx = block_sum(sxx, sh);
    syy = block_sum(syy, sh);
    sxy = block_sum(sxy, sh);
    if (t == 0) { part[3 * blockIdx.x] = sxx; part[3 * blockIdx.x + 1] = syy; part[3 * blockIdx.x + 2] = sxy; }
}
"""

_MODULES_BY_REAL: dict = {}
_MODULES: dict = {}
_CACHE_LOCK = threading.RLock()
_MAX_BLOCKS = 256
_MULTI_BLOCK_MIN_ROWS = 1 << 16


def _kernel(cp: Any, real: str, name: str = "abs_pearson") -> Any:
    """The correlation kernel ``name`` (``abs_pearson`` one block, ``abs_pearson_sums`` / ``abs_pearson_cross`` the multi-block passes) compiled for ``real`` (``"double"`` or ``"float"``)."""
    with _CACHE_LOCK:
        if real not in _MODULES:
            _MODULES[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
        key = (real, name)
        if key not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[key] = _MODULES[real].get_function(f"{name}_{real}")
        return _MODULES_BY_REAL[key]


def _abs_pearson_blocks(cp: Any, a: Any, b: Any, n: int, real: str, dt: Any) -> float:
    """The two passes as grid-stride launches over ``_MAX_BLOCKS`` blocks at most; the per-block partials are combined in block order on the host in double precision."""
    k_sum, k_cross = _kernel(cp, real, "abs_pearson_sums"), _kernel(cp, real, "abs_pearson_cross")
    bd = threads_for(k_sum, n)
    blocks = int(max(1, min(_MAX_BLOCKS, (n + 4 * bd - 1) // (4 * bd))))
    shared = bd * np.dtype(dt).itemsize
    p1 = cp.zeros(3 * blocks, dtype=dt)
    k_sum((blocks,), (bd,), (a, b, cp.int64(n), p1), shared_mem=shared)
    c, sy, sv = (float(x) for x in p1.get().astype(np.float64).reshape(blocks, 3).sum(axis=0))  # Intentional float64: the partials are combined in double precision
    if c < 2:
        return 0.0
    my, mv = sy / c, sv / c
    p2 = cp.zeros(3 * blocks, dtype=dt)
    k_cross((blocks,), (bd,), (a, b, cp.int64(n), dt(my), dt(mv), p2), shared_mem=shared)
    sxx, syy, sxy = (float(x) for x in p2.get().astype(np.float64).reshape(blocks, 3).sum(axis=0))  # Intentional float64: the partials are combined in double precision
    if sxx > 0 and syy > 0:
        r = abs(sxy / float(np.sqrt(sxx * syy)))
        return r if np.isfinite(r) else 0.0
    return 0.0


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def abs_pearson_dev(y: Any, v: Any, real: str = "double") -> "Optional[float]":
    """Device twin of ``abs_pearson(y, v)``: ``|Pearson corr|`` as a float over the jointly finite rows, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    dt = cp.float64 if real == "double" else cp.float32  # Intentional float64: the twin's statistic is compared with the host at double precision
    a = cp.ascontiguousarray(cp.asarray(y, dtype=dt).ravel())
    b = cp.ascontiguousarray(cp.asarray(v, dtype=dt).ravel())
    n = int(a.shape[0])
    if int(b.shape[0]) != n:
        raise ValueError("abs_pearson_dev: y and v must have the same length")
    out = cp.zeros(1, dtype=dt)
    if n == 0:
        return 0.0
    if n >= _MULTI_BLOCK_MIN_ROWS:
        return _abs_pearson_blocks(cp, a, b, n, real, dt)
    kern = _kernel(cp, real)
    bd = threads_for(kern, n)
    kern((1,), (bd,), (a, b, cp.int64(n), out), shared_mem=bd * np.dtype(dt).itemsize)
    return float(out.get()[0])


__all__ = ["abs_pearson_dev"]
