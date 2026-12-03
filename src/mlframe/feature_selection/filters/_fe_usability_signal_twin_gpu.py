"""GPU twin of ``_fe_usability_signal.abs_pearson``: ``|Pearson corr|`` of ``y`` and ``v`` over the jointly finite rows, in one block.

The kernel makes two passes over the rows, both in ``{REAL}``: the finite count and the sums give the means, then the mean-centred cross and
squared sums give the correlation. Each block reduction is a sequential sum by thread 0 over the block's partials, so any block size works.
Returns 0 for fewer than two valid rows or a constant side. Returns ``None`` without CUDA.

Type-generic source: ``{REAL}`` is the accumulator and the input type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._twin_launch import threads_for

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
"""

_MODULES_BY_REAL: dict = {}


def _kernel(cp: Any, real: str) -> Any:
    """The one-block correlation kernel compiled for ``real`` (``"double"`` or ``"float"``)."""
    if real not in _MODULES_BY_REAL:
        mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
        _MODULES_BY_REAL[real] = mod.get_function(f"abs_pearson_{real}")
    return _MODULES_BY_REAL[real]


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

    dt = cp.float64 if real == "double" else cp.float32
    a = cp.ascontiguousarray(cp.asarray(y, dtype=dt).ravel())
    b = cp.ascontiguousarray(cp.asarray(v, dtype=dt).ravel())
    n = int(a.shape[0])
    if int(b.shape[0]) != n:
        raise ValueError("abs_pearson_dev: y and v must have the same length")
    out = cp.zeros(1, dtype=dt)
    if n == 0:
        return 0.0
    kern = _kernel(cp, real)
    bd = threads_for(kern, n)
    kern((1,), (bd,), (a, b, cp.int64(n), out), shared_mem=bd * np.dtype(dt).itemsize)
    return float(out.get()[0])


__all__ = ["abs_pearson_dev"]
