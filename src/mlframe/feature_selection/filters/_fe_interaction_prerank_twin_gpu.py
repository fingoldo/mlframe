"""GPU twin of ``_fe_interaction_prerank._abs_col_corr``: ``|Pearson corr|`` between every column of ``M`` (n, p) and the vector ``v`` (n,).

One thread per column. Each thread takes the means of its column and of ``v``, then the centred cross and squared sums, all in ``{REAL}``.
A constant column scores 0, and a NaN or infinite correlation is replaced by 0, as the host does. Returns ``None`` without CUDA.

Type-generic source: ``{REAL}`` is the accumulator and the input type, one compiled module per type.
"""

from __future__ import annotations

from typing import Any, Optional

from ._twin_launch import threads_for

_SRC = r"""
extern "C" __global__ void abs_col_corr_{REAL}(const {REAL}* __restrict__ M, const {REAL}* __restrict__ v, const long long n, const int p, {REAL}* __restrict__ out)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= p) return;
    {REAL} sv = 0, sm = 0;
    for (long long r = 0; r < n; ++r) { sv += v[r]; sm += M[r * p + j]; }
    const {REAL} mv = sv / ({REAL})n, mm = sm / ({REAL})n;
    {REAL} num = 0, mcc = 0, vcc = 0;
    for (long long r = 0; r < n; ++r) {
        const {REAL} a = M[r * p + j] - mm, b = v[r] - mv;
        num += a * b;
        mcc += a * a;
        vcc += b * b;
    }
    const {REAL} den = sqrt(mcc * vcc);
    {REAL} rr = (den > 0) ? num / den : ({REAL})0;
    if (!isfinite(rr)) rr = 0;
    out[j] = fabs(rr);
}
"""

_MODULES_BY_REAL: dict = {}


def _kernel(cp: Any, real: str) -> Any:
    """The per-column correlation kernel compiled for ``real`` (``"double"`` or ``"float"``)."""
    if real not in _MODULES_BY_REAL:
        mod = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",))
        _MODULES_BY_REAL[real] = mod.get_function(f"abs_col_corr_{real}")
    return _MODULES_BY_REAL[real]


def _cuda_available() -> bool:
    """True when cupy imports and the process sees at least one CUDA device."""
    try:
        import cupy as cp

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


def abs_col_corr_dev(M: Any, v: Any, real: str = "double") -> "Optional[Any]":
    """Device twin of ``_abs_col_corr(M, v)``: a device vector of length p with ``|corr|`` of each column of ``M`` against ``v``, or ``None`` without CUDA."""
    if not _cuda_available():
        return None
    import cupy as cp

    dt = cp.float64 if real == "double" else cp.float32
    A = cp.ascontiguousarray(cp.asarray(M, dtype=dt))
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    n, p = int(A.shape[0]), int(A.shape[1])
    b = cp.ascontiguousarray(cp.asarray(v, dtype=dt).ravel())
    if int(b.shape[0]) != n:
        raise ValueError("abs_col_corr_dev: M and v must have the same number of rows")
    out = cp.zeros(p, dtype=dt)
    if p == 0 or n == 0:
        return out
    kern = _kernel(cp, real)
    bd = threads_for(kern, p)
    kern(((p + bd - 1) // bd,), (bd,), (A, b, cp.int64(n), cp.int32(p), out))
    return out


__all__ = ["abs_col_corr_dev"]
