"""GPU twin of the binary transforms of ``_mi_greedy_fe.BINARY_TRANSFORMS``: every binary form of a column pair in one fused launch.

``binary_transforms_dev(a, b, names)`` returns the ``(K, n)`` matrix whose row ``k`` equals ``BINARY_TRANSFORMS[names[k]](a, b)``. Each thread writes one
``(form, row)`` cell from registers, with the form code read per row block. The forms are add, sub, mul, div (``a / (b + 1e-12 * sign(b))`` with
``sign(0) = 1``), max, min (NaN propagates, as ``np.maximum`` does, so the NaN is tested explicitly), abs_diff and ratio_log
(``log1p(|a|) - log1p(|b|)``).

``candidate_matrix_dev(src, ia, ib, code, real)`` is the whole pool in one launch: row ``k`` of the ``(K, n)`` result is the candidate ``code[k]`` of the resident source rows ``src[ia[k]]`` (and
``src[ib[k]]`` for a binary form), the unary forms of ``UNARY_TRANSFORMS`` and ``TRIG_BOUNDED_TRANSFORMS`` included, with NaN and infinities set to 0 as ``_materialise_candidate`` scrubs them. The candidates
of a greedy-CMI scan are made where the binner reads them, so their host build and upload (0.97 GB at 100000 x 1000) are gone.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type; the output has the input type.

Device memory: one operand pair per call (a column block of width two) and the (K, n) block of its K binary forms, K being the number of forms asked for in the call; the caller's row block bounds n.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from ._twin_launch import threads_for
import threading

#: Form codes of the kernel, one per ``BINARY_TRANSFORMS`` key.
FORM_CODE = {"add": 0, "sub": 1, "mul": 2, "div": 3, "max": 4, "min": 5, "abs_diff": 6, "ratio_log": 7}
#: Codes of the unary forms in ``candidate_matrix_dev`` (the binary forms keep ``FORM_CODE``).
UNARY_CODE = {"log_abs": 8, "sqrt_abs": 9, "square": 10, "cube": 11, "reciprocal_safe": 12, "tanh": 13, "expm1_clip": 14, "abs": 15, "sin": 16, "cos": 17}

_SRC = r"""
extern "C" __global__ void bin_transforms_{REAL}(const {REAL}* __restrict__ a, const {REAL}* __restrict__ b, const long long n, const long long K,
                                                 const int* __restrict__ code, {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n * K) return;
    const long long k = idx / n;
    const long long r = idx - k * n;
    const {REAL} av = a[r];
    const {REAL} bv = b[r];
    {REAL} o;
    switch (code[k]) {
        case 0: o = av + bv; break;
        case 1: o = av - bv; break;
        case 2: o = av * bv; break;
        case 3: {
            const {REAL} sg = (bv > {REAL}(0.0)) ? {REAL}(1.0) : ((bv < {REAL}(0.0)) ? {REAL}(-1.0) : {REAL}(1.0));
            o = av / (bv + {REAL}(1e-12) * sg);
            break;
        }
        case 4: o = (isnan(av) || isnan(bv)) ? av + bv : ((av > bv) ? av : bv); break;
        case 5: o = (isnan(av) || isnan(bv)) ? av + bv : ((av < bv) ? av : bv); break;
        case 6: o = fabs(av - bv); break;
        default: o = log1p(fabs(av)) - log1p(fabs(bv)); break;
    }
    out[idx] = o;
}
"""

_SRC_MATRIX = r"""
extern "C" __global__ void candidate_matrix_{REAL}(const {REAL}* __restrict__ S, const long long n, const long long K, const int* __restrict__ ia, const int* __restrict__ ib,
                                                   const int* __restrict__ code, {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n * K) return;
    const long long k = idx / n;
    const long long r = idx - k * n;
    const int c = code[k];
    const {REAL} av = S[(long long)ia[k] * n + r];
    {REAL} o;
    if (c < 8) {
        const {REAL} bv = S[(long long)ib[k] * n + r];
        switch (c) {
            case 0: o = av + bv; break;
            case 1: o = av - bv; break;
            case 2: o = av * bv; break;
            case 3: {
                const {REAL} sg = (bv > {REAL}(0.0)) ? {REAL}(1.0) : ((bv < {REAL}(0.0)) ? {REAL}(-1.0) : {REAL}(1.0));
                o = av / (bv + {REAL}(1e-12) * sg);
                break;
            }
            case 4: o = (isnan(av) || isnan(bv)) ? av + bv : ((av > bv) ? av : bv); break;
            case 5: o = (isnan(av) || isnan(bv)) ? av + bv : ((av < bv) ? av : bv); break;
            case 6: o = fabs(av - bv); break;
            default: o = log1p(fabs(av)) - log1p(fabs(bv)); break;
        }
    } else {
        switch (c) {
            case 8: o = log1p(fabs(av)); break;
            case 9: o = sqrt(fabs(av)); break;
            case 10: o = av * av; break;
            case 11: o = av * av * av; break;
            case 12: {
                const {REAL} sg = (av > {REAL}(0.0)) ? {REAL}(1.0) : ((av < {REAL}(0.0)) ? {REAL}(-1.0) : {REAL}(1.0));
                o = {REAL}(1.0) / (av + {REAL}(1e-12) * sg);
                break;
            }
            case 13: o = tanh(av); break;
            case 14: o = isnan(av) ? av : expm1((av < {REAL}(-20.0)) ? {REAL}(-20.0) : ((av > {REAL}(20.0)) ? {REAL}(20.0) : av)); break;
            case 15: o = fabs(av); break;
            case 16: o = sin(av); break;
            default: o = cos(av); break;
        }
    }
    out[idx] = isfinite(o) ? o : {REAL}(0.0);
}
"""

_MODULES_BY_REAL: dict = {}
_MATRIX_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            _MODULES_BY_REAL[real] = cp.RawModule(code=_SRC.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"bin_transforms_{real}")
        return _MODULES_BY_REAL[real]


def binary_transforms_dev(a: Any, b: Any, names: Sequence[str], real: str = "double") -> Any:
    """``(K, n)`` device array: row ``k`` equals ``BINARY_TRANSFORMS[names[k]](a, b)`` on the criterion dtype ``real``."""
    import cupy as cp

    # Intentional float64: the ``double`` module evaluates the forms in double precision, as the host does
    dtype = cp.float64 if real == "double" else cp.float32
    a_d = cp.ascontiguousarray(cp.asarray(a, dtype=dtype).ravel())
    b_d = cp.ascontiguousarray(cp.asarray(b, dtype=dtype).ravel())
    n = int(a_d.shape[0])
    if int(b_d.shape[0]) != n:
        raise ValueError("a and b must have the same length")
    K = len(names)
    out = cp.empty((K, n), dtype=dtype)
    if K == 0 or n == 0:
        return out
    unknown = [nm for nm in names if nm not in FORM_CODE]
    if unknown:
        raise ValueError(f"binary transforms outside the kernel forms: {unknown}")
    code = cp.asarray(np.array([FORM_CODE[nm] for nm in names], dtype=np.int32))
    total = K * n
    threads = threads_for(_kernel(cp, real), total)
    grid = ((total + threads - 1) // threads,)
    _kernel(cp, real)(grid, (threads,), (a_d, b_d, cp.int64(n), cp.int64(K), code, out))
    return out


def _matrix_kernel(cp: Any, real: str) -> Any:
    """The candidate-matrix kernel compiled for ``real``, one module per type."""
    with _CACHE_LOCK:
        if real not in _MATRIX_BY_REAL:
            _MATRIX_BY_REAL[real] = cp.RawModule(code=_SRC_MATRIX.replace("{REAL}", real), options=("--std=c++14",)).get_function(f"candidate_matrix_{real}")
        return _MATRIX_BY_REAL[real]


def candidate_matrix_dev(src: Any, ia: Any, ib: Any, code: Any, real: str = "float") -> Any:
    """``(K, n)`` device array of the candidates: row ``k`` is the form ``code[k]`` (``FORM_CODE`` / ``UNARY_CODE``) of the rows ``src[ia[k]]`` (and ``src[ib[k]]`` for a binary form, ``ib[k]`` unused otherwise).

    ``src`` is the ``(P, n)`` C-contiguous device matrix of the source columns in the criterion dtype ``real``; ``ia`` / ``ib`` / ``code`` are ``(K,)`` int32 host or device vectors.
    """
    import cupy as cp

    # Intentional float64: the ``double`` module evaluates the forms in double precision, as the host does
    dtype = cp.float64 if real == "double" else cp.float32
    n = int(src.shape[1])
    K = len(code)
    out = cp.empty((K, n), dtype=dtype)
    if K == 0 or n == 0:
        return out
    ia_d, ib_d, code_d = (cp.asarray(np.ascontiguousarray(v, dtype=np.int32)) if not hasattr(v, "device") else v for v in (ia, ib, code))
    total = K * n
    kernel = _matrix_kernel(cp, real)
    threads = threads_for(kernel, total)
    kernel(((total + threads - 1) // threads,), (threads,), (src, cp.int64(n), cp.int64(K), ia_d, ib_d, code_d, out))
    return out
