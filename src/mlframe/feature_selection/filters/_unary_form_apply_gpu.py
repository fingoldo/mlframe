"""GPU twin of ``_unary_credit_stats.apply_form``: every unary form of a column in one fused launch.

``apply_form`` evaluates one form on the host and replaces its non-finite outputs by the form's ``fill``. The twin evaluates the whole list of
forms on the device in one kernel: each thread writes one ``(form, row)`` cell of the ``(K, n)`` output from registers, with the family code
and the fitted parameters (median, scale, fill) read per form. The ``rankgauss`` form is an interpolation of its stored table: its knots and
values are padded to one ``(K, L)`` pair, and the kernel finds the segment by a binary search, with the end values outside the table as
``np.interp`` gives them. NaN follows numpy: ``np.maximum`` propagates a NaN, so the clamps below test for it explicitly (``fmax`` in CUDA
would drop it).

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar; the parity test checks
every family against the host function on both REAL types.
"""

from __future__ import annotations

from typing import Any, Sequence

from pyutilz.performance.gpu_hw_launch import block_size_for

import numpy as np
import threading

#: Family codes of the kernel (``rankgauss`` is code 11: an interpolation of the form's table).
FAMILY_CODE = {"log": 0, "sqrt": 1, "recip": 2, "sq0": 3, "sq": 4, "abs": 5, "tanh": 6, "cbrt": 7, "asinh": 8, "sin": 9, "cos": 10, "rankgauss": 11}

# literal-set-ok: numbers quoted in this kernel's source: its own measurement note, or a hash constant that must equal the host's
_SRC = r"""
extern "C" __global__ void unary_forms_{REAL}(
        const {REAL}* __restrict__ x, const long long n, const long long K, const long long L,
        const int* __restrict__ family, const {REAL}* __restrict__ median, const {REAL}* __restrict__ scale, const {REAL}* __restrict__ fill,
        const {REAL}* __restrict__ knots, const {REAL}* __restrict__ values, const int* __restrict__ knot_count,
        {REAL}* __restrict__ out)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n * K) return;
    const long long k = idx / n;
    const long long r = idx - k * n;
    const {REAL} v = x[r];
    const {REAL} med = median[k];
    const {REAL} sc = scale[k];
    const int fam = family[k];
    {REAL} o;
    const {REAL} nan_v = nan("");
    if (isnan(v)) {
        o = nan_v;
    } else {
        switch (fam) {
            case 0: o = log(v > {REAL}(1e-12) ? v : {REAL}(1e-12)); break;                           /* log */
            case 1: o = sqrt(v > {REAL}(0.0) ? v : {REAL}(0.0)); break;                              /* sqrt */
            case 2: o = {REAL}(1.0) / (v > {REAL}(1e-12) ? v : {REAL}(1e-12)); break;                /* recip */
            case 3: o = v * v; break;                                                                /* sq0 */
            case 4: o = (v - med) * (v - med); break;                                                /* sq */
            case 5: o = fabs(v - med); break;                                                        /* abs */
            case 6: o = tanh((v - med) / sc); break;                                                 /* tanh */
            case 7: o = cbrt(v); break;                                                              /* cbrt */
            case 8: o = asinh((v - med) / sc); break;                                                /* asinh */
            case 9: o = sin(v); break;                                                               /* sin */
            case 10: o = cos(v); break;                                                              /* cos */
            default: {                                                                               /* rankgauss: np.interp on the form's table */
                const {REAL}* kx = knots + k * L;
                const {REAL}* ky = values + k * L;
                const int m = knot_count[k];
                if (v <= kx[0]) {
                    o = ky[0];
                } else if (v >= kx[m - 1]) {
                    o = ky[m - 1];
                } else {
                    int lo = 0, hi = m - 1;                                                          /* kx[lo] <= v < kx[hi] */
                    while (hi - lo > 1) {
                        const int mid = (lo + hi) >> 1;
                        if (kx[mid] <= v) lo = mid; else hi = mid;
                    }
                    const {REAL} w = (v - kx[lo]) / (kx[lo + 1] - kx[lo]);
                    o = ky[lo] + w * (ky[lo + 1] - ky[lo]);
                }
                break;
            }
        }
    }
    out[idx] = (isfinite(o)) ? o : fill[k];
}
"""

_MODULES_BY_REAL: dict = {}
_CACHE_LOCK = threading.RLock()


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    with _CACHE_LOCK:
        if real not in _MODULES_BY_REAL:
            src = _SRC.replace("{REAL}", real)
            _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"unary_forms_{real}")
        return _MODULES_BY_REAL[real]


def apply_forms_dev(x: Any, forms: Sequence[Any], real: str = "double") -> Any:
    """``(K, n)`` device array: the transformed column for every form of ``forms`` (``UnaryForm``s with a fitted ``fill``), each row equal to ``apply_form(form, x)``.

    A form whose ``fill`` is not finite (a legacy recipe) is refused: the caller keeps the host path for it, as ``apply_form`` does for the median fallback."""
    import cupy as cp

    # Intentional float64: the form values feed the regression designs of the credit test; the ``float`` module serves the float32 criterion
    dtype = cp.float64 if real == "double" else cp.float32
    x_d = cp.ascontiguousarray(cp.asarray(x, dtype=dtype).ravel())
    n = int(x_d.shape[0])
    K = len(forms)
    out = cp.empty((K, n), dtype=dtype)
    if K == 0:
        return out
    if any(not np.isfinite(float(f.fill)) for f in forms):
        raise ValueError("a form without a finite fill is evaluated on the host (legacy median fallback)")
    if any(f.name not in FAMILY_CODE for f in forms):
        raise ValueError("a form outside the kernel families is evaluated on the host")
    fam = np.array([FAMILY_CODE[f.name] for f in forms], dtype=np.int32)
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    med = np.array([float(f.median) for f in forms], dtype=np.float64)
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    sc = np.array([float(f.scale) for f in forms], dtype=np.float64)
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    fill = np.array([float(f.fill) for f in forms], dtype=np.float64)
    # the rankgauss tables, padded to one (K, L) pair: knots past a form's count are never read (the search stops at its own count)
    counts = np.array([len(f.grid_values) if f.name == "rankgauss" else 1 for f in forms], dtype=np.int32)
    L = max(1, int(counts.max()))
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    knots = np.zeros((K, L), dtype=np.float64)
    # Intentional float64: the credit regression and its fold statistics are kept in double precision
    values = np.zeros((K, L), dtype=np.float64)
    for k, f in enumerate(forms):
        if f.name == "rankgauss":
            # Intentional float64: the credit regression and its fold statistics are kept in double precision
            knots[k, : counts[k]] = np.asarray(f.grid_values, dtype=np.float64)
            # Intentional float64: the credit regression and its fold statistics are kept in double precision
            values[k, : counts[k]] = np.asarray(f.grid_scores, dtype=np.float64)
    total = K * n
    kern = _kernel(cp, real)
    threads = block_size_for(kern, work_items=total)  # from the device (registers and shared memory of this kernel), not a literal
    grid = ((total + threads - 1) // threads,)
    kern(
        grid,
        (threads,),
        (
            x_d,
            cp.int64(n),
            cp.int64(K),
            cp.int64(L),
            cp.asarray(fam),
            cp.asarray(med.astype(dtype)),
            cp.asarray(sc.astype(dtype)),
            cp.asarray(fill.astype(dtype)),
            cp.asarray(knots.astype(dtype)),
            cp.asarray(values.astype(dtype)),
            cp.asarray(counts),
            out,
        ),
    )
    return out


__all__ = ["apply_forms_dev", "FAMILY_CODE"]
