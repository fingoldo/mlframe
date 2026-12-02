"""GPU twin of ``_unary_credit_stats.apply_form``: every elementwise unary form of a column in one fused launch.

``apply_form`` evaluates one form on the host and replaces its non-finite outputs by the form's ``fill``. The twin evaluates a whole list of
forms on the device in one kernel: each thread writes one ``(form, row)`` cell of the ``(K, n)`` output from registers, with the family code
and the fitted parameters (median, scale, fill) read per form. NaN follows numpy: ``np.maximum`` propagates a NaN, so the clamps below test
for it explicitly (``fmax`` in CUDA would drop it). The ``rankgauss`` form is an interpolation of a stored table and runs through
``cupy.searchsorted`` instead.

Type-generic source: ``{REAL}`` is the value type, one compiled module per type. Selection equivalence is the bar; the parity test checks
every family against the host function on both REAL types.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

#: Family codes of the kernel (``rankgauss`` is not one of them: it is an interpolation, see the module docstring).
FAMILY_CODE = {"log": 0, "sqrt": 1, "recip": 2, "sq0": 3, "sq": 4, "abs": 5, "tanh": 6, "cbrt": 7, "asinh": 8, "sin": 9, "cos": 10}

_SRC = r"""
extern "C" __global__ void unary_forms_{REAL}(
        const {REAL}* __restrict__ x, const long long n, const long long K,
        const int* __restrict__ family, const {REAL}* __restrict__ median, const {REAL}* __restrict__ scale, const {REAL}* __restrict__ fill,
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
            default: o = cos(v); break;                                                              /* cos */
        }
    }
    out[idx] = (isfinite(o)) ? o : fill[k];
}
"""

_MODULES_BY_REAL: dict = {}
_BLOCK = 256


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES_BY_REAL:
        src = _SRC.replace("{REAL}", real)
        _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"unary_forms_{real}")
    return _MODULES_BY_REAL[real]


def apply_forms_dev(x: Any, forms: Sequence[Any], real: str = "double") -> Any:
    """``(K, n)`` device array: the transformed column for every form of ``forms`` (``UnaryForm``s with a fitted ``fill``), each row equal to ``apply_form(form, x)``.

    Forms that are not in ``FAMILY_CODE`` (``rankgauss``) are evaluated by their interpolation table on the device, one row each. A form whose
    ``fill`` is not finite (a legacy recipe) is refused: the caller keeps the host path for it, as ``apply_form`` does for the median fallback."""
    import cupy as cp

    dtype = cp.float64 if real == "double" else cp.float32
    x_d = cp.ascontiguousarray(cp.asarray(x, dtype=dtype).ravel())
    n = int(x_d.shape[0])
    K = len(forms)
    out = cp.empty((K, n), dtype=dtype)
    if K == 0:
        return out
    if any(not np.isfinite(float(f.fill)) for f in forms):
        raise ValueError("a form without a finite fill is evaluated on the host (legacy median fallback)")
    kernel_rows = [k for k, f in enumerate(forms) if f.name in FAMILY_CODE]
    if kernel_rows:
        fam = np.array([FAMILY_CODE[forms[k].name] for k in kernel_rows], dtype=np.int32)
        med = np.array([float(forms[k].median) for k in kernel_rows], dtype=np.float64)
        sc = np.array([float(forms[k].scale) for k in kernel_rows], dtype=np.float64)
        fill = np.array([float(forms[k].fill) for k in kernel_rows], dtype=np.float64)
        sub = cp.empty((len(kernel_rows), n), dtype=dtype)
        total = len(kernel_rows) * n
        grid = ((total + _BLOCK - 1) // _BLOCK,)
        _kernel(cp, real)(
            grid,
            (_BLOCK,),
            (x_d, cp.int64(n), cp.int64(len(kernel_rows)), cp.asarray(fam), cp.asarray(med.astype(dtype)), cp.asarray(sc.astype(dtype)), cp.asarray(fill.astype(dtype)), sub),
        )
        out[cp.asarray(np.array(kernel_rows, dtype=np.int64))] = sub
    for k, f in enumerate(forms):
        if f.name in FAMILY_CODE:
            continue
        out[k] = _rankgauss_dev(cp, x_d, f, dtype)
    return out


def _rankgauss_dev(cp: Any, x_d: Any, form: Any, dtype: Any) -> Any:
    """The ``rankgauss`` form on the device: linear interpolation of the stored table, ``np.interp`` at the same knots, non-finite outputs replaced by the fill."""
    grid_x = cp.asarray(np.asarray(form.grid_values, dtype=np.float64).astype(dtype))
    grid_y = cp.asarray(np.asarray(form.grid_scores, dtype=np.float64).astype(dtype))
    m = int(grid_x.shape[0])
    idx = cp.clip(cp.searchsorted(grid_x, x_d, side="right") - 1, 0, m - 2)
    x0, x1 = grid_x[idx], grid_x[idx + 1]
    y0, y1 = grid_y[idx], grid_y[idx + 1]
    w = (x_d - x0) / (x1 - x0)
    vals = y0 + w * (y1 - y0)
    vals = cp.where(x_d <= grid_x[0], grid_y[0], vals)
    vals = cp.where(x_d >= grid_x[-1], grid_y[-1], vals)
    return cp.where(cp.isfinite(vals), vals, dtype(form.fill))


__all__ = ["apply_forms_dev", "FAMILY_CODE"]
