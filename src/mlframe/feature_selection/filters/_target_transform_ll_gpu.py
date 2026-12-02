"""GPU twin of the parametric transforms of the link search (``_target_transform_ll._param_forward`` / ``_param_logjac``).

One fused kernel evaluates, for every row ``i`` and grid parameter ``l``, the transform ``f(y_i; lam_l)`` and its log-Jacobian in a single
launch and writes both ``(n, L)`` tables from registers: no intermediate ``(n, L)`` array is built, as the host expression chains do. The
formulas and their operation order follow the host functions, so the likelihood statistics of the search select the same transform
(selection equivalence). Type-generic source: ``{REAL}`` is the value type (``crit_float_dtype``), one compiled module per type.
"""

from __future__ import annotations

from typing import Any

from ._target_transform_ll import _PARAMETRIC

# Family codes of the kernel, in the order of ``_PARAMETRIC``.
_FAMILY_CODE = {name: code for code, name in enumerate(_PARAMETRIC)}

_SRC = r"""
extern "C" __global__ void param_forward_logjac_{REAL}(
        const {REAL}* __restrict__ y, const {REAL}* __restrict__ lam, const long long n, const long long L,
        const int family, const {REAL} s, {REAL}* __restrict__ out_f, {REAL}* __restrict__ out_j)
{
    const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n * L) return;
    const long long i = idx / L;
    const long long l = idx - i * L;
    const {REAL} yv = y[i];
    const {REAL} lm = lam[l];
    const {REAL} nan_v = nan("");
    const {REAL} SINH_MAX = {REAL}(30.0);                   /* == _SINH_ARG_MAX of the host module (pinned by the parity test) */
    {REAL} f, j;
    if (family == 2 || family == 3) {                       /* asinh (2), sinh (3): scale c = s * 2^lam */
        const {REAL} c = s * exp2(lm);
        if (family == 2) {
            f = asinh(yv / c);
            j = -({REAL}(0.5)) * log(c * c + yv * yv);
        } else {
            const {REAL} arg = yv / c;
            f = (fabs(arg) < SINH_MAX) ? sinh(fmax(-SINH_MAX, fmin(SINH_MAX, arg))) : nan_v;
            const {REAL} ca = fmax(-SINH_MAX, fmin(SINH_MAX, yv / c));
            j = log(cosh(ca)) - log(c);
        }
    } else if (family == 1) {                               /* box_cox */
        const {REAL} ly = log(yv);
        const bool small = fabs(lm) < {REAL}(1e-8);
        const {REAL} d = small ? {REAL}(1.0) : lm;
        f = small ? ly : expm1(ly * d) / d;
        j = ly * (lm - {REAL}(1.0));
    } else {                                                /* yeo_johnson (0) */
        const bool pos = yv >= {REAL}(0.0);
        const {REAL} ex = pos ? lm : ({REAL}(2.0) - lm);
        const {REAL} sign = pos ? {REAL}(1.0) : {REAL}(-1.0);
        const {REAL} ly = log1p(fabs(yv));
        const bool sm = fabs(ex) < {REAL}(1e-8);
        const {REAL} exs = sm ? {REAL}(1.0) : ex;
        f = sign * (sm ? ly : expm1(ly * exs) / exs);
        const {REAL} sg = (yv > {REAL}(0.0)) ? {REAL}(1.0) : ((yv < {REAL}(0.0)) ? {REAL}(-1.0) : {REAL}(0.0));
        j = sg * ly * (lm - {REAL}(1.0));
    }
    out_f[idx] = f;
    out_j[idx] = j;
}
"""

_MODULES_BY_REAL: dict = {}
_BLOCK = 256


def _kernel(cp: Any, real: str) -> Any:
    """The fused kernel compiled for ``real`` (``"double"`` or ``"float"``), one module per type."""
    if real not in _MODULES_BY_REAL:
        src = _SRC.replace("{REAL}", real)
        _MODULES_BY_REAL[real] = cp.RawModule(code=src, options=("--std=c++14",)).get_function(f"param_forward_logjac_{real}")
    return _MODULES_BY_REAL[real]


def param_forward_logjac_dev(name: str, y: Any, lam: Any, s: float = 1.0, real: str = "double") -> tuple:
    """``(f, logjac)`` of the parametric transform ``name`` for every row of ``y`` and every ``lam``, as two ``(n, L)`` device arrays from one launch."""
    import cupy as cp

    if name not in _FAMILY_CODE:
        raise ValueError(f"not a parametric transform: {name!r}")
    # Intentional float64: likelihood and Jacobian statistics of the link search (the ``double`` module)
    dtype = cp.float64 if real == "double" else cp.float32
    y_d = cp.ascontiguousarray(cp.asarray(y, dtype=dtype).ravel())
    lam_d = cp.ascontiguousarray(cp.atleast_1d(cp.asarray(lam, dtype=dtype)).ravel())
    n, L = int(y_d.shape[0]), int(lam_d.shape[0])
    out_f = cp.empty((n, L), dtype=dtype)
    out_j = cp.empty((n, L), dtype=dtype)
    total = n * L
    grid = ((total + _BLOCK - 1) // _BLOCK,)
    _kernel(cp, real)(grid, (_BLOCK,), (y_d, lam_d, cp.int64(n), cp.int64(L), cp.int32(_FAMILY_CODE[name]), dtype(s), out_f, out_j))
    return out_f, out_j


def param_forward_dev(name: str, y: Any, lam: Any, s: float = 1.0, real: str = "double") -> Any:
    """Device twin of ``_param_forward``: the ``(n, L)`` transform only (the fused launch also yields the log-Jacobian)."""
    return param_forward_logjac_dev(name, y, lam, s, real)[0]


def param_logjac_dev(name: str, y: Any, lam: Any, s: float = 1.0, real: str = "double") -> Any:
    """Device twin of ``_param_logjac``: the ``(n, L)`` log-Jacobian only (the fused launch also yields the transform)."""
    return param_forward_logjac_dev(name, y, lam, s, real)[1]


__all__ = ["param_forward_dev", "param_logjac_dev", "param_forward_logjac_dev"]
