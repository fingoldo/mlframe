"""Batched device fit of the orthogonal-polynomial basis preprocess: the params the host fit records and the replay of those params, for every column of a device matrix.

The host fit (``hermite_fe._preprocess_sweep``: ``_preprocess_zscore`` / ``_preprocess_minmax_neg1_1`` / ``_preprocess_shift_nonneg``) runs one column at a time, with two medians of the heavy-tail
check per column. :func:`fit_apply_device` computes the per-column statistics and heavy-tail verdicts as batched reductions, builds the same params dicts from them and maps every column to its basis
domain with the replay form of those params, so a recipe replay of the params gives the values the fit emitted (up to the output dtype).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

import numpy as np

# the preprocess family of each orthogonal polynomial basis: 0 z-score, 1 min-max onto [-1, 1], 2 shift onto [0, inf) (``hermite_fe._preprocess_sweep``)
PREPROCESS_FAMILY = {"hermite": 0, "legendre": 1, "chebyshev": 1, "laguerre": 2}
_APPLY_KERNELS: dict = {}
_APPLY_KERNELS_LOCK = threading.Lock()


def _apply_kernel(cp: Any) -> Any:
    """``z = clip(s * (x - a) / b + t, lo, hi)`` per column, in double, stored in the output's dtype: the replay form of the three preprocess families (``_apply_zscore`` / ``_apply_minmax`` /
    ``_apply_shift``) with their operation order, so the emitted values are the replay of the params they come with."""
    with _APPLY_KERNELS_LOCK:
        kern = _APPLY_KERNELS.get("k")
        if kern is None:
            kern = cp.ElementwiseKernel(
                # Intentional float64: the stored preprocess params are doubles and the kernel takes them as such
                "T x, float64 a, float64 b, float64 s, float64 t, float64 lo, float64 hi",
                "O z",
                "double v = s * ((double)x - a) / b + t; z = (O)fmin(fmax(v, lo), hi);",
                "mlframe_basis_fit_apply_preprocess",
            )
            _APPLY_KERNELS["k"] = kern
    return kern


def preprocess_params(family: int, heavy: bool, st: dict, j: int) -> "tuple[dict, tuple]":
    """``(params, (a, b, s, t, lo, hi))`` of column ``j``: the params dict the host fit (``_preprocess_zscore`` / ``_preprocess_minmax_neg1_1`` / ``_preprocess_shift_nonneg``) records, from the
    per-column statistics ``st``, and the coefficients of its replay for :func:`_apply_kernel`."""
    from ._safe_scale import _REL_TOL

    def guarded(scale: float, magnitude: float) -> float:
        """``_safe_scale.guarded_scale`` on scalars."""
        return scale if scale > _REL_TOL * abs(magnitude) else 1.0

    inf = float("inf")
    mn, mx = float(st["min"][j]), float(st["max"][j])
    if family == 0:
        if heavy:
            lo, hi = float(st["rlo"][j]), float(st["rhi"][j])
            std = float((hi - lo) / 6.0)
            std = std if std > 1e-12 else guarded(float(st["std"][j]), float(st["absmax"][j]))
            center = float(st["med"][j])
            return dict(mean=center, std=std, clip=6.0), (center, std, 1.0, 0.0, -6.0, 6.0)
        mean, std = float(st["mean"][j]), guarded(float(st["std"][j]), float(st["absmax"][j]))
        return dict(mean=mean, std=std), (mean, std, 1.0, 0.0, -inf, inf)
    if family == 1:
        lo, hi = (float(st["rlo"][j]), float(st["rhi"][j])) if heavy else (mn, mx)
        span = guarded(hi - lo, max(abs(lo), abs(hi)))
        if heavy:
            return dict(lo=lo, hi=hi, clip=1.0), (lo, span, 2.0, -1.0, -1.0, 1.0)
        return dict(lo=lo, hi=hi), (lo, span, 2.0, -1.0, -inf, inf)
    if heavy:
        lo, hi = float(st["rlo"][j]), float(st["rhi"][j])
        upper = float(hi - lo)
        return dict(lo=lo, clip=upper), (lo, 1.0, 1.0, 1e-9, 0.0, upper + 1e-9)
    return dict(lo=mn), (mn, 1.0, 1.0, 1e-9, -inf, inf)


def fit_apply_device(cp: Any, M: Any, bases: "Sequence[str]", robust: bool, out_dtype: Any) -> "tuple[Any, list]":
    """``(Z, params)``: the basis-domain matrix ``Z`` (``out_dtype``, the shape of the finite ``(n, K)`` device matrix ``M``) and the params dict of each column, column ``j`` fitted for
    ``bases[j]`` (a key of :data:`PREPROCESS_FAMILY`). ``robust`` is the robust-axis switch (``hermite_fe.shared.robust_axis_enabled``); the heavy-tail verdict is per column, as on the host.
    """
    from ._gpu_resident_basis import _batched_quantiles, _gpu_detect_heavy_tail_batched, _gpu_robust_lo_hi_batched, _gpu_robust_scale_batched

    K = int(M.shape[1])
    heavy = cp.asnumpy(_gpu_detect_heavy_tail_batched(cp, M)).astype(bool) if robust else np.zeros(K, dtype=bool)
    # Intentional float64: the recorded params are double, as the host fit records them
    stats = [M.mean(axis=0, dtype=cp.float64), M.std(axis=0, dtype=cp.float64), M.min(axis=0), M.max(axis=0), cp.abs(M).max(axis=0)]
    hv = np.flatnonzero(heavy)
    if hv.size:
        Mh = M[:, cp.asarray(hv)]
        med = _batched_quantiles(cp, Mh, [0.5])[0]
        rlo, rhi = _gpu_robust_lo_hi_batched(cp, Mh, med, _gpu_robust_scale_batched(cp, Mh, med))
        stats += [med, rlo, rhi]
    host = [np.asarray(cp.asnumpy(s), dtype=np.float64) for s in stats]  # Intentional float64: the recorded params are double
    st = dict(mean=host[0], std=host[1], min=host[2], max=host[3], absmax=host[4], med=np.zeros(K), rlo=np.zeros(K), rhi=np.zeros(K))
    if hv.size:
        st["med"][hv], st["rlo"][hv], st["rhi"][hv] = host[5], host[6], host[7]
    params, coefs = [], []
    for j, basis in enumerate(bases):
        p, c = preprocess_params(PREPROCESS_FAMILY[basis], bool(heavy[j]), st, j)
        params.append(p)
        coefs.append(c)
    co = cp.asarray(np.asarray(coefs, dtype=np.float64).T)  # Intentional float64: replay coefficients are double; (6, K)
    Z = _apply_kernel(cp)(M, co[0][None, :], co[1][None, :], co[2][None, :], co[3][None, :], co[4][None, :], co[5][None, :], cp.empty(M.shape, dtype=out_dtype))
    return Z, params
