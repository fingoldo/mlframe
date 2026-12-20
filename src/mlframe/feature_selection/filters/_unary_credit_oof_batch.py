"""Batched out-of-fold gains of every candidate form of one column in the single-column credit test.

:func:`oof_fold_gains_batch` returns, for all forms at once, the same ``(forms, folds)`` relative MAE reductions as one
:func:`_unary_credit_stats.oof_fold_gains` call per form. The forms share the intercept and the other columns, so the normal-equation
sums of the shared block are computed once per fold by one matrix product, and each form adds only its own column of cross sums
(the Gram-total method of ``_fold_coefs_nb``). The form transforms run in one njit kernel that mirrors ``_form_values``; ``rankgauss``
keeps the numpy interpolation. Anything that is not finite or not solvable returns ``None`` and the caller takes the per-form path.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from mlframe._finite import all_finite
from numba import njit, prange
from mlframe._numba_parallel_guard import parallel_kernel_entry

from ._unary_credit_stats import _form_values, _GRAM_RIDGE, OOF_FOLDS, UnaryForm, apply_form, stack_columns
import logging

logger = logging.getLogger(__name__)

__all__ = ["apply_forms_matrix", "oof_fold_gains_batch"]

#: Integer code of each closed-form transform in ``_apply_form_nb``.
FORM_CODES = {"log": 0, "sqrt": 1, "recip": 2, "sq0": 3, "sq": 4, "abs": 5, "tanh": 6, "cbrt": 7, "asinh": 8, "sin": 9, "cos": 10}


@njit(cache=True, nogil=True)
def _apply_form_nb(code: int, x: np.ndarray, median: float, scale: float, fill: float, out: np.ndarray) -> None:
    """Writes the transform ``code`` of ``x`` into ``out``; a non-finite output is replaced by ``fill`` (the ``apply_form`` rule)."""
    for i in range(x.size):
        xi = x[i]
        # literal-set-ok: form codes of the host reference, mirrored in the device kernel source of the same transforms
        if code == 0:
            v = math.log(max(xi, 1e-12))
        elif code == 1:
            v = math.sqrt(max(xi, 0.0))
        elif code == 2:
            v = 1.0 / max(xi, 1e-12)
        elif code == 3:
            v = xi * xi
        elif code == 4:
            d = xi - median
            v = d * d
        elif code == 5:
            v = abs(xi - median)
        elif code == 6:
            v = math.tanh((xi - median) / scale)
        elif code == 7:
            v = np.cbrt(xi)
        elif code == 8:
            v = math.asinh((xi - median) / scale)
        elif code == 9:
            v = math.sin(xi)
        else:
            v = math.cos(xi)
        out[i] = v if math.isfinite(v) else fill


@njit(cache=True, nogil=True, parallel=True)
def _apply_forms_nb(codes: np.ndarray, x: np.ndarray, medians: np.ndarray, scales: np.ndarray, fills: np.ndarray, out: np.ndarray) -> None:
    """Writes the transform ``codes[j]`` of ``x`` into column ``j`` of ``out``, the forms split across threads (each form is one column)."""
    for j in prange(codes.size):
        col = np.empty(x.size)
        _apply_form_nb(codes[j], x, medians[j], scales[j], fills[j], col)
        for i in range(x.size):
            out[i, j] = col[i]


@njit(cache=True, nogil=True)
def _interp_nb(x: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray, out: np.ndarray) -> None:
    """Writes the piecewise-linear interpolation of ``grid_y`` over the sorted ``grid_x`` at ``x`` into ``out``: a bisection per value, clamped at the ends as ``np.interp``."""
    last = grid_x.size - 1
    for i in range(x.size):
        xi = x[i]
        if xi <= grid_x[0]:
            out[i] = grid_y[0]
            continue
        if xi >= grid_x[last]:
            out[i] = grid_y[last]
            continue
        lo = 0
        hi = last
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if grid_x[mid] <= xi:
                lo = mid
            else:
                hi = mid
        slope = (grid_y[hi] - grid_y[lo]) / (grid_x[hi] - grid_x[lo])
        out[i] = slope * (xi - grid_x[lo]) + grid_y[lo]


@functools.lru_cache(maxsize=32)
def _grid_arrays(grid_values: tuple, grid_scores: tuple) -> "tuple[np.ndarray, np.ndarray]":
    """The ``rankgauss`` grid as double arrays, converted once per distinct grid (the tuples are the frozen form's own)."""
    return np.asarray(grid_values, dtype=np.float64), np.asarray(grid_scores, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference


def raw_values_matrix(forms: "list[UnaryForm]", x: np.ndarray) -> np.ndarray:
    """The ``(n, F)`` raw outputs of ``forms`` on ``x`` as ``_form_values`` gives them, the closed forms in the parallel kernel and the others in numpy; non-finite outputs stay NaN."""
    xv = np.ascontiguousarray(x, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    out = np.full((xv.size, len(forms)), np.nan)
    fast: list = []
    codes, medians, scales = [], [], []
    for j, form in enumerate(forms):
        code = FORM_CODES.get(form.name)
        if code is None:
            out[:, j] = _form_values(form, xv)
            continue
        fast.append(j)
        codes.append(code)
        medians.append(float(form.median))
        scales.append(float(form.scale))
    if fast:
        tmp = np.empty((xv.size, len(fast)))
        nans = np.full(len(fast), np.nan)
        with parallel_kernel_entry():
            _apply_forms_nb(np.asarray(codes, dtype=np.int64), xv, np.asarray(medians), np.asarray(scales), nans, tmp)
        out[:, fast] = tmp
    return out


def apply_forms_matrix(forms: "list[UnaryForm]", x: np.ndarray) -> np.ndarray:
    """The ``(n, F)`` matrix whose column ``j`` is ``apply_form(forms[j], x)``; closed forms run in the parallel njit kernel, the others in numpy."""
    xv = np.ascontiguousarray(x, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    out = np.empty((xv.size, len(forms)))
    codes, medians, scales, fills = [], [], [], []
    fast: list = []
    slow = []
    for j, form in enumerate(forms):
        if form.name == "rankgauss" and math.isfinite(form.fill):
            grid_x, grid_y = _grid_arrays(form.grid_values, form.grid_scores)
            col = np.empty(xv.size)
            _interp_nb(xv, grid_x, grid_y, col)
            out[:, j] = np.where(np.isfinite(col), col, float(form.fill))
            continue
        code = FORM_CODES.get(form.name)
        if code is None or not math.isfinite(form.fill):
            slow.append(j)
            continue
        codes.append(code)
        medians.append(float(form.median))
        scales.append(float(form.scale))
        fills.append(float(form.fill))
        fast.append(j)
    if fast:
        tmp = np.empty((xv.size, len(fast)))
        with parallel_kernel_entry():
            _apply_forms_nb(np.asarray(codes, dtype=np.int64), xv, np.asarray(medians), np.asarray(scales), np.asarray(fills), tmp)
        out[:, fast] = tmp
    for j in slow:
        out[:, j] = apply_form(forms[j], x)
    return out


def oof_fold_gains_batch(y: np.ndarray, others: "list[np.ndarray]", x: np.ndarray, forms: "list[UnaryForm]", mae_id: np.ndarray,
                         folds: int = OOF_FOLDS, values: "np.ndarray | None" = None) -> "np.ndarray | None":
    """The ``(forms, folds)`` out-of-fold relative MAE reductions of ``[1, others, f(x)]`` against ``mae_id`` (the identity's per-fold MAE),
    or ``None`` when a fold of any form has no solution (the caller then evaluates the forms one by one)."""
    y = np.asarray(y, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    n = y.size
    base = stack_columns([np.ones(n), *[np.asarray(o, dtype=np.float64) for o in others]])  # Intentional float64: the statistic runs in double precision, as the host reference
    b = base.shape[1]
    k = b + 1
    V = apply_forms_matrix(forms, x) if values is None else values
    F = V.shape[1]
    idx = [slice(f0, None, folds) for f0 in range(folds)]  # the interleaved folds as strided views: no row copies
    S_f = np.empty((folds, b, b))
    A_f = np.empty((folds, b, F))
    c_f = np.empty((folds, F))
    rb_f = np.empty((folds, b))
    rv_f = np.empty((folds, F))
    for f0, ii in enumerate(idx):
        Bf, Vf, yf = base[ii], V[ii], y[ii]
        S_f[f0] = Bf.T @ Bf
        A_f[f0] = Bf.T @ Vf
        c_f[f0] = np.einsum("ij,ij->j", Vf, Vf)
        rb_f[f0] = Bf.T @ yf
        rv_f[f0] = Vf.T @ yf
    tot_S = S_f.sum(0)
    tot_A = A_f.sum(0)
    tot_c = c_f.sum(0)
    tot_rb = rb_f.sum(0)
    tot_rv = rv_f.sum(0)
    G = np.empty((F, folds, k, k))
    R = np.empty((F, folds, k))
    for f0 in range(folds):
        Ab = (tot_A - A_f[f0]).T
        G[:, f0, :b, :b] = tot_S - S_f[f0]
        G[:, f0, :b, b] = Ab
        G[:, f0, b, :b] = Ab
        G[:, f0, b, b] = tot_c - c_f[f0]
        R[:, f0, :b] = tot_rb - rb_f[f0]
        R[:, f0, b] = tot_rv - rv_f[f0]
    diag = np.diagonal(G, axis1=2, axis2=3)
    sc = np.sqrt(np.maximum(diag, 1e-300))
    Gs = G / (sc[:, :, :, None] * sc[:, :, None, :])
    Gs[:, :, np.arange(k), np.arange(k)] += _GRAM_RIDGE
    Rs = R / sc
    try:
        sol = np.linalg.solve(Gs, Rs[..., None])[..., 0]
    except np.linalg.LinAlgError as exc:
        logger.debug("oof_fold_gains_batch: %s: %s; the host path serves", type(exc).__name__, exc)
        return None
    coef = sol / sc
    if not all_finite(coef):
        return None
    mae = np.empty((F, folds))
    for f0, ii in enumerate(idx):
        pred = base[ii] @ coef[:, f0, :b].T + V[ii] * coef[:, f0, b][None, :]
        mae[:, f0] = np.abs(y[ii][:, None] - pred).mean(axis=0)
    mae_id = np.asarray(mae_id, dtype=np.float64)  # Intentional float64: the statistic runs in double precision, as the host reference
    return (mae_id[None, :] - mae) / np.maximum(mae_id[None, :], 1e-300)  # type: ignore[no-any-return]
