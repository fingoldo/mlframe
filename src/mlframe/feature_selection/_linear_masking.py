"""Linear-redundancy (masking) test shared by selectors that otherwise judge each feature on relevance alone.

A relevance test (contrast/shadow importance, marginal CV gain) passes every member of a collinear block: with an exact identity ``x3 = 2*x1 - x2`` or a
near-duplicate pair all members look relevant, and the selected subset ends up with a singular or near-singular Gram. ``linear_r2`` measures how much of a
candidate the already-kept columns explain linearly; a candidate at R^2 >= 0.95 (VIF >= 20, the conventional severe-collinearity line) carries no information
the kept set lacks.
"""
from __future__ import annotations

from typing import cast

import numpy as np
from mlframe._finite import all_finite

from mlframe.feature_selection.filters.shared import crit_np_dtype as _crit_np_dtype
# R^2 above which a candidate counts as linearly masked by the kept columns. 0.95 == VIF 20.
DEFAULT_MASKING_R2 = 0.95


def linear_r2(kept: np.ndarray, candidate: np.ndarray) -> float:
    """R^2 of an intercept least-squares fit of ``candidate`` (n,) on ``kept`` (n, k), over rows finite in both.

    Returns 1.0 for a (finite-rows) constant candidate - an intercept model already carries it - and 0.0 when too few finite rows remain to fit."""
    kept = np.asarray(kept, dtype=_crit_np_dtype())
    if kept.ndim == 1:
        kept = kept[:, None]
    cand = np.asarray(candidate, dtype=_crit_np_dtype())
    rows = np.isfinite(cand) & np.all(np.isfinite(kept), axis=1)
    if rows.sum() <= kept.shape[1] + 2:
        return 0.0
    t = cand[rows] - cand[rows].mean()
    ss_tot = float(t @ t)
    scale = float(np.abs(cand[rows]).max()) if rows.any() else 0.0
    if ss_tot <= 1e-24 * max(1.0, scale) ** 2 * rows.sum():
        return 1.0
    A = kept[rows] - kept[rows].mean(axis=0)
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    resid = t - A @ coef
    return 1.0 - float(resid @ resid) / ss_tot


def _drop_linearly_masked_incremental(X: np.ndarray, out: np.ndarray, order: list[int], max_r2: float) -> None:
    """``drop_linearly_masked`` over fully finite columns with an orthonormal basis of the kept (centred) columns grown one column at a time.

    ``linear_r2`` re-copies and re-factors the whole ``n x k`` kept block for every candidate, O(p * n * k^2) overall. With every row finite the rows never change
    between candidates, so the R^2 of a candidate is ``|Q^T t|^2 / |t|^2`` for the basis ``Q`` of what is kept so far, and keeping a column costs one projection.
    """
    n = X.shape[0]
    basis: list[np.ndarray] = []
    n_kept = 0
    for j in order:
        # Intentional float64: the masking regression is solved in double
        col = np.asarray(X[:, j], dtype=np.float64)
        t = col - col.mean()
        if n_kept and n > n_kept + 2:
            ss_tot = float(t @ t)
            scale = float(np.abs(col).max())
            if ss_tot <= 1e-24 * max(1.0, scale) ** 2 * n:
                r2 = 1.0
            else:
                explained = sum(float(q @ t) ** 2 for q in basis)
                r2 = explained / ss_tot
            if r2 >= max_r2:
                out[j] = False
                continue
        n_kept += 1
        resid = t.copy()
        for _ in range(2):  # re-orthogonalise once: keeps the basis orthonormal to working precision
            for q in basis:
                resid -= (q @ resid) * q
        norm = float(np.linalg.norm(resid))
        if norm > 1e-12 * max(1.0, float(np.linalg.norm(t))):
            basis.append(resid / norm)


def drop_linearly_masked(X: np.ndarray, accepted: np.ndarray, importance: np.ndarray, *, max_r2: float = DEFAULT_MASKING_R2) -> np.ndarray:
    """Walk accepted columns by descending ``importance`` (ties by column order) and drop each one the more important
    kept columns explain with R^2 >= ``max_r2``. Returns a new bool mask.

    When every accepted column is finite on every row the walk grows one orthonormal basis instead of refitting per candidate (24-F50); otherwise each candidate
    is tested with ``linear_r2`` on its own finite rows."""
    out = np.asarray(accepted, dtype=bool).copy()
    imp = np.nan_to_num(np.asarray(importance, dtype=_crit_np_dtype()), nan=-np.inf)
    order = sorted(np.nonzero(out)[0].tolist(), key=lambda j: (-float(imp[j]), j))
    if order and all_finite(np.asarray(X)[:, order]):
        _drop_linearly_masked_incremental(np.asarray(X), out, order, max_r2)
        return cast(np.ndarray, out)
    kept: list[int] = []
    for j in order:
        if kept and linear_r2(X[:, kept], X[:, j]) >= max_r2:
            out[j] = False
        else:
            kept.append(j)
    return cast(np.ndarray, out)


__all__ = ["DEFAULT_MASKING_R2", "linear_r2", "drop_linearly_masked"]
