"""Parsimonious design for the sufficient-summary residual fit.

The residual ``r = y - E_hat[y | selected]`` feeds a maxT test of ``MI(r; raw_j)`` against a permutation null that assumes ``r`` is exchangeable w.r.t. every raw.
When the selection carries columns that explain nothing beyond a few strong ones but are nonlinear functions of a raw (random Fourier features, ranks by a
third column, Hermite products), fitting them anyway writes a function of that raw into ``r`` (their in-sample noise fit), and on a near-noiseless target this
estimation artefact alone exceeds the null floor and blocks the stop forever. Keeping only the columns that pay for themselves under BIC removes the artefact; it
can only enlarge the residual relative to the full fit, so both stop guards stay conservative.
"""

from __future__ import annotations

import numpy as np


def bic_forward_columns(Zs: np.ndarray, yc: np.ndarray) -> np.ndarray:
    """Indices of the columns of the standardised design ``Zs`` (n, k) that forward selection keeps while each one lowers BIC on the centred target ``yc``.

    Orthogonal forward selection: each step adds the column whose component orthogonal to the kept ones has the largest squared projection of the current
    residual, stopping at the first step that does not lower ``n*log(SSE/n) + k*log(n)``. Returns the kept indices in ascending order (every column when none is kept)."""
    n, k = Zs.shape
    if k <= 1 or n <= 2:
        return np.arange(k)
    # Intentional float64: orthogonalisation and the SSE of the BIC step lose the small residuals of a float32 design
    resid = np.array(yc, dtype=np.float64)
    # Intentional float64: the same reason; the columns are orthogonalised in place against the kept set
    basis = np.array(Zs, dtype=np.float64)
    col_ss = np.einsum("ij,ij->j", basis, basis)
    tol = 1e-10 * float(np.max(col_ss)) if col_ss.size else 0.0
    kept: list[int] = []
    sse = float(resid @ resid)
    log_n = float(np.log(n))
    bic = n * np.log(max(sse, 1e-300) / n)
    available = np.ones(k, dtype=bool)
    while available.any():
        proj = basis.T @ resid
        gain = np.where(available & (col_ss > tol), proj * proj / np.where(col_ss > tol, col_ss, 1.0), -1.0)
        j = int(np.argmax(gain))
        if gain[j] <= 0.0:
            break
        new_sse = max(sse - float(gain[j]), 1e-300)
        new_bic = n * np.log(new_sse / n) + (len(kept) + 1) * log_n
        if kept and new_bic >= bic:
            break
        q = basis[:, j] / np.sqrt(col_ss[j])
        resid = resid - (q @ resid) * q
        basis = basis - np.outer(q, q @ basis)
        col_ss = np.einsum("ij,ij->j", basis, basis)
        available[j] = False
        kept.append(j)
        sse, bic = new_sse, new_bic
    if not kept:
        return np.arange(k)
    return np.sort(np.asarray(kept, dtype=np.int64))
