"""Numba honest supervised null for the held-out-validated MDLP strategy (``mdlp_validated``, ``fayyad_irani_validated``).

Mirrors :func:`_mdlp_validated_split.mdlp_bin_edges_oos_validated` on every permuted target: the (x, y) pairs are de-duplicated first (the production
``_dedupe_xy`` rule, which depends on y and therefore on the permutation), a random train/holdout split is drawn, the cut points are searched on the train part
and accepted only when they hold on the holdout part, and the codes the cuts induce are scored against the permuted target with the Miller-Madow correction. The
holdout split is drawn with numba's own generator, seeded per (permutation, column). It is a uniformly random split whose law depends only on the row count, so
the null distribution is the same procedure as production; it is NOT bit-identical to numpy's ``default_rng`` split, and is validated statistically.
"""

from __future__ import annotations


import numpy as np
from numba import njit, prange

from ._analytic_mi_null import analytic_null_min_n, _min_expected_cell  # noqa: F401  (kept for signature symmetry with the mdlp kernel)
from ._mdlp_honest_njit import _codes_from_cuts, _mi_codes, _n_unique_codes, _presort_columns, _supervised_edges
from ._numba_utils_mdlp import (  # noqa: F401 -- re-exported for callers of this module
    _oos_holdout_gain,
    holdout_perm_njit,
    oos_cuts_from_split_njit,
    oos_dedupe_presorted_njit,
    oos_mdlp_cuts_presorted_njit,
)


@njit(cache=True, nogil=True)
def oos_dedupe_njit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror of ``_mdlp_validated_split._dedupe_xy``: returns ``(x_out, y_out)``. With no duplicate ``(x, y)`` pair the original arrays come
    back in their original order; otherwise the first representative of each pair, in ``lexsort((y, x))`` order."""
    n = x.shape[0]
    if n <= 1:
        return x, y
    o1 = np.argsort(y, kind="mergesort")
    o2 = o1[np.argsort(x[o1], kind="mergesort")]
    xs = x[o2]
    ys = y[o2]
    keep = np.empty(n, dtype=np.bool_)
    keep[0] = True
    n_keep = 1
    for i in range(1, n):
        keep[i] = (xs[i] != xs[i - 1]) or (ys[i] != ys[i - 1])
        if keep[i]:
            n_keep += 1
    if n_keep == n:
        return x, y
    xo = np.empty(n_keep, dtype=np.float64)  # Intentional float64: MDLP cut search at the production binning width (cut points must match supervised_binning)
    yo = np.empty(n_keep, dtype=y.dtype)
    m = 0
    for i in range(n):
        if keep[i]:
            xo[m] = xs[i]
            yo[m] = ys[i]
            m += 1
    return xo, yo


@njit(cache=True, nogil=True)
def oos_mdlp_cuts_njit(
    x: np.ndarray, y: np.ndarray, n_classes_total: int, min_split: int, max_depth: int, tol: float, val_min: int, holdout_frac: float
) -> np.ndarray:
    """Inner cut points of the held-out-validated MDLP on ``(x, y)`` (``x`` already de-duplicated, ``y`` raw labels 0..C-1).

    The holdout split is a random permutation drawn with numba's generator (the caller seeds it). The recursion is iterative, the same
    depth-first decisions as the production recursion: a node searches its best cut on its train rows and keeps it only if the cut holds on
    its holdout rows (gain > 0, > the Miller-Madow null mean, and >= ``tol`` times the train gain)."""
    n = x.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)  # Intentional float64: bin-edge / cut vector, compared against values at full precision
    perm, n_hold = holdout_perm_njit(n, holdout_frac)
    hold_idx = perm[:n_hold]
    train_idx = perm[n_hold:]
    xt_raw = x[train_idx]
    yt_raw = y[train_idx]
    order = np.argsort(xt_raw)
    cuts: np.ndarray = oos_cuts_from_split_njit(xt_raw[order], yt_raw[order], x[hold_idx], y[hold_idx], n_classes_total, min_split, max_depth, tol, val_min)
    return cuts


@njit(cache=True, nogil=True)
def _oos_column_codes(xj, yr_p, nan_rows, has_nan_col, n_classes_total, min_split, max_depth, tol, val_min, holdout_frac, q_fb, q_rf, eval_rows, xs, order_row):
    """Fill ``xs`` with the codes, at the evaluation rows, of the continuous column ``xj`` binned on the permuted raw labels ``yr_p``; returns the number of codes.

    ``xj`` holds the column with its missing values filled by the median (the cut search reads the filled column); the rows of ``nan_rows`` take one more code after the last bin.
    """
    cuts = oos_mdlp_cuts_presorted_njit(xj, yr_p, order_row, n_classes_total, min_split, max_depth, tol, val_min, holdout_frac)
    return _codes_from_column_cuts(xj, cuts, nan_rows, has_nan_col, q_fb, q_rf, eval_rows, xs)


@njit(cache=True, nogil=True)
def _codes_from_column_cuts(xj, cuts, nan_rows, has_nan_col, q_fb, q_rf, eval_rows, xs):
    """The codes of the continuous column ``xj`` at the evaluation rows given its held-out cut points ``cuts`` (the second half of :func:`_oos_column_codes`):
    the supervised edges, then the bin of each evaluation row; the rows of ``nan_rows`` take one more code. Returns the number of codes."""
    final = _supervised_edges(xj, cuts, q_fb, q_rf)
    xc = _codes_from_cuts(xj, final)
    nb_reg = final.shape[0] + 1
    for t in range(eval_rows.shape[0]):
        r_t = eval_rows[t]
        xs[t] = nb_reg if (has_nan_col and nan_rows[r_t]) else xc[r_t]
    return nb_reg + 1 if has_nan_col else nb_reg


@njit(parallel=True, cache=True, nogil=True)
def honest_validated_null_columns(
    raw_cont: np.ndarray,
    is_cont: np.ndarray,
    fixed_codes: np.ndarray,
    fixed_nbins: np.ndarray,
    y_raw: np.ndarray,
    y_codes: np.ndarray,
    n_classes_total: int,
    perms: np.ndarray,
    min_split: int,
    max_depth: int,
    tol: float,
    val_min: int,
    holdout_frac: float,
    seed: int,
    q_fallback: np.ndarray,
    q_fallback_len: np.ndarray,
    q_refine: np.ndarray,
    q_refine_len: np.ndarray,
    eval_rows: np.ndarray,
    col_slot: np.ndarray,
    nan_cont: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-permutation, per-column null MI for the held-out-validated strategy (prange over permutations). Returns ``(plain, corrected)``
    of shape ``(perms.shape[0], k)``, the same contract as :func:`_mdlp_honest_njit.honest_null_columns`.

    ``raw_cont`` holds each continuous column with its missing values already filled by the column median (the cut search reads the filled column, as the production
    categorisation does); ``nan_cont[r, slot]`` marks the rows that were missing, which take one more code after the last bin instead of their filled value's bin.
    """
    n_perm_rows = perms.shape[0]
    n = perms.shape[1]
    k = is_cont.shape[0]
    slot_has_nan = np.zeros(nan_cont.shape[1], dtype=np.bool_)
    for s_ in range(nan_cont.shape[1]):
        for r_ in range(nan_cont.shape[0]):
            if nan_cont[r_, s_]:
                slot_has_nan[s_] = True
                break
    plain = np.zeros((n_perm_rows, k), dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    corrected = np.zeros((n_perm_rows, k), dtype=np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    # the sort order of each continuous column does not depend on the permutation: the distinct pairs and the train part are read off it
    order = _presort_columns(raw_cont)
    for b in prange(n_perm_rows):
        rp = perms[b]
        yc_p = np.empty(n, dtype=np.int64)
        yr_p = np.empty(n, dtype=np.int64)
        for i in range(n):
            yc_p[i] = y_codes[rp[i]]
            yr_p[i] = y_raw[rp[i]]
        # The MI is evaluated on ``eval_rows`` (the screen's row subsample, or every row): the cut search above still reads the whole
        # permuted target, exactly as the observed codes were fitted on the whole target and then scored on the subsample.
        m = eval_rows.shape[0]
        ys = np.empty(m, dtype=np.int64)
        for t in range(m):
            ys[t] = yc_p[eval_rows[t]]
        ny = 0
        for t in range(m):
            if ys[t] + 1 > ny:
                ny = ys[t] + 1
        ky_eff = 0.0
        seen_y = np.zeros(ny, dtype=np.bool_)
        for t in range(m):
            seen_y[ys[t]] = True
        for c in range(ny):
            if seen_y[c]:
                ky_eff += 1.0
        for j in range(k):
            if is_cont[j]:
                # Per-(permutation, column) seed: the holdout split is drawn by numba's generator inside the cut search.
                np.random.seed(seed + b * 1000003 + j)
                slot = col_slot[j]
                xs = np.empty(m, dtype=np.int64)
                n_x = _oos_column_codes(
                    raw_cont[:, slot], yr_p, nan_cont[:, slot], slot_has_nan[slot], n_classes_total, min_split, max_depth, tol, val_min, holdout_frac,
                    q_fallback[j, : q_fallback_len[j]], q_refine[j, : q_refine_len[j]], eval_rows, xs, order[slot],
                )
            else:
                fs = col_slot[j]
                n_x = fixed_nbins[j]
                xs = np.empty(m, dtype=np.int64)
                for t in range(m):
                    xs[t] = fixed_codes[eval_rows[t], fs]
            mi = _mi_codes(xs, n_x, ys, ny)
            kx_eff = float(_n_unique_codes(xs))
            plain[b, j] = mi
            corrected[b, j] = mi - (kx_eff - 1.0) * (ky_eff - 1.0) / (2.0 * m)
    return plain, corrected
