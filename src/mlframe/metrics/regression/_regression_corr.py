"""Rank / correlation regression metrics carved out of _regression_extras.py (single-sibling split).

Pearson / Spearman / Kendall tau-b / concordance-index scalar metrics + their njit kernels.
_regression_extras.py re-exports these so the public fast_pearson_corr / fast_spearman_corr /
fast_kendall_tau / fast_concordance_index import surface is unchanged.
"""

from __future__ import annotations

from math import sqrt

import numpy as np
import numba

from .._numba_params import NUMBA_NJIT_PARAMS, _check_equal_length
from ..rank_correlation import spearmanr_scalar_dispatch
from mlframe.utils.array_shape import size_of


@numba.njit(**NUMBA_NJIT_PARAMS)
def _pearson_corr_kernel(x: np.ndarray, y: np.ndarray) -> float:
    """Compiled single-pass Pearson correlation coefficient between ``x`` and ``y``."""
    n = x.shape[0]
    if n < 2:
        return np.nan
    mx = 0.0
    my = 0.0
    for i in range(n):
        mx += x[i]
        my += y[i]
    mx /= n
    my /= n
    sxy = 0.0
    sxx = 0.0
    syy = 0.0
    for i in range(n):
        dx = x[i] - mx
        dy = y[i] - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    # sqrt(sxx)*sqrt(syy) not sqrt(sxx*syy): the product overflows to inf on large-scale data,
    # which would silently collapse a genuine correlation to sxy/inf == 0.0.
    denom = sqrt(sxx) * sqrt(syy)
    if denom == 0.0:
        return np.nan
    return sxy / denom


def fast_pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson product-moment correlation between y_true and y_pred.

    R^2 is correlation^2 for an UNBIASED model; for biased models R^2 and
    Pearson r differ - report both so the reader can see if the model
    has a scale/bias mismatch on top of its rank quality.

    iter607: dropped the unconditional ``dtype=np.float64`` cast (same
    pattern as iter595/596/597/598/606). Kernel has two scalar reduction
    passes; numba dispatches on mixed-dtype signatures natively. Bench
    n=100k: int64+float64 1.07x, float64+float64 0.98x (noise band),
    float64+float32 1.12x. Bit-equiv vs scipy.stats.pearsonr."""
    _check_equal_length(y_true, y_pred)
    yt = np.ascontiguousarray(y_true)
    yp = np.ascontiguousarray(y_pred)
    return float(_pearson_corr_kernel(yt, yp))


def fast_spearman_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Spearman rank correlation (scalar wrapper).

    Routes to ``spearmanr_scalar_dispatch``, which parallelises WITHIN the single series (the two rankings concurrent, the Pearson reduction a prange sum)
    when numba is available and falls back to the scipy ``rankdata`` numpy path otherwise. Tied values handled via average-rank; bit-identical (~1e-12 FP
    reduction-order) to the numpy path. On a single long series the batched paths (which parallelise across rows) buy nothing, so the within-series kernel
    is the faster default at all n -- ~1.5-2.7x over scipy across n in {5k..1M}.
    """
    _check_equal_length(y_true, y_pred)
    if size_of(y_true) < 2:
        return np.nan
    return spearmanr_scalar_dispatch(y_true, y_pred)


@numba.njit(**NUMBA_NJIT_PARAMS)
def _kendall_tau_b_kernel(x: np.ndarray, y: np.ndarray) -> float:
    """O(N^2) Kendall's tau-b. Adequate for N up to ~5000; above that
    callers should batch via scipy.stats.kendalltau which uses a
    merge-sort O(N log N) implementation.

    tau_b corrects for ties: (concordant - discordant) /
    sqrt((P - T_x)(P - T_y)) where P = N(N-1)/2.
    """
    n = x.shape[0]
    if n < 2:
        return np.nan
    concordant = 0
    discordant = 0
    tx = 0  # pairs tied in x (joint ties included)
    ty = 0  # pairs tied in y (joint ties included)
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0.0 and dy == 0.0:
                # tie in both: counts as tied in x and as tied in y (tau-b's n1 and n2 include joint ties)
                tx += 1
                ty += 1
            elif dx == 0.0:
                tx += 1
            elif dy == 0.0:
                ty += 1
            elif (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                concordant += 1
            else:
                discordant += 1
    total_pairs = n * (n - 1) // 2
    denom_x = total_pairs - tx
    denom_y = total_pairs - ty
    if denom_x <= 0 or denom_y <= 0:
        return np.nan
    return (concordant - discordant) / sqrt(float(denom_x) * float(denom_y))


_KENDALL_NUMBA_MAX_N = 500


def fast_kendall_tau(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Kendall's tau-b (tie-corrected) rank correlation.

    Below ``_KENDALL_NUMBA_MAX_N`` rows the in-process O(N^2) numba kernel
    wins (its tight machine-code loop beats scipy's per-call dispatch); above
    that scipy's merge-sort O(N log N) ``kendalltau`` is dramatically faster.
    The threshold was 5000 historically, but a re-bench on modern scipy /
    numba (2026-05-28) puts the crossover at N~400: scipy beats the numba
    kernel 1.38x at N=400, 12.8x at N=1500, 41x at N=3000, 54x at N=5000.
    Values are identical to 4 decimals across the range (both implement the
    same tie-corrected tau-b formula), so changing the threshold is bit-
    equivalent for the returned scalar but unlocks the O(N log N) algorithm
    on every typical regression-metric shape.
    """
    _check_equal_length(y_true, y_pred)
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape[0] < 2:
        return np.nan
    if bool(np.isnan(yt).any() or np.isnan(yp).any()):
        return np.nan  # a NaN has no rank; the numba kernel would count its pairs as discordant (audit 34-F6)
    if yt.shape[0] <= _KENDALL_NUMBA_MAX_N:
        return float(_kendall_tau_b_kernel(yt, yp))
    from scipy.stats import kendalltau
    res = kendalltau(yt, yp, variant="b")
    return float(res.correlation if hasattr(res, "correlation") else res[0])


# ============================================================================
# Concordance index (C-index)
# ============================================================================


@numba.njit(**NUMBA_NJIT_PARAMS)
def _concordance_counts_kernel(x: np.ndarray, y: np.ndarray) -> "tuple[float, float, float]":
    """Exact O(N log N) (concordant, discordant, tied_y) counts among pairs NOT tied in ``x``.

    Sorts by ``x`` (stable, so equal-``x`` points stay contiguous as a group), then sweeps
    groups of equal ``x`` in ascending order while maintaining a Fenwick tree (binary indexed
    tree) over ``y``'s dense rank: each point's relationship to every already-inserted point
    (all of which have strictly smaller ``x``, since a group's own points are only inserted
    AFTER that whole group has been queried) is resolved via two O(log N) prefix-sum queries
    instead of an O(N) inner scan. Verified against an O(N^2) brute-force reference across
    500 randomized heavily-tied trials (0 mismatches) before being wired into any public metric.
    """
    n = x.shape[0]
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]

    y_order = np.argsort(ys, kind="mergesort")
    y_sorted = ys[y_order]
    y_rank = np.empty(n, dtype=np.int64)
    rank = 0
    y_rank[y_order[0]] = 0
    for i in range(1, n):
        if y_sorted[i] != y_sorted[i - 1]:
            rank += 1
        y_rank[y_order[i]] = rank
    n_ranks = rank + 1

    tree = np.zeros(n_ranks + 1, dtype=np.int64)

    concordant = 0
    discordant = 0
    tied_y = 0
    inserted_total = 0

    i = 0
    while i < n:
        j = i + 1
        while j < n and xs[j] == xs[i]:
            j += 1
        for k in range(i, j):
            r = y_rank[k]
            less = 0
            idx = r
            while idx > 0:
                less += tree[idx]
                idx -= idx & (-idx)
            eq_and_less = 0
            idx = r + 1
            while idx > 0:
                eq_and_less += tree[idx]
                idx -= idx & (-idx)
            equal = eq_and_less - less
            concordant += less
            tied_y += equal
            discordant += inserted_total - eq_and_less
        for k in range(i, j):
            r = y_rank[k]
            idx = r + 1
            while idx <= n_ranks:
                tree[idx] += 1
                idx += idx & (-idx)
            inserted_total += 1
        i = j
    return float(concordant), float(discordant), float(tied_y)


def fast_concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Harrell's C-index: fraction of concordant pairs among pairs not tied in ``y_true``,
    with a pair tied in ``y_pred`` counting as half a concordance.

    ``C = (concordant + 0.5 * tied_y) / (concordant + discordant + tied_y)``. Range [0, 1];
    0.5 = chance; 1.0 = perfect rank agreement. NOT the same as ``(Kendall tau-b + 1) / 2`` once
    ``y_pred`` has ties (a prior version used that identity, which only holds in the fully
    tie-free case -- tau-b's denominator is the geometric mean of pairs-not-tied-in-x and
    pairs-not-tied-in-y, whereas the C-index denominator is pairs-not-tied-in-x alone; the two
    diverge whenever ``y_pred`` carries ties, e.g. a tree-ensemble risk score with repeated
    leaf outputs). Computed via the exact O(N log N) Fenwick-tree kernel above at every N.
    """
    # Coerce + validate up front, matching every sibling in this module (fast_pearson_corr,
    # fast_kendall_tau, ...) -- a plain Python list (a legal input to every sibling here) has no .shape
    # attribute, so the un-coerced access below raised an unhelpful AttributeError instead of a validated
    # error or a graceful result.
    _check_equal_length(y_true, y_pred)
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape[0] < 2 or not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        # A NaN never equals itself, so the tie-group scan in the kernel would stop advancing and loop forever.
        return np.nan
    concordant, discordant, tied_y = _concordance_counts_kernel(y_true, y_pred)
    comparable = concordant + discordant + tied_y
    if comparable <= 0.0:
        return np.nan
    return float((concordant + 0.5 * tied_y) / comparable)
