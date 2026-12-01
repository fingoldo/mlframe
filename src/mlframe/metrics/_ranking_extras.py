"""Additional learning-to-rank metrics.

Complements ``ranking.py`` (NDCG@k, MAP@k, MRR) with the next-most-cited
LTR scores.

Public API (re-exported from ``mlframe.metrics.core``):
    * ``dcg_at_k``                 - DCG@k (un-normalised gain)
    * ``expected_reciprocal_rank`` - ERR (Chapelle et al. 2009)
    * ``hit_at_k``                 - Hit@k (= Recall@k for single-relevant)
    * ``precision_at_k``           - Precision@k

All four take ``(y_true, y_score, group_ids)`` so they integrate with
the LTR suite's grouped-by-query evaluation. Each function aggregates
per-query (mean across queries) - this matches LightGBM / CatBoost LTR
training-loop semantics.
"""
from __future__ import annotations

from math import log2

from typing import Optional

import numpy as np
import numba

from ._numba_params import NUMBA_NJIT_PARAMS, _check_equal_length

# Fixed graded-relevance ceiling for ERR's gain map (2**rel - 1) / 2**max_grade.
# ERR is only comparable across queries / splits when every call uses the SAME
# max_grade: a per-call ``y_true.max()`` makes the gain normalisation depend on
# whichever max relevance happens to appear in that split's labels, so the same
# ranking scores differently on train vs test. We default to the canonical TREC
# 5-level relevance ceiling (labels 0..4 -> max_grade=4); callers with a
# different grade scale pass ``max_grade`` explicitly.
_DEFAULT_ERR_MAX_GRADE = 4.0


# ----- helpers -----


def _split_by_group(
    y_true: np.ndarray, y_score: np.ndarray, group_ids: np.ndarray,
):
    """Return list of (start, end) slices grouped by ``group_ids``.

    Assumes rows are SORTED by group_ids (the LTR-suite convention);
    if not we sort here and return the order so the caller can re-index.
    Implemented in pure-numpy because group counts are typically small
    (~thousands of queries x tens of docs).
    """
    # A group-id vector of another length yields boundaries that do not tile the rows (numba slice clamping hides it, the unsorted path IndexErrors).
    _check_equal_length(y_true, group_ids)
    n = y_true.shape[0]
    if n == 0:
        # Return a consistent 3-tuple so callers' ``boundaries, yt, ys = _split_by_group(...)``
        # unpack never raises on empty input; an empty boundaries array yields n_groups == -1
        # which the callers' ``n_groups <= 0 -> np.nan`` guard already handles.
        return np.empty(0, dtype=np.int64), y_true, y_score
    gids = np.ascontiguousarray(group_ids)
    if gids.dtype.kind not in "biuf":
        # string / object ids have no np.diff; their sorted-unique codes order the groups the same way
        gids = np.unique(gids, return_inverse=True)[1].reshape(-1)
    diffs = np.diff(gids)
    # LTR-suite convention: rows arrive pre-sorted by group_ids. A stable argsort of an already-sorted
    # array is exactly ``arange(n)``, so ``y_true[order]`` / ``y_score[order]`` are no-op copies and the
    # boundaries come straight from ``diff(gids)``. Detect that case with one O(n) monotonicity scan and
    # skip the O(n log n) argsort + two full gathers entirely -- bit-identical to the sorted slow path.
    # Compare, do not difference: np.diff wraps on unsigned ids, so ``diffs >= 0`` was always true (audit 25-F2).
    if n == 1 or (gids[1:] >= gids[:-1]).all():
        boundaries = np.concatenate((
            np.array([0]),
            np.nonzero(diffs)[0] + 1,
            np.array([n]),
        ))
        return boundaries, y_true, y_score
    # group boundaries via diff on the sorted gids.
    order = np.argsort(gids, kind="stable")
    sorted_gids = gids[order]
    yt = y_true[order]
    ys = y_score[order]
    # boundary indices
    boundaries = np.concatenate((
        np.array([0]),
        np.nonzero(np.diff(sorted_gids))[0] + 1,
        np.array([n]),
    ))
    return boundaries, yt, ys


# ----- Whole-batch group kernels -----
#
# The per-metric Python ``for g in range(n_groups)`` loops below each dispatch
# one single-group njit kernel per group. At n=200k with ~20k query groups that
# is ~20k Python->njit transitions per metric (each ~few-us dispatch + slice).
# These whole-batch kernels walk the ``boundaries`` array INTERNALLY in machine
# code, collapsing the per-group dispatch overhead into one call. Arithmetic per
# group is identical to the single-group kernels, so the averaged scalar is
# bit-identical to the per-group dispatch path.


@numba.njit(**NUMBA_NJIT_PARAMS)
def _dcg_batch_kernel(
    boundaries: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, k: int, exp_gain: bool,
):
    """Sum DCG@k over every group delimited by ``boundaries`` (CSR-style row offsets) in one njit call; returns (total, n_nonempty_groups) for the caller's mean."""
    n_groups = boundaries.shape[0] - 1
    total = 0.0
    counted = 0
    for g in range(n_groups):
        s = boundaries[g]
        e = boundaries[g + 1]
        if e - s == 0:
            continue
        total += _dcg_per_group_kernel(y_true[s:e], y_score[s:e], k, exp_gain)
        counted += 1
    return total, counted


@numba.njit(**NUMBA_NJIT_PARAMS)
def _err_batch_kernel(
    boundaries: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, k: int, max_grade: float,
):
    """Sum Expected Reciprocal Rank@k over every group delimited by ``boundaries`` in one njit call; returns (total, n_nonempty_groups) for the caller's mean."""
    n_groups = boundaries.shape[0] - 1
    total = 0.0
    counted = 0
    for g in range(n_groups):
        s = boundaries[g]
        e = boundaries[g + 1]
        if e - s == 0:
            continue
        total += _err_per_group_kernel(y_true[s:e], y_score[s:e], k, max_grade)
        counted += 1
    return total, counted


@numba.njit(**NUMBA_NJIT_PARAMS)
def _hit_batch_kernel(
    boundaries: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, k: int,
):
    """Sum Hit@k over every group delimited by ``boundaries`` in one njit call; returns (total, n_nonempty_groups) for the caller's mean."""
    n_groups = boundaries.shape[0] - 1
    total = 0.0
    counted = 0
    for g in range(n_groups):
        s = boundaries[g]
        e = boundaries[g + 1]
        if e - s == 0:
            continue
        total += _hit_at_k_per_group_kernel(y_true[s:e], y_score[s:e], k)
        counted += 1
    return total, counted


@numba.njit(**NUMBA_NJIT_PARAMS)
def _precision_batch_kernel(
    boundaries: np.ndarray, y_true: np.ndarray, y_score: np.ndarray, k: int,
):
    """Sum Precision@k over every group delimited by ``boundaries`` in one njit call; returns (total, n_nonempty_groups) for the caller's mean."""
    n_groups = boundaries.shape[0] - 1
    total = 0.0
    counted = 0
    for g in range(n_groups):
        s = boundaries[g]
        e = boundaries[g + 1]
        if e - s == 0:
            continue
        total += _precision_at_k_per_group_kernel(y_true[s:e], y_score[s:e], k)
        counted += 1
    return total, counted


# ----- DCG@k -----


@numba.njit(**NUMBA_NJIT_PARAMS)
def _dcg_per_group_kernel(
    y_true: np.ndarray, y_score: np.ndarray, k: int, exp_gain: bool,
) -> float:
    """Per-group DCG@k with exponential gain.

    DCG = sum_{i=1..k} (2^rel_i - 1) / log2(i + 1)    when exp_gain=True
    DCG = sum_{i=1..k} rel_i / log2(i + 1)            when exp_gain=False
    """
    n = y_true.shape[0]
    if n == 0:
        return 0.0
    # Stable sort so tied scores break by input order deterministically, matching the core ranking.py NDCG/MAP/MRR convention; otherwise the metric value is arbitrary under ties.
    order = np.argsort(-y_score, kind="mergesort")
    kk = k if k < n else n
    dcg = 0.0
    for i in range(kk):
        rel = y_true[order[i]]
        if exp_gain:
            gain = (2.0**rel) - 1.0
        else:
            gain = float(rel)
        dcg += gain / log2(i + 2.0)  # log2(rank + 1), rank starts at 1
    return dcg


def dcg_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_ids: np.ndarray,
    k: int = 10,
    exp_gain: bool = True,
) -> float:
    """Discounted Cumulative Gain at k, averaged across query groups.

    Unlike NDCG, NOT normalised by the ideal DCG - useful when comparing
    absolute relevance volumes across query sets. With ``exp_gain=True``
    (default) uses the (2^rel - 1) gain formula compatible with
    LightGBM / CatBoost LTR; with ``exp_gain=False`` uses linear gain
    (Burges 2005 variant 1).
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    yt = np.ascontiguousarray(y_true, dtype=np.float64)
    ys = np.ascontiguousarray(y_score, dtype=np.float64)
    if group_ids is None:
        # Treat as a single group.
        return float(_dcg_per_group_kernel(yt, ys, int(k), bool(exp_gain)))
    boundaries, yt_s, ys_s = _split_by_group(yt, ys, group_ids)
    n_groups = boundaries.shape[0] - 1
    if n_groups <= 0:
        return np.nan
    total, counted = _dcg_batch_kernel(boundaries, yt_s, ys_s, int(k), bool(exp_gain))
    return total / counted if counted > 0 else np.nan


# ----- ERR (Expected Reciprocal Rank) -----


@numba.njit(**NUMBA_NJIT_PARAMS)
def _err_per_group_kernel(
    y_true: np.ndarray, y_score: np.ndarray, k: int, max_grade: float,
) -> float:
    """Per-group ERR. Models cascade browsing: user inspects rank r with
    probability P(stop|seen) = R_r and stops, where R_r = (2^rel_r - 1) /
    (2^max_grade). ERR = sum_r (1/r) * R_r * prod_{j<r}(1 - R_j).
    """
    n = y_true.shape[0]
    if n == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")  # stable: deterministic tie-break by input order
    kk = k if k < n else n
    denom = 2.0**max_grade
    err = 0.0
    p_remain = 1.0  # probability that the user is still browsing
    for i in range(kk):
        rel = y_true[order[i]]
        R = ((2.0**rel) - 1.0) / denom
        err += p_remain * R / (i + 1.0)
        p_remain *= 1.0 - R
        if p_remain <= 0.0:
            break
    return err


def expected_reciprocal_rank(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_ids: np.ndarray,
    k: int = 10,
    max_grade: Optional[float] = None,
) -> float:
    """Expected Reciprocal Rank (Chapelle et al. 2009).

    Cascade user-model metric: higher rank => more weight, AND lower
    grades early stop probability mass earlier. ``max_grade`` defaults
    to a FIXED graded-relevance ceiling (``_DEFAULT_ERR_MAX_GRADE``, the
    canonical TREC 5-level scale) so ERR is comparable across queries and
    splits; pass it explicitly (it must be > 0) for a different grade scale. A per-call
    ``y_true.max()`` default would re-scale the gain map per split and make
    train/test ERR incomparable.
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    yt = np.ascontiguousarray(y_true, dtype=np.float64)
    ys = np.ascontiguousarray(y_score, dtype=np.float64)
    mg = float(max_grade) if max_grade is not None else _DEFAULT_ERR_MAX_GRADE
    if mg <= 0:
        raise ValueError(f"expected_reciprocal_rank: max_grade must be > 0, got {mg}")
    finite_labels = yt[np.isfinite(yt)]
    if finite_labels.size and float(finite_labels.min()) < 0:
        # A negative grade gives a negative stop probability, so the remain-probability product leaves [0, 1] (audit 25-F46).
        raise ValueError(f"expected_reciprocal_rank: a label ({float(finite_labels.min())}) is below 0; grades must be non-negative.")
    if finite_labels.size and float(finite_labels.max()) > mg:
        # R = (2^rel - 1) / 2^max_grade must stay below 1: above it the stop probability exceeds 1 and ERR leaves [0, 1].
        raise ValueError(f"expected_reciprocal_rank: a label ({float(finite_labels.max())}) is above max_grade ({mg}); pass max_grade= as the top of your grade scale.")
    if group_ids is None:
        return float(_err_per_group_kernel(yt, ys, int(k), mg))
    boundaries, yt_s, ys_s = _split_by_group(yt, ys, group_ids)
    n_groups = boundaries.shape[0] - 1
    if n_groups <= 0:
        return np.nan
    total, counted = _err_batch_kernel(boundaries, yt_s, ys_s, int(k), mg)
    return total / counted if counted > 0 else np.nan


# ----- Hit@k / Precision@k -----


@numba.njit(**NUMBA_NJIT_PARAMS)
def _hit_at_k_per_group_kernel(
    y_true: np.ndarray, y_score: np.ndarray, k: int,
) -> float:
    """1 if any of the top-k by score is relevant (y_true > 0), else 0."""
    n = y_true.shape[0]
    if n == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")  # stable: deterministic tie-break by input order
    kk = k if k < n else n
    for i in range(kk):
        if y_true[order[i]] > 0:
            return 1.0
    return 0.0


@numba.njit(**NUMBA_NJIT_PARAMS)
def _precision_at_k_per_group_kernel(
    y_true: np.ndarray, y_score: np.ndarray, k: int,
) -> float:
    """(# relevant in top-k) / k."""
    n = y_true.shape[0]
    if n == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")  # stable: deterministic tie-break by input order
    kk = k if k < n else n
    hits = 0
    for i in range(kk):
        if y_true[order[i]] > 0:
            hits += 1
    # Denominator is min(k, n): a query with fewer than k docs has no rank slots
    # beyond position n, so dividing by k would deflate its precision for missing
    # positions that cannot exist (a perfectly-ranked 3-doc query at k=10 would
    # otherwise score 0.3 instead of 1.0, dragging the per-query mean down and
    # making P@k incomparable across splits with different query-length mixes).
    return hits / kk


def hit_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_ids: np.ndarray,
    k: int = 10,
) -> float:
    """Hit@k averaged across queries: fraction of queries with at least
    one relevant doc in the top-k.
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    yt = np.ascontiguousarray(y_true, dtype=np.float64)
    ys = np.ascontiguousarray(y_score, dtype=np.float64)
    if group_ids is None:
        return float(_hit_at_k_per_group_kernel(yt, ys, int(k)))
    boundaries, yt_s, ys_s = _split_by_group(yt, ys, group_ids)
    n_groups = boundaries.shape[0] - 1
    if n_groups <= 0:
        return np.nan
    total, counted = _hit_batch_kernel(boundaries, yt_s, ys_s, int(k))
    return total / counted if counted > 0 else np.nan


def precision_at_k(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_ids: np.ndarray,
    k: int = 10,
) -> float:
    """Precision@k averaged across queries: (# relevant in top-k) / k.

    Differs from Hit@k: Hit@k saturates at 1.0 as soon as ONE relevant
    doc appears, Precision@k keeps counting.

    Tied scores are ranked by input row order (stable sort), so with ties the value depends on how rows are ordered inside a query;
    shuffle rows within queries first when the input order can correlate with relevance.
    """
    if k <= 0:
        raise ValueError(f"k must be >= 1, got {k}")
    yt = np.ascontiguousarray(y_true, dtype=np.float64)
    ys = np.ascontiguousarray(y_score, dtype=np.float64)
    if group_ids is None:
        return float(_precision_at_k_per_group_kernel(yt, ys, int(k)))
    boundaries, yt_s, ys_s = _split_by_group(yt, ys, group_ids)
    n_groups = boundaries.shape[0] - 1
    if n_groups <= 0:
        return np.nan
    total, counted = _precision_batch_kernel(boundaries, yt_s, ys_s, int(k))
    return total / counted if counted > 0 else np.nan
