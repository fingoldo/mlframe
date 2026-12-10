"""Per-group AUC helpers for ``mlframe.metrics.core``.

Split out from ``core.py`` to keep that file below the 1k-line monolith
threshold. Behaviour preserved bit-for-bit; every moved symbol is
re-exported from ``core`` so existing
``from mlframe.metrics.core import fast_aucs_per_group`` (and the other
moved names) imports continue to work.

What lives here:
  - ``fast_aucs_per_group`` (naive per-group split-and-call)
  - ``fast_aucs_per_group_optimized`` (upfront filter + JIT inner loop)
  - ``compute_grouped_group_aucs`` (@njit kernel over pre-sorted data)
  - ``fast_numba_aucs_simple`` (@njit per-group ROC/PR AUC scan)
  - ``compute_mean_aucs_per_group`` (NaN-safe mean over the per-group dict)
"""
from __future__ import annotations

from typing import Any
from typing import Dict, Optional, Tuple

from itertools import repeat
import numpy as np
import numba

from ._numba_params import NUMBA_NJIT_PARAMS

# ``fast_numba_aucs`` lives in core.py (tied-score AUC scan used by the
# overall-AUC pre-pass). Lazy import inside the function bodies avoids a
# circular import: ``core`` re-exports the symbols below at the bottom of
# its module, so we must not import core eagerly.

from ._core_auc_brier import _argsort_desc_for_metrics, fast_numba_aucs as fast_numba_aucs_simple  # iter338 dispatcher
from ._auc_labels import _binary_labels_01, _has_nan_score
from ._numba_params import _check_equal_length


def fast_aucs_per_group(y_true: np.ndarray, y_score: np.ndarray, group_ids: np.ndarray) -> Tuple[float, float, Dict[int, Tuple[float, float]]]:
    """
    Compute overall AUCs and per-group AUCs efficiently.

    Args:
        y_true: binary 0/1 labels, one per row.
        y_score: predicted scores, one per row; higher means more likely positive.
        group_ids: integer group label per row.

    Returns:
        - Overall ROC AUC
        - Overall PR AUC
        - Dictionary mapping group_id -> (roc_auc, pr_auc)

    Dispatches to ``fast_aucs_per_group_optimized``: that twin filters degenerate
    (single-sample / single-class) groups up front and runs ONE numba boundary-walk
    over presorted data instead of the per-group ``group_ids == g`` mask + argsort
    loop here used to do. For every VALID group (>=2 samples, both classes) the AUCs
    are identical (same inner scan); only degenerate groups change -- they now emit
    ``(nan, nan)`` (AUC is undefined there) instead of the prior silent ``(0.0, 0.0)``,
    so ``compute_mean_aucs_per_group`` drops them from the mean rather than depressing
    it. The presort path is up to ~56x faster on fine-grained group_ids (bench
    ``_benchmarks/bench_fast_aucs_per_group_dispatch.py``).
    """
    roc_auc, pr_auc, group_auc_map = fast_aucs_per_group_optimized(y_true, y_score, group_ids)
    return float(roc_auc), float(pr_auc), dict(group_auc_map)


def fast_aucs_per_group_optimized(y_true: np.ndarray, y_score: np.ndarray, group_ids: Optional[np.ndarray] = None, return_order: bool = False, return_ks: bool = False) -> tuple[Any, ...]:
    """
    More memory-efficient version that groups data by group first.
    Better for cases with many groups and reasonable group sizes.

    Upfront filter: groups with <2 samples OR single-class y_true are NaN-
    bound by the underlying formula. We precompute per-group (count,
    pos_count) once, drop sample rows belonging to doomed groups before
    calling the numba inner loop, and emit the NaNs directly. On production
    workloads where 95 %+ of groups are single-sample (fine-grained
    group_ids), this slashes the per-group sort + iteration to only the
    valid-group subset.
    """
    from .core import fast_numba_aucs as _fast_numba_aucs
    if y_score.ndim == 2:
        y_score = y_score[:, -1]
    # Same entry checks as fast_aucs (audit 25-F10): a length mismatch reached the kernel unchecked, NaN ranked as the top score,
    # and labels were not normalised to {0, 1}.
    _check_equal_length(y_true, y_score)
    if _has_nan_score(y_score):
        raise ValueError("fast_aucs_per_group_optimized: y_score contains NaN; AUC is undefined (sklearn raises too)")
    y_true = _binary_labels_01(y_true)

    # Overall AUCs
    desc_score_indices = _argsort_desc_for_metrics(y_score)  # iter338 dispatcher
    ks_overall = None
    if return_ks:
        from ._core_auc_brier import fast_numba_aucs_with_ks as _fast_numba_aucs_with_ks
        # iter86: KS folds into the same desc-order AUC walk (no separate ascending re-scan). KS NaN stays NaN -> the report drops
        # the desc_order arg and recomputes via ks_statistic only on the degenerate single-class fallback path.
        overall_roc_auc, overall_pr_auc, _ks = _fast_numba_aucs_with_ks(y_true, y_score, np.ascontiguousarray(desc_score_indices))
        ks_overall = float(_ks)
    else:
        overall_roc_auc, overall_pr_auc = _fast_numba_aucs(y_true, y_score, desc_score_indices)

    # By group very efficiently
    if group_ids is not None:
        # One pass over (group_id -> sample count, pos_count). np.bincount is
        # ~2-3x faster than np.add.at for the pos-count accumulation.
        unique_groups, inverse, counts = np.unique(group_ids, return_inverse=True, return_counts=True)
        pos_counts = np.bincount(inverse, weights=y_true, minlength=len(unique_groups))
        valid_mask = (counts >= 2) & (pos_counts > 0) & (pos_counts < counts)

        # Emit NaN entries for all doomed groups up front -- preserves the
        # full output contract so downstream (compute_mean_aucs_per_group +
        # the >=50 % NaN warning below) sees the same dict keys as before.
        # One C-level construction instead of a Python loop per group (audit 25-F37).
        invalid_group_ids = unique_groups[~valid_mask]
        group_aucs: Dict[int, Tuple[float, float]] = dict(zip(invalid_group_ids.astype(np.int64).tolist(), repeat((np.nan, np.nan))))
        valid_group_aucs: Dict[int, Tuple[float, float]] = {}

        if valid_mask.any():
            # Mask samples belonging to valid groups only (typically 5 % of
            # input when single-sample granularity dominates) and pass the
            # subset to the JIT loop.
            sample_valid = valid_mask[inverse]
            sub_y_true = y_true[sample_valid]
            sub_y_score = y_score[sample_valid]
            sub_group_ids = group_ids[sample_valid]

            sort_indices = np.argsort(sub_group_ids)
            sorted_group_ids = sub_group_ids[sort_indices]
            sorted_y_true = sub_y_true[sort_indices]
            sorted_y_score = sub_y_score[sort_indices]

            valid_group_aucs = compute_grouped_group_aucs(sorted_group_ids, sorted_y_true, sorted_y_score)
            group_aucs.update(valid_group_aucs)

        # Observability preserved: log once per call when >=50 % of groups
        # collapsed to NaN, so operators still see "most of my group AUCs
        # are single-sample" without reading every entry.
        if group_aucs:
            n_total = len(group_aucs)
            # Every invalid group is NaN; only the valid groups can carry a NaN of their own, so count those alone (audit 25-F37).
            n_nan_roc = len(invalid_group_ids) + sum(1 for (r, _p) in valid_group_aucs.values() if np.isnan(r))
            if n_nan_roc and n_nan_roc * 2 >= n_total:
                import logging as _logging
                _logging.getLogger(__name__).warning(
                    "fast_aucs_per_group_optimized: %d / %d groups returned NaN ROC AUC "
                    "(single-class or single-sample). Per-group mean is built on %d "
                    "valid groups; likely causes: target imbalance concentrated in few "
                    "groups, or group_ids granularity too fine (many 1-sample groups).",
                    n_nan_roc, n_total, n_total - n_nan_roc,
                )
    else:
        group_aucs = {}

    if return_order and return_ks:
        return overall_roc_auc, overall_pr_auc, group_aucs, desc_score_indices, ks_overall
    if return_order:
        return overall_roc_auc, overall_pr_auc, group_aucs, desc_score_indices
    if return_ks:
        return overall_roc_auc, overall_pr_auc, group_aucs, ks_overall
    return overall_roc_auc, overall_pr_auc, group_aucs


@numba.njit(**NUMBA_NJIT_PARAMS)
def compute_grouped_group_aucs(sorted_group_ids: np.ndarray, sorted_y_true: np.ndarray, sorted_y_score: np.ndarray) -> Dict[int, Tuple[float, float]]:
    """
    Compute AUCs for each group from pre-sorted data.

    NOT parallelised. Benched against a ``parallel=True`` variant that pre-
    computes group boundaries + writes to per-thread arrays (avoiding Dict-
    write contention). Result: ``par/seq`` ratio 1.77-4.80x SLOWER than seq
    across (n_groups, avg_size) shapes from (100, 10) up to (100_000, 10).
    Reason: per-group work (argsort + AUC scan on 5-50 elements) is
    microseconds; numba prange thread-spawn overhead per iteration
    dominates. Bench preserved at
    ``src/mlframe/metrics/_benchmarks/bench_grouped_aucs_parallel.py``.
    """
    group_aucs: Dict[int, Tuple[float, float]] = {}
    n = len(sorted_group_ids)

    if n == 0:
        return group_aucs

    start_idx = 0
    current_group = sorted_group_ids[0]

    for i in range(1, n + 1):
        # Check if we've reached end or found a new group
        if i == n or sorted_group_ids[i] != current_group:
            end_idx = i
            group_size = end_idx - start_idx

            if group_size > 1:
                # Extract group data
                group_y_true = sorted_y_true[start_idx:end_idx]
                group_y_score = sorted_y_score[start_idx:end_idx]

                # Sort by score for this group.
                # numba @njit np.argsort accepts kind="mergesort" (stable
                # algorithm) but rejects kind="stable" (synonym alias).
                group_desc_indices = np.argsort(group_y_score, kind="mergesort")[::-1]  # stable sort

                # Compute AUCs for this group
                roc_auc, pr_auc = fast_numba_aucs_simple(group_y_true, group_y_score, group_desc_indices)
                group_aucs[int(current_group)] = (roc_auc, pr_auc)
            else:
                # Single-sample group: AUC is mathematically undefined.
                # Return NaN (not 0.0) so compute_mean_aucs_per_group's
                # NaN filter drops it from the mean. Previously (0.0, 0.0)
                # was treated as legitimate data and silently depressed
                # the mean AUC when a fold had many single-sample groups.
                group_aucs[int(current_group)] = (np.nan, np.nan)

            # Move to next group
            if i < n:
                start_idx = i
                current_group = sorted_group_ids[i]

    return group_aucs


def group_sizes_of(group_ids: Any) -> Optional[dict]:
    """``{group_id: n_rows}`` for ``compute_mean_aucs_per_group``'s row weighting; None when there are no group ids."""
    if group_ids is None:
        return None
    ids, counts = np.unique(np.asarray(group_ids), return_counts=True)
    return {(g.item() if hasattr(g, "item") else g): int(c) for g, c in zip(ids, counts)}


def compute_mean_aucs_per_group(group_aucs: dict, group_sizes: Optional[dict] = None) -> tuple:
    """NaN-safe mean of per-group (roc_auc, pr_auc) entries.

    With ``group_sizes`` (``{group_id: n_rows}``) the mean is weighted by each group's rows. Unweighted, a 4-row group
    whose AUC is 1.0 by luck offsets a 10,000-row group at 0.60 one for one, and the number printed next to the pooled
    AUC reads better than the model is. Groups missing from ``group_sizes`` get weight 0.
    """
    # items(), not keys() + getitem: ``group_aucs`` is often a numba typed dict with int32 keys, and re-indexing it
    # with the Python ints its own keys() yields triggers an int64->int32 cast warning per group.
    items = list(group_aucs.items())
    keys = [k for k, _ in items]
    group_roc_aucs = np.array([v[0] for _, v in items], dtype=np.float64)
    group_pr_aucs = np.array([v[1] for _, v in items], dtype=np.float64)
    weights = None if group_sizes is None else np.array([float(group_sizes.get(k, 0)) for k in keys], dtype=np.float64)

    def _mean(values):
        """Mean of the finite per-group values, weighted when weights are given; NaN when none is finite."""
        valid = ~np.isnan(values)
        if not np.any(valid):
            return np.nan
        if weights is None:
            return float(np.mean(values[valid]))
        w = weights[valid]
        return float(np.average(values[valid], weights=w)) if w.sum() > 0 else np.nan

    return _mean(group_roc_aucs), _mean(group_pr_aucs)
