"""Spatial kNN aggregator features.

For each row in a query set, find the ``k`` nearest reference rows in
2-D / 3-D / N-D Euclidean coordinate space and emit aggregate
statistics (median / IQR / std / mean) of an arbitrary label column.

Distinct from ``feature_engineering.transformer.compute_row_attention``:
that module attends in HIGH-DIM FEATURE space (per-row representation
attention); this one attends in PHYSICAL COORDINATE space (geo / lat-
long / wellbore XY / 3D point cloud).

Leak-safe by default: the reference pool is supplied separately from
the query pool, so callers can pass e.g. ``ref_df = full[is_train]``
and ``q_df = full`` to get per-row features computed against ONLY
training rows (no test labels leaking into engineered features).

Same-group filter: pass ``q_group_ids`` + ``ref_group_ids`` to exclude
ref rows that share a group with the query row (typical wellbore /
panel-data leak guard: don't let row i's neighbours include other rows
from the SAME well).

Bucketed kNN: pass ``q_bucket`` + ``ref_bucket`` to restrict
neighbours to the SAME bucket value as the query. Useful for
azimuth-binned spatial kNN (only neighbours within ~20deg azimuth).
"""

from __future__ import annotations

__all__ = [
    "knn_aggregate",
    "knn_within_bucket_aggregate",
    "local_density_features",
    "inverse_distance_weighted_aggregate",
    "knn_label_dispersion_features",
    "radius_aggregate",
    "knn_gradient_features",
]

import logging
from typing import Iterable, Optional, Sequence

import numpy as np

from ._safe_ratio import safe_div

logger = logging.getLogger(__name__)


_DEFAULT_AGG_FNS: tuple = ("median", "iqr", "std", "mean")


def _factorize_codes(values: np.ndarray) -> tuple:
    """Map a 1-D array of arbitrary labels to dense int codes [0, n_uniq).

    Returns ``(codes, uniques)``. Mirrors the value->code mapping that the
    per-row ``np.unique(row)`` loop used to derive implicitly; doing it once
    over the flattened neighbour matrix lets the count matrix be built in a
    single vectorized pass.
    """
    uniques, codes = np.unique(values, return_inverse=True)
    return codes.astype(np.intp, copy=False), uniques


def _row_count_entropy_majority(codes: np.ndarray, n_codes: int) -> tuple:
    """Vectorized per-row Shannon entropy + majority share over dense codes.

    ``codes`` is an ``(n_q, k)`` int matrix of bin/class codes in
    ``[0, n_codes)``. Builds the ``(n_q, n_codes)`` count matrix via
    ``np.add.at`` (one pass, no per-query Python loop), then reduces. Bit-
    identical to the prior per-row ``np.bincount`` / ``np.unique`` loop: same
    counts, same ``p = counts/sum``, same ``-sum(p_nz*log(p_nz))`` and
    ``p.max()`` per row.
    """
    n_q, k = codes.shape
    counts = np.zeros((n_q, n_codes), dtype=np.int64)
    rows = np.repeat(np.arange(n_q), k)
    np.add.at(counts, (rows, codes.ravel()), 1)
    totals = counts.sum(axis=1, keepdims=True)
    p = counts.astype(np.float64) / totals
    # entropy: -sum p*log(p) over nonzero p (0*log0 -> 0).
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    entropy = -plogp.sum(axis=1)
    majority = p.max(axis=1)
    return entropy, majority


def _resolve_aggs(values: np.ndarray, agg_fns: Iterable[str]) -> dict:
    """Apply each named aggregator to ``values`` (axis=1) and return a dict."""
    out: dict = {}
    for name in agg_fns:
        if name == "median":
            out[name] = np.median(values, axis=1)
        elif name == "mean":
            out[name] = values.mean(axis=1)
        elif name == "std":
            out[name] = values.std(axis=1, ddof=1) if values.shape[1] > 1 else np.zeros(values.shape[0])
        elif name == "iqr":
            q25 = np.percentile(values, 25, axis=1)
            q75 = np.percentile(values, 75, axis=1)
            out[name] = q75 - q25
        elif name == "min":
            out[name] = values.min(axis=1)
        elif name == "max":
            out[name] = values.max(axis=1)
        elif name == "p10":
            out[name] = np.percentile(values, 10, axis=1)
        elif name == "p90":
            out[name] = np.percentile(values, 90, axis=1)
        else:
            raise ValueError(f"unknown agg_fn={name!r}; allowed: " "{'median','mean','std','iqr','min','max','p10','p90'}")
    return out


def _finite_reference_pool(ref_coords: np.ndarray, ref_labels: np.ndarray, ref_group_ids: Optional[np.ndarray]) -> tuple:
    """Drop reference rows with a non-finite coordinate or label so the KDTree is built on a clean pool."""
    ref_finite_mask = np.isfinite(ref_coords).all(axis=1) & np.isfinite(ref_labels)
    if not ref_finite_mask.all():
        ref_coords = ref_coords[ref_finite_mask]
        ref_labels = ref_labels[ref_finite_mask]
        if ref_group_ids is not None:
            ref_group_ids = np.asarray(ref_group_ids)[ref_finite_mask]
    return ref_coords, ref_labels, ref_group_ids


def _group_filtered_neighbours(
    indices: np.ndarray,
    distances: np.ndarray,
    q_k: int,
    k: int,
    q_group_ids: np.ndarray,
    ref_group_ids: np.ndarray,
    ref_labels: np.ndarray,
    n_ref: int,
    caller: str = "knn_aggregate",
) -> tuple:
    """Keep each query's first ``k`` neighbours from a different group; return their labels, distances and validity mask."""
    q_group_ids = np.asarray(q_group_ids)
    ref_group_ids = np.asarray(ref_group_ids)
    # mask[i, j] = True iff neighbour j of query i belongs to a
    # different group than query i.
    same_group = ref_group_ids[indices] == q_group_ids[:, None]
    # Compact: for each row, take first k columns where same_group=False
    sorted_mask = np.where(same_group, np.iinfo(np.int64).max, np.arange(q_k))
    order = np.argsort(sorted_mask, axis=1)
    keep_idx = order[:, :k]
    compact_indices = np.take_along_axis(indices, keep_idx, axis=1)
    compact_dist = np.take_along_axis(distances, keep_idx, axis=1)
    compact_mask = ~np.take_along_axis(same_group, keep_idx, axis=1)
    # The overquery cap (q_k = min(ref pool, k*4+1)) is a heuristic sized for "typical" panel data
    # (1-5 same-group members). A query row whose own group is unusually dense can exhaust the
    # entire q_k candidate window with same-group hits, silently degrading that row's aggregates to
    # partial-k / all-NaN with no signal to the caller that the cap (not genuine data sparsity) was
    # the cause -- surface a count/warning so this is diagnosable instead of silent.
    n_valid = compact_mask.sum(axis=1)
    starved = (n_valid < k) & (q_k < n_ref)
    if starved.any():
        logger.warning(
            "%s: %d/%d query row(s) got fewer than k=%d valid (different-group) neighbours "
            "because the overquery cap q_k=%d was exhausted by same-group hits, not because the "
            "reference pool ran out; consider increasing k*4+1 for denser groups.",
            caller,
            int(starved.sum()),
            q_group_ids.shape[0],
            k,
            q_k,
        )
    # Where mask is False (no valid neighbour for that slot),
    # carry NaN; aggregators below handle NaN via np.nanmean / etc.
    labels_arr = np.where(
        compact_mask,
        ref_labels[compact_indices],
        np.nan,
    )
    return labels_arr, compact_dist, compact_mask


def _group_filtered_ring(
    indices: np.ndarray,
    distances: np.ndarray,
    k: int,
    q_group_ids: np.ndarray,
    ref_group_ids: np.ndarray,
    n_ref: int,
    caller: str,
) -> tuple:
    """Different-group ``k``-ring as ``(indices, distances, mask)``; slots without a valid different-group neighbour have ``mask`` False (audit 05-F4).

    Invalid index slots point at row 0 (safe to gather) and their distance is ``inf``; callers must honour ``mask``.
    """
    pos = np.arange(n_ref, dtype=np.float64)
    pos_arr, dist, mask = _group_filtered_neighbours(indices, distances, indices.shape[1], k, q_group_ids, ref_group_ids, pos, n_ref, caller=caller)
    ring_idx = np.where(mask, pos_arr, 0.0).astype(np.int64)
    return ring_idx, np.where(mask, dist, np.inf), mask


def _self_positions(finite_ref: np.ndarray) -> np.ndarray:
    """Position of each original row inside the finite-filtered reference pool (-1 for a row the filter dropped)."""
    mask = np.asarray(finite_ref, dtype=bool)
    return np.where(mask, np.cumsum(mask) - 1, -1)


def _drop_self_match(indices: np.ndarray, distances: np.ndarray, k: int, self_index: Optional[np.ndarray] = None) -> tuple:
    """Keep each query's ``k`` nearest neighbours after removing the query's own entry (audit 24-F9/24-F10, 05-F1).

    Used only when the query pool IS the reference pool. With ``self_index`` (the query row's position in the tree) the entry whose
    index equals it is dropped, so a coincident duplicate -- which KDTree may rank before the row itself -- keeps its place and the row's own
    label never stays in its ring. Without it, or when the row's own entry is absent from the ring, the first distance-0 entry is dropped.
    """
    is_zero = distances <= 0.0
    first_zero = is_zero & (np.cumsum(is_zero, axis=1) == 1)
    if self_index is not None:
        is_self = indices == np.asarray(self_index)[:, None]
        first_zero = np.where(is_self.any(axis=1)[:, None], is_self, first_zero)
    sorted_mask = np.where(first_zero, np.iinfo(np.int64).max, np.arange(distances.shape[1]))
    keep_idx = np.argsort(sorted_mask, axis=1)[:, :k]
    return np.take_along_axis(indices, keep_idx, axis=1), np.take_along_axis(distances, keep_idx, axis=1)


def _self_excluded_neighbours(
    indices: np.ndarray,
    distances: np.ndarray,
    q_k: int,
    k: int,
    query_is_ref: bool,
    ref_labels: np.ndarray,
    self_index: Optional[np.ndarray] = None,
) -> tuple:
    """Return each query's ``k`` nearest labels and distances, dropping the query's own entry when the query pool is the reference pool."""
    # Removal applies ONLY when the query pool really is the reference pool: a distance-0 hit is otherwise a genuine coincident neighbour
    # (one address, several entities) and dropping it would shift the k-ring outward.
    if query_is_ref:
        compact_indices, compact_dist = _drop_self_match(indices, distances, k, self_index)
    else:
        compact_indices = indices[:, :k]
        compact_dist = distances[:, :k]
    return ref_labels[compact_indices], compact_dist


def _group_aware_aggregates(
    labels_arr: np.ndarray,
    agg_fns: Iterable[str],
    distance_weighted: bool,
    compact_dist: np.ndarray,
    weight_eps: float,
) -> dict:
    """NaN-aware aggregates over group-filtered neighbour labels, where NaN marks a slot with no valid neighbour."""
    out_aggs: dict = {}
    for name in agg_fns:
        if name == "median":
            out_aggs[name] = np.nanmedian(labels_arr, axis=1)
        elif name == "mean":
            if distance_weighted:
                w = 1.0 / (compact_dist + weight_eps)
                w = np.where(np.isfinite(labels_arr), w, 0.0)
                out_aggs[name] = safe_div((np.where(np.isfinite(labels_arr), labels_arr, 0.0) * w).sum(axis=1), w.sum(axis=1))
            else:
                out_aggs[name] = np.nanmean(labels_arr, axis=1)
        elif name == "std":
            out_aggs[name] = np.nanstd(labels_arr, axis=1, ddof=1)
        elif name == "iqr":
            q25 = np.nanpercentile(labels_arr, 25, axis=1)
            q75 = np.nanpercentile(labels_arr, 75, axis=1)
            out_aggs[name] = q75 - q25
        elif name == "min":
            out_aggs[name] = np.nanmin(labels_arr, axis=1)
        elif name == "max":
            out_aggs[name] = np.nanmax(labels_arr, axis=1)
        elif name == "p10":
            out_aggs[name] = np.nanpercentile(labels_arr, 10, axis=1)
        elif name == "p90":
            out_aggs[name] = np.nanpercentile(labels_arr, 90, axis=1)
        else:
            raise ValueError(f"unknown agg_fn={name!r}")
    return out_aggs


def knn_aggregate(
    query_coords: np.ndarray,
    ref_coords: np.ndarray,
    ref_labels: np.ndarray,
    *,
    k: int = 10,
    agg_fns: Sequence[str] = _DEFAULT_AGG_FNS,
    q_group_ids: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    distance_weighted: bool = False,
    weight_eps: float = 1.0,
    leaf_size: int = 40,
    query_is_ref: Optional[bool] = None,
) -> dict:
    """For each query row, aggregate ``ref_labels`` over its k nearest neighbours.

    Parameters
    ----------
    query_coords
        ``(n_q, d)`` coordinate array (typically 2-D or 3-D).
    ref_coords
        ``(n_r, d)`` reference coordinates.
    ref_labels
        ``(n_r,)`` numeric labels (the value to aggregate over the
        neighbour ring). Non-finite entries are dropped from the ref
        pool BEFORE the KDTree build.
    k
        Neighbour count. The actual query asks for ``k + 1`` and skips
        the self-match if the same point appears in both pools (so
        ``query is ref`` is leak-safe by construction).
    query_is_ref
        Whether the query pool IS the reference pool, which is what makes
        the rank-0 self-match removal correct. ``None`` (the default)
        infers it by identity (``query_coords is ref_coords``). Pass it
        explicitly when the two arrays hold the same rows without being
        the same object. When it is False the removal is skipped, because
        a distance-0 hit is then a genuine coincident neighbour -- two
        different entities at one address, an ordinary condition in
        geocoded data -- and dropping it shifts the whole k-ring outward.
    agg_fns
        Iterable of aggregator names to compute. Default is the
        canonical four (median / iqr / std / mean).
    q_group_ids, ref_group_ids
        Per-row group identifiers. When BOTH supplied, neighbour
        candidates that share a group with the query row are EXCLUDED
        from the k-nearest selection. Use this for panel / clustered
        data where same-group rows leak.
    distance_weighted
        When True, aggregators use ``1 / (dist + weight_eps)`` weights
        instead of uniform. Currently only ``mean`` is weighted;
        median / IQR / std stay uniform (a weighted-median impl is
        future work).
    weight_eps
        Added to distance to avoid div-by-zero on coincident points.
    leaf_size
        sklearn KDTree leaf_size; default 40 matches sklearn default.

    Returns
    -------
    dict
        ``{agg_name: np.ndarray of shape (n_q,)}`` for every requested
        aggregator, plus ``"_nearest_distance": np.ndarray (n_q,)``
        (distance to k=1 neighbour after group filtering, for the
        common "nearest-neighbour distance" feature).
    """
    try:
        from sklearn.neighbors import KDTree
    except Exception as e:
        raise ImportError("knn_aggregate requires scikit-learn (KDTree). Install via " "`pip install scikit-learn`.") from e

    _query_is_ref = (query_coords is ref_coords) if query_is_ref is None else bool(query_is_ref)
    ref_coords = np.ascontiguousarray(ref_coords, dtype=np.float64)
    ref_labels = np.ascontiguousarray(ref_labels, dtype=np.float64)
    query_coords = np.ascontiguousarray(query_coords, dtype=np.float64)
    if ref_coords.shape[0] != ref_labels.shape[0]:
        raise ValueError(f"ref_coords rows {ref_coords.shape[0]} != ref_labels " f"len {ref_labels.shape[0]}")
    # Drop non-finite ref rows so KDTree gets a clean pool.
    self_index = _self_positions(np.isfinite(ref_coords).all(axis=1) & np.isfinite(ref_labels)) if _query_is_ref else None
    ref_coords, ref_labels, ref_group_ids = _finite_reference_pool(ref_coords, ref_labels, ref_group_ids)

    if ref_coords.shape[0] < k + 1:
        raise ValueError(f"need >= k+1 ({k + 1}) finite reference rows; got " f"{ref_coords.shape[0]}")

    tree = KDTree(ref_coords, leaf_size=leaf_size)

    # Decide query k. With group filtering we may need to overquery to
    # have enough usable neighbours after dropping same-group hits.
    q_k = k + 1
    if q_group_ids is not None and ref_group_ids is not None:
        # Cap overquery at the ref pool size; double k as the
        # heuristic safe budget for typical panel data (1-5 group
        # members on average).
        q_k = min(ref_coords.shape[0], k * 4 + 1)

    # Replace non-finite query coords with 0; we'll fill output with
    # NaN at the end for those rows. (KDTree.query rejects non-finite.)
    q_finite = np.isfinite(query_coords).all(axis=1)
    q_clean = np.where(np.isfinite(query_coords), query_coords, 0.0)
    distances, indices = tree.query(q_clean, k=q_k)

    if q_group_ids is not None and ref_group_ids is not None:
        labels_arr, compact_dist, compact_mask = _group_filtered_neighbours(
            indices, distances, q_k, k, q_group_ids, ref_group_ids, ref_labels, ref_coords.shape[0]
        )
    else:
        labels_arr, compact_dist = _self_excluded_neighbours(indices, distances, q_k, k, _query_is_ref, ref_labels, self_index)

    # Aggregate. Use nan-aware variants if same-group filter introduced NaN.
    if q_group_ids is not None:
        out_aggs = _group_aware_aggregates(labels_arr, agg_fns, distance_weighted, compact_dist, weight_eps)
        # Consistent with the aggregates above. A query row whose own group exhausts the whole q_k window has
        # correctly-NaN aggregates but was still handed `compact_dist[:, 0]` -- a SAME-group distance, i.e. a
        # within-group proximity value leaking into a column documented as group-filtered.
        out_aggs["_nearest_distance"] = np.where(compact_mask[:, 0], compact_dist[:, 0], np.nan)
    else:
        out_aggs = _resolve_aggs(labels_arr, agg_fns)
        if distance_weighted and "mean" in agg_fns:
            w = 1.0 / (compact_dist + weight_eps)
            out_aggs["mean"] = safe_div((labels_arr * w).sum(axis=1), w.sum(axis=1))
        out_aggs["_nearest_distance"] = compact_dist[:, 0]

    # Fill non-finite-query rows with NaN.
    if not q_finite.all():
        out_aggs = {k_: np.where(q_finite, v, np.nan) for k_, v in out_aggs.items()}
    return out_aggs


def _bucket_pool(tree_cls, ref_coords, ref_labels, ref_bucket, ref_group_ids, k):
    """One KDTree per ref bucket with at least ``k`` rows, plus each bucket's labels and group ids."""
    bucket_to_tree: dict = {}
    bucket_to_labels: dict = {}
    bucket_to_groups: dict = {}
    for b in np.unique(ref_bucket):
        mask = ref_bucket == b
        if mask.sum() < k:
            # Too few candidates to satisfy k-query; skip this bucket.
            continue
        bucket_to_tree[b] = tree_cls(ref_coords[mask])
        bucket_to_labels[b] = ref_labels[mask]
        if ref_group_ids is not None:
            bucket_to_groups[b] = ref_group_ids[mask]
    return bucket_to_tree, bucket_to_labels, bucket_to_groups


def _compact_bucket_neighbours(indices, distances, labels_b, ref_g_b, q_g_b, k):
    """Keep the first ``k`` neighbours per query that are not in the query's group; returns (labels, distances, use_nan)."""
    q_k = indices.shape[1]
    same_group = ref_g_b[indices] == q_g_b[:, None]
    sorted_mask = np.where(same_group, np.iinfo(np.int64).max, np.arange(q_k))
    order = np.argsort(sorted_mask, axis=1)
    keep_idx = order[:, :k]
    compact_indices = np.take_along_axis(indices, keep_idx, axis=1)
    compact_dist = np.take_along_axis(distances, keep_idx, axis=1)
    compact_mask = ~np.take_along_axis(same_group, keep_idx, axis=1)
    labels_arr = np.where(compact_mask, labels_b[compact_indices], np.nan)
    return labels_arr, compact_dist, True


def _bucket_agg(labels_arr, name, use_nan):
    """One aggregate over the per-query neighbour labels; NaN-aware when the group filter left gaps."""
    if name == "median":
        return np.nanmedian(labels_arr, axis=1) if use_nan else np.median(labels_arr, axis=1)
    if name == "mean":
        return np.nanmean(labels_arr, axis=1) if use_nan else labels_arr.mean(axis=1)
    if name == "std":
        return (
            np.nanstd(labels_arr, axis=1, ddof=1) if use_nan else labels_arr.std(axis=1, ddof=1) if labels_arr.shape[1] > 1 else np.zeros(labels_arr.shape[0])
        )
    if name == "iqr":
        q25 = np.nanpercentile(labels_arr, 25, axis=1) if use_nan else np.percentile(labels_arr, 25, axis=1)
        q75 = np.nanpercentile(labels_arr, 75, axis=1) if use_nan else np.percentile(labels_arr, 75, axis=1)
        return q75 - q25
    if name == "min":
        return np.nanmin(labels_arr, axis=1) if use_nan else labels_arr.min(axis=1)
    if name == "max":
        return np.nanmax(labels_arr, axis=1) if use_nan else labels_arr.max(axis=1)
    if name == "p10":
        return np.nanpercentile(labels_arr, 10, axis=1) if use_nan else np.percentile(labels_arr, 10, axis=1)
    if name == "p90":
        return np.nanpercentile(labels_arr, 90, axis=1) if use_nan else np.percentile(labels_arr, 90, axis=1)
    raise ValueError(f"agg_fn={name!r} not supported in bucket mode")


def knn_within_bucket_aggregate(
    query_coords: np.ndarray,
    ref_coords: np.ndarray,
    ref_labels: np.ndarray,
    *,
    q_bucket: np.ndarray,
    ref_bucket: np.ndarray,
    k: int = 5,
    agg_fns: Sequence[str] = _DEFAULT_AGG_FNS,
    q_group_ids: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
) -> dict:
    """kNN aggregator restricted to a per-row bucket match.

    For each query, only ref rows with ``ref_bucket == q_bucket`` are
    eligible as neighbours. Useful when the bucket encodes a categorical
    similarity dimension that geometric distance doesn't capture (e.g.
    azimuth bucket, formation label, season, customer segment).

    Builds one KDTree per unique bucket value (lazy on demand) so the
    per-query work stays sub-linear in ref size. Single-pass over the
    query array.

    Same group filter (``q_group_ids`` + ``ref_group_ids``) layers on top.
    """
    try:
        from sklearn.neighbors import KDTree
    except Exception as e:
        raise ImportError("knn_within_bucket_aggregate requires scikit-learn") from e

    query_is_ref = query_coords is ref_coords  # identity must be read before any copy (audit 24-F10)
    ref_coords = np.ascontiguousarray(ref_coords, dtype=np.float64)
    ref_labels = np.ascontiguousarray(ref_labels, dtype=np.float64)
    query_coords = np.ascontiguousarray(query_coords, dtype=np.float64)
    q_bucket = np.asarray(q_bucket)
    ref_bucket = np.asarray(ref_bucket)

    if ref_coords.shape[0] != len(ref_bucket):
        raise ValueError("ref_coords / ref_bucket length mismatch")
    if query_coords.shape[0] != len(q_bucket):
        raise ValueError("query_coords / q_bucket length mismatch")

    # Drop non-finite refs
    ref_finite = np.isfinite(ref_coords).all(axis=1) & np.isfinite(ref_labels)
    ref_coords = ref_coords[ref_finite]
    ref_labels = ref_labels[ref_finite]
    ref_bucket = ref_bucket[ref_finite]
    if ref_group_ids is not None:
        ref_group_ids = np.asarray(ref_group_ids)[ref_finite]

    n_q = query_coords.shape[0]

    # Pre-bucket the ref pool. For each bucket value -> KDTree + label
    # subset + group_ids subset.
    bucket_to_tree, bucket_to_labels, bucket_to_groups = _bucket_pool(KDTree, ref_coords, ref_labels, ref_bucket, ref_group_ids, k)

    out_aggs: dict = {name: np.full(n_q, np.nan, dtype=np.float64) for name in agg_fns}
    out_aggs["_nearest_distance"] = np.full(n_q, np.nan, dtype=np.float64)

    # Iterate unique query buckets so we batch tree.query within bucket.
    for b in np.unique(q_bucket):
        q_idx = np.where(q_bucket == b)[0]
        if b not in bucket_to_tree:
            continue
        tree = bucket_to_tree[b]
        labels_b = bucket_to_labels[b]
        n_ref_b = labels_b.size
        q_k = min(n_ref_b, k + 1)
        q_clean = np.where(
            np.isfinite(query_coords[q_idx]),
            query_coords[q_idx], 0.0,
        )
        distances, indices = tree.query(q_clean, k=q_k)
        if q_group_ids is not None and b in bucket_to_groups:
            labels_arr, compact_dist, use_nan = _compact_bucket_neighbours(
                indices, distances, labels_b, bucket_to_groups[b], np.asarray(q_group_ids)[q_idx], k,
            )
        else:
            if query_is_ref:
                compact_indices, compact_dist = _drop_self_match(indices, distances, k)
            else:
                compact_indices = indices[:, :k]
                compact_dist = distances[:, :k]
            labels_arr = labels_b[compact_indices]
            use_nan = False
        for name in agg_fns:
            out_aggs[name][q_idx] = _bucket_agg(labels_arr, name, use_nan)
        out_aggs["_nearest_distance"][q_idx] = compact_dist[:, 0]
    return out_aggs


def local_density_features(
    q_coords: np.ndarray,
    ref_coords: np.ndarray,
    *,
    k: int = 10,
    q_group_ids: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    leaf_size: int = 40,
) -> dict:
    """Distance / density features computed FROM neighbour distances only.

    Returns dict with:
    * ``dist_to_kth`` — distance to the k-th nearest neighbour
    * ``dist_median`` — median pairwise distance to k neighbours
    * ``dist_iqr`` — IQR of distances to k neighbours
    * ``local_density`` — ``k / (pi * dist_to_kth^d)`` (d-dim ball
      density estimator)

    Free-lunch outlier signal and a sparse/dense submarket detector
    — no label dependency. Used in real estate (regime by density),
    epidemiology (population proxy), panel data (cluster size for
    hierarchical effects).
    """
    try:
        from sklearn.neighbors import KDTree
    except Exception as e:
        raise ImportError("local_density_features requires scikit-learn") from e
    query_is_ref = q_coords is ref_coords  # read before any copy (audit 24-F23)
    ref = np.ascontiguousarray(ref_coords, dtype=np.float64)
    q = np.ascontiguousarray(q_coords, dtype=np.float64)
    if q.ndim != 2 or ref.ndim != 2 or q.shape[1] != ref.shape[1]:
        raise ValueError("q_coords / ref_coords must both be 2-D with matching d")
    d = ref.shape[1]
    finite_ref = np.asarray(np.isfinite(ref).all(axis=1))
    ref = ref[finite_ref]
    if ref_group_ids is not None:
        ref_group_ids = np.asarray(ref_group_ids)[finite_ref]
    if ref.shape[0] < k + 1:
        raise ValueError(f"need >= k+1 ({k+1}) finite refs; got {ref.shape[0]}")
    _self_idx = _self_positions(finite_ref)
    tree = KDTree(ref, leaf_size=leaf_size)
    q_clean = np.where(np.isfinite(q), q, 0.0)
    q_k = k + 1  # overwritten below (overquery to k*4+1) when group filtering is active
    if q_group_ids is not None and ref_group_ids is not None:
        # overquery to filter same-group
        q_k = min(ref.shape[0], k * 4 + 1)
    distances, indices = tree.query(q_clean, k=min(q_k, ref.shape[0]))
    if q_group_ids is not None and ref_group_ids is not None:
        q_group_ids = np.asarray(q_group_ids)
        ref_group_ids = np.asarray(ref_group_ids)
        _, compact_dist, ring_mask = _group_filtered_ring(indices, distances, k, q_group_ids, ref_group_ids, ref.shape[0], "local_density_features")
        compact_dist = np.where(ring_mask, compact_dist, np.nan)
    elif query_is_ref:
        # The self distance 0 is one of the k distances: drop it, so dist_to_kth is the k-th OTHER point (audit 24-F23).
        _, compact_dist = _drop_self_match(indices, distances, k, _self_idx)
    else:
        compact_dist = distances[:, :k]

    # A row whose different-group ring is short has NaN slots: its features are NaN, not a ring silently mixing in same-group points (05-F4).
    short_ring = np.isnan(compact_dist).any(axis=1)
    dist_to_kth = compact_dist[:, -1]
    with np.errstate(invalid="ignore"):
        dist_median = np.where(short_ring, np.nan, np.median(compact_dist, axis=1))
        q25 = np.where(short_ring, np.nan, np.quantile(compact_dist, 0.25, axis=1))
        q75 = np.where(short_ring, np.nan, np.quantile(compact_dist, 0.75, axis=1))
    dist_iqr = q75 - q25
    # d-dim ball volume up to constant: density = k / r^d (drop the
    # pi/Gamma constant; it's the same for every row -> meaningless to ML).
    # The denominator is clamped, not padded. An additive `+ 1e-12` is an ABSOLUTE floor under a quantity whose
    # scale is arbitrary: r^d falls off geometrically in d, so at d=8 and r=0.01 the true 1e17 came back as
    # 9.999e12 -- every dense row saturating onto the same value and the feature losing all variation exactly
    # where it carries the most signal. Clamping to the smallest positive normal instead engages only once r^d
    # has genuinely underflowed (duplicate points, or coordinates that were non-finite and got mapped to the
    # origin above), and leaves every representable denominator untouched. Such a row's density is unbounded in
    # this model, so it saturates at the largest finite double rather than becoming an `inf` that no downstream
    # estimator accepts -- still the largest value in the column, which is what it should be.
    _finfo = np.finfo(np.float64)
    _rd = np.asarray(dist_to_kth, dtype=np.float64) ** d
    local_density = np.minimum(float(k) / np.maximum(_rd, _finfo.tiny), _finfo.max)
    return {
        "dist_to_kth": dist_to_kth,
        "dist_median": dist_median,
        "dist_iqr": dist_iqr,
        "local_density": local_density,
    }


def inverse_distance_weighted_aggregate(
    q_coords: np.ndarray,
    ref_coords: np.ndarray,
    ref_labels: np.ndarray,
    *,
    k: int = 10,
    power: float = 2.0,
    q_group_ids: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
) -> dict:
    """IDW (inverse-distance-weighted) interpolation as a feature.

    Geostat classic; dominates uniform-mean kNN when distance carries
    decay information. Returns dict with:
    * ``idw`` — IDW estimate (weights ``1 / dist^power``)
    * ``idw_loo_residual`` — leave-one-out residual of the closest
      neighbour (cheap uncertainty surrogate without kriging variance)

    Use cases: weather (temp/precip from station network — IDW is the
    operational baseline), real estate (price-per-sqft from comps with
    distance decay), epi (incidence smoothing across reporting units).
    """
    try:
        from sklearn.neighbors import KDTree
    except Exception as e:
        raise ImportError("inverse_distance_weighted_aggregate requires scikit-learn") from e
    query_is_ref = q_coords is ref_coords  # read before any copy (audit 24-F9)
    ref = np.ascontiguousarray(ref_coords, dtype=np.float64)
    q = np.ascontiguousarray(q_coords, dtype=np.float64)
    labels = np.ascontiguousarray(ref_labels, dtype=np.float64)
    finite_ref = np.isfinite(ref).all(axis=1) & np.isfinite(labels)
    ref = ref[finite_ref]
    labels = labels[finite_ref]
    if ref_group_ids is not None:
        ref_group_ids = np.asarray(ref_group_ids)[finite_ref]
    if ref.shape[0] < k + 1:
        raise ValueError(f"need >= k+1 finite refs; got {ref.shape[0]}")
    _self_idx = _self_positions(finite_ref)
    tree = KDTree(ref)
    q_clean = np.where(np.isfinite(q), q, 0.0)
    q_k = (k * 4 + 1) if (q_group_ids is not None and ref_group_ids is not None) else (k + 1)
    distances, indices = tree.query(q_clean, k=min(q_k, ref.shape[0]))
    if q_group_ids is not None and ref_group_ids is not None:
        q_group_ids = np.asarray(q_group_ids)
        ref_group_ids = np.asarray(ref_group_ids)
        compact_indices, compact_dist, ring_mask = _group_filtered_ring(
            indices, distances, k, q_group_ids, ref_group_ids, ref.shape[0], "inverse_distance_weighted_aggregate"
        )
    elif query_is_ref:
        compact_indices, compact_dist = _drop_self_match(indices, distances, k, _self_idx)
        ring_mask = np.ones(compact_dist.shape, dtype=bool)
    else:
        compact_indices = indices[:, :k]
        compact_dist = distances[:, :k]
        ring_mask = np.ones(compact_dist.shape, dtype=bool)
    # No additive epsilon on the denominator. `d**power` falls off geometrically, so a fixed 1e-12 stops
    # being negligible at entirely ordinary distances -- at power=4 it already dominates by d=1e-3 -- and it
    # does so UNEVENLY across a row, which is what corrupts inverse-distance weighting: near neighbours whose
    # d**power sits below the pad all collapse onto the same weight while farther ones keep theirs.
    # Dividing by the row's own nearest distance first is exact (the common row factor cancels in the
    # normalisation below), lands every weight in (0, 1], and cannot overflow.
    # Slots with no valid different-group neighbour (ring_mask False, distance inf) get weight 0; a row with none at all is NaN (audit 05-F4).
    no_valid = ~ring_mask.any(axis=1)
    _dmin = np.where(no_valid[:, None], 1.0, compact_dist.min(axis=1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.divide(_dmin, compact_dist, out=np.zeros_like(compact_dist), where=(compact_dist > 0.0) & ring_mask) ** power
    # A row containing a coincident reference point: the limit of 1/d^p puts all the mass on that point.
    weights = np.where(_dmin == 0.0, (compact_dist == 0.0).astype(np.float64), weights)
    weights = np.where(ring_mask, weights, 0.0)
    weights = np.where(no_valid[:, None], 1.0, weights)
    # Strictly positive by construction -- every row has at least one weight equal to 1 -- so no pad is needed.
    w_sum = weights.sum(axis=1, keepdims=True)
    weights_norm = weights / w_sum
    label_arr = labels[compact_indices]
    idw = (label_arr * weights_norm).sum(axis=1)
    # Leave-one-out residual: predict from neighbours 1..k-1 (drop the
    # nearest), compare to the nearest's label.
    if k >= 2:
        loo_w = weights[:, 1:]
        # The slice can be all-zero only when the nearest neighbour was the sole coincident point; fall back
        # to a uniform vote there rather than padding, which would otherwise divide by zero.
        loo_sum = loo_w.sum(axis=1, keepdims=True)
        _degenerate = loo_sum <= 0.0
        _uniform = ring_mask[:, 1:].astype(np.float64)
        loo_w = np.where(_degenerate, _uniform, loo_w)
        loo_sum = np.where(_degenerate, np.maximum(_uniform.sum(axis=1, keepdims=True), 1.0), loo_sum)
        loo_pred = (label_arr[:, 1:] * (loo_w / loo_sum)).sum(axis=1)
        loo_residual = label_arr[:, 0] - loo_pred
        loo_residual = np.where(ring_mask[:, 0] & ring_mask[:, 1:].any(axis=1), loo_residual, np.nan)
    else:
        loo_residual = np.full(q.shape[0], np.nan, dtype=np.float64)
    idw = np.where(no_valid, np.nan, idw)
    return {"idw": idw, "idw_loo_residual": loo_residual}


def knn_label_dispersion_features(
    q_coords: np.ndarray,
    ref_coords: np.ndarray,
    ref_labels: np.ndarray,
    *,
    k: int = 10,
    task: str = "regression",
    q_group_ids: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    n_bins: int = 8,
) -> dict:
    """Label-uncertainty signals over the kNN ring.

    Returns dict with:
    * ``local_label_entropy`` — Shannon entropy of the (binned for
      regression / class-frequency for classification) neighbour labels.
    * ``local_disagreement_ratio`` — fraction of neighbours on the
      opposite side of the GLOBAL median (regression) / fraction of
      neighbours with NON-majority class (classification).
    * ``local_majority_share`` — largest fraction in any bin / class.

    Cheap regime detector: stable submarket vs heterogeneous boundary.
    """
    query_is_ref = q_coords is ref_coords  # read before any copy (audit 24-F9)
    if task not in {"regression", "classification"}:
        raise ValueError(f"task={task!r}")
    try:
        from sklearn.neighbors import KDTree
    except Exception as e:
        raise ImportError("knn_label_dispersion_features requires scikit-learn") from e
    ref = np.ascontiguousarray(ref_coords, dtype=np.float64)
    q = np.ascontiguousarray(q_coords, dtype=np.float64)
    if task == "regression":
        labels = np.ascontiguousarray(ref_labels, dtype=np.float64)
        finite_ref = np.isfinite(ref).all(axis=1) & np.isfinite(labels)
        global_median = float(np.median(labels[np.isfinite(labels)]))
    else:
        labels = np.asarray(ref_labels)
        finite_ref = np.asarray(np.isfinite(ref).all(axis=1))
    ref = ref[finite_ref]
    labels = labels[finite_ref]
    if ref_group_ids is not None:
        ref_group_ids = np.asarray(ref_group_ids)[finite_ref]
    _self_idx = _self_positions(finite_ref)
    tree = KDTree(ref)
    q_clean = np.where(np.isfinite(q), q, 0.0)
    q_k = (k * 4 + 1) if (q_group_ids is not None and ref_group_ids is not None) else (k + 1)
    distances, indices = tree.query(q_clean, k=min(q_k, ref.shape[0]))
    if q_group_ids is not None and ref_group_ids is not None:
        q_group_ids = np.asarray(q_group_ids)
        ref_group_ids = np.asarray(ref_group_ids)
        compact_indices, _, ring_mask = _group_filtered_ring(indices, distances, k, q_group_ids, ref_group_ids, ref.shape[0], "knn_label_dispersion_features")
        short_ring = ~ring_mask.all(axis=1)
    elif query_is_ref:
        compact_indices, _ = _drop_self_match(indices, distances, k, _self_idx)
    else:
        compact_indices = indices[:, :k]
    if not (q_group_ids is not None and ref_group_ids is not None):
        short_ring = np.zeros(compact_indices.shape[0], dtype=bool)
    label_arr = labels[compact_indices]

    n_q = q.shape[0]
    entropy = np.full(n_q, np.nan, dtype=np.float64)
    disagreement = np.full(n_q, np.nan, dtype=np.float64)
    majority_share = np.full(n_q, np.nan, dtype=np.float64)

    if task == "regression":
        # Quantile-bin globally for stability.
        finite_lab = labels[np.isfinite(labels)]
        if finite_lab.size > 0:
            edges = np.quantile(finite_lab, np.linspace(0, 1, n_bins + 1))
            edges = np.unique(edges)
            if edges.size >= 2:
                # Per-row binned histogram, vectorized: searchsorted gives dense
                # bin codes in [0, n_codes), and np.add.at builds the full
                # (n_q, n_codes) count matrix in one pass (replaces the per-row
                # np.bincount Python loop).
                binned = np.searchsorted(edges[1:-1], label_arr, side="right")
                n_codes = max(2, edges.size - 1)
                ent, maj = _row_count_entropy_majority(binned, n_codes)
                entropy[:] = ent
                majority_share[:] = maj
                # Disagreement: fraction of neighbour labels on opposite side
                # of the global median.
                opp = (label_arr > global_median) != (label_arr[:, :1] > global_median)
                disagreement = opp.mean(axis=1)
    else:
        # Classification: per-row class fraction, vectorized. Factorize the kNN
        # label values to dense codes, then build the (n_q, n_codes) count matrix
        # with np.add.at (replaces the per-row np.unique Python loop).
        flat_codes, _ = _factorize_codes(label_arr.reshape(-1))
        codes = flat_codes.reshape(label_arr.shape)
        n_codes = int(codes.max()) + 1 if codes.size else 1
        entropy[:], majority_share[:] = _row_count_entropy_majority(codes, n_codes)
        # Disagreement: fraction NOT equal to nearest neighbour's label.
        disagreement = (label_arr != label_arr[:, :1]).mean(axis=1)
    # A short different-group ring (same-group points would otherwise fill it) yields NaN, never a silently group-contaminated value (05-F4).
    entropy = np.where(short_ring, np.nan, entropy)
    disagreement = np.where(short_ring, np.nan, disagreement)
    majority_share = np.where(short_ring, np.nan, majority_share)
    return {
        "local_label_entropy": entropy,
        "local_disagreement_ratio": disagreement,
        "local_majority_share": majority_share,
    }


def radius_aggregate(
    q_coords: np.ndarray,
    ref_coords: np.ndarray,
    ref_labels: np.ndarray,
    *,
    radius: float,
    min_count: int = 3,
    q_group_ids: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
    query_is_ref: Optional[bool] = None,
) -> dict:
    """Fixed-radius (not fixed-k) neighbour aggregator.

    ``query_is_ref`` (default: ``q_coords is ref_coords``) removes each row's own entry from its ball so train-time features match serve-time
    ones (audit 05-F3).

    Returns dict with:
    * ``n_within_r`` — count of ref points inside radius
    * ``mean_within_r`` / ``median_within_r`` — label aggregators (NaN
      where ``n_within_r < min_count``)

    Use cases: regulatory "comps within X miles", contact-tracing
    catchment, station-network averaging where station density varies.
    Distinct from kNN aggregator which masks density variation.
    """
    try:
        from sklearn.neighbors import KDTree
    except Exception as e:
        raise ImportError("radius_aggregate requires scikit-learn") from e
    _query_is_ref = (q_coords is ref_coords) if query_is_ref is None else bool(query_is_ref)  # identity read before any copy
    ref = np.ascontiguousarray(ref_coords, dtype=np.float64)
    q = np.ascontiguousarray(q_coords, dtype=np.float64)
    labels = np.ascontiguousarray(ref_labels, dtype=np.float64)
    finite_ref = np.isfinite(ref).all(axis=1) & np.isfinite(labels)
    self_pos = _self_positions(finite_ref) if _query_is_ref else None
    ref = ref[finite_ref]
    labels = labels[finite_ref]
    if ref_group_ids is not None:
        ref_group_ids = np.asarray(ref_group_ids)[finite_ref]
    if ref.shape[0] == 0:
        raise ValueError("ref pool is empty after non-finite filtering")
    tree = KDTree(ref)
    q_clean = np.where(np.isfinite(q), q, 0.0)
    idx_per_row = tree.query_radius(q_clean, r=radius)
    n_q = q.shape[0]
    n_within = np.zeros(n_q, dtype=np.float64)
    mean_in = np.full(n_q, np.nan, dtype=np.float64)
    median_in = np.full(n_q, np.nan, dtype=np.float64)
    for i, ids in enumerate(idx_per_row):
        if self_pos is not None and ids.size:
            ids = ids[ids != self_pos[i]]
        if ids.size == 0:
            continue
        if q_group_ids is not None and ref_group_ids is not None:
            mask = ref_group_ids[ids] != np.asarray(q_group_ids)[i]
            ids = ids[mask]
        n_within[i] = float(ids.size)
        if ids.size >= min_count:
            lab = labels[ids]
            mean_in[i] = float(lab.mean())
            median_in[i] = float(np.median(lab))
    return {
        "n_within_r": n_within,
        "mean_within_r": mean_in,
        "median_within_r": median_in,
    }


def knn_gradient_features(
    q_coords: np.ndarray,
    ref_coords: np.ndarray,
    ref_labels: np.ndarray,
    *,
    k: int = 20,
    q_group_ids: Optional[np.ndarray] = None,
    ref_group_ids: Optional[np.ndarray] = None,
) -> dict:
    """Local linear gradient via WLS fit on the kNN ring.

    Fit ``label ~ 1 + dx_1 + dx_2 + ... + dx_d`` over the k nearest
    reference rows (weights ``1 / (dist + eps)``). Emits:
    * ``grad_norm`` — magnitude of gradient vector
    * ``grad_axis_0``, ``grad_axis_1``, ... — per-axis slopes
    * ``wls_residual_std`` — std of fit residuals (local curvature)

    Use cases: real estate price gradient toward CBD/waterfront,
    weather temperature / pressure gradient (physically meaningful),
    epi incidence gradient = wavefront velocity proxy.

    Perf: the WLS solve is fully vectorised (batched einsum + one
    np.linalg.solve over all queries). After that the cost is the sklearn
    KDTree build + query, not the linear algebra. A GPU port is NOT added
    here on purpose: the batched solve is already sub-tenth-of-a-second,
    GPU KDTree (cuVS) has no Windows wheel, and H2D transfer of the
    (n_q, k, d+1) design tensor would eat any GPU-linalg win. The spatial
    kNN family stays CPU; the GPU axis lives in the batched-numerics
    kernels (joint_hist / mi) where it measurably wins.
    """
    try:
        from sklearn.neighbors import KDTree
    except Exception as e:
        raise ImportError("knn_gradient_features requires scikit-learn") from e
    query_is_ref = q_coords is ref_coords  # read before any copy (audit 24-F9)
    ref = np.ascontiguousarray(ref_coords, dtype=np.float64)
    q = np.ascontiguousarray(q_coords, dtype=np.float64)
    labels = np.ascontiguousarray(ref_labels, dtype=np.float64)
    d = ref.shape[1]
    finite_ref = np.isfinite(ref).all(axis=1) & np.isfinite(labels)
    ref = ref[finite_ref]; labels = labels[finite_ref]
    if ref_group_ids is not None:
        ref_group_ids = np.asarray(ref_group_ids)[finite_ref]
    if ref.shape[0] < k + 1:
        raise ValueError(f"need >= k+1 refs; got {ref.shape[0]}")
    _self_idx = _self_positions(finite_ref)
    tree = KDTree(ref)
    q_clean = np.where(np.isfinite(q), q, 0.0)
    q_k = (k * 4 + 1) if (q_group_ids is not None and ref_group_ids is not None) else (k + 1)
    distances, indices = tree.query(q_clean, k=min(q_k, ref.shape[0]))
    if q_group_ids is not None and ref_group_ids is not None:
        q_group_ids = np.asarray(q_group_ids)
        ref_group_ids = np.asarray(ref_group_ids)
        compact_indices, compact_dist, ring_mask = _group_filtered_ring(
            indices, distances, k, q_group_ids, ref_group_ids, ref.shape[0], "knn_gradient_features"
        )
        short_ring = ~ring_mask.all(axis=1)
        compact_dist = np.where(ring_mask, compact_dist, 0.0)
    elif query_is_ref:
        compact_indices, compact_dist = _drop_self_match(indices, distances, k, _self_idx)
    else:
        compact_indices = indices[:, :k]
        compact_dist = distances[:, :k]

    n_q = q.shape[0]
    grads = np.full((n_q, d), np.nan, dtype=np.float64)
    grad_norm = np.full(n_q, np.nan, dtype=np.float64)
    resid_std = np.full(n_q, np.nan, dtype=np.float64)

    # Batched weighted normal equations: build (n_q, k, d+1) design tensor,
    # batch-solve all queries at once. ~10-50x vs per-row Python loop.
    valid = np.isfinite(q).all(axis=1)
    if not (q_group_ids is not None and ref_group_ids is not None):
        short_ring = np.zeros(q.shape[0], dtype=bool)
    valid = valid & ~short_ring  # a short different-group ring is not a gradient estimate (audit 05-F4)
    # Non-finite query rows use the zero-filled coordinates, so no NaN reaches the batched SVD/solve (audit 24-F11);
    # those rows are forced onto the singular path below and their outputs stay NaN.
    x_diff_all = ref[compact_indices] - q_clean[:, None, :]
    y_all = labels[compact_indices]
    w_all = 1.0 / (compact_dist + 1.0)
    X_all = np.concatenate([np.ones((n_q, k, 1), dtype=np.float64), x_diff_all], axis=2)
    Wx = X_all * w_all[..., None]
    XtX = np.einsum("ijk,ijl->ikl", X_all, Wx)
    Xty = np.einsum("ijk,ij->ik", X_all, w_all * y_all)[:, :, None]
    eye = np.eye(d + 1, dtype=np.float64) * 1e-12
    XtX_reg = XtX + eye
    # np.linalg.solve on a stacked (n_q, d+1, d+1) batch raises LinAlgError for the ENTIRE batch if ANY
    # single query's design matrix is singular (e.g. duplicate/quantized reference coordinates collapsing
    # a neighborhood's direction) -- silently NaN-ing every OTHER query's gradient too. Even short of that
    # (the fixed 1e-12 ridge above already prevents an outright LinAlgError in most degenerate cases), a
    # rank-deficient neighborhood still solves "successfully" to a spurious near-zero gradient in the
    # collapsed direction, silently masking that no reliable local gradient exists there. Detect (near-)
    # singular matrices up front via their batched singular values -- a condition-number check is
    # scale-invariant (unlike a raw determinant threshold, which is not: det scales with the data's
    # coordinate/weight magnitude, so a fixed absolute cutoff would misfire on differently-scaled inputs).
    # Substitute a well-conditioned placeholder (identity) for just the flagged rows so the solve never
    # raises, then overwrite exactly those rows' betas with NaN afterward -- every other query still gets a
    # normal, fully-vectorized batched solve.
    sv = np.linalg.svd(XtX_reg, compute_uv=False)
    singular = (sv[:, -1] <= 0) | (sv[:, 0] / np.maximum(sv[:, -1], 1e-300) > 1e12) | ~valid
    if singular.any():
        XtX_reg = XtX_reg.copy()
        XtX_reg[singular] = np.eye(d + 1, dtype=np.float64)
    beta_all = np.linalg.solve(XtX_reg, Xty)[:, :, 0]
    if singular.any():
        beta_all[singular] = np.nan
    pred_all = np.einsum("ijk,ik->ij", X_all, beta_all)
    resid = y_all - pred_all
    if k > 1:
        rs = resid.std(axis=1, ddof=1)
    else:
        rs = np.zeros(n_q, dtype=np.float64)
    grads_all = beta_all[:, 1:]
    gn_all = np.linalg.norm(grads_all, axis=1)
    grads[valid] = grads_all[valid]
    grad_norm[valid] = gn_all[valid]
    resid_std[valid] = rs[valid]

    out = {
        "grad_norm": grad_norm,
        "wls_residual_std": resid_std,
    }
    for ax in range(d):
        out[f"grad_axis_{ax}"] = grads[:, ax]
    return out
