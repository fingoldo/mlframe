"""Helpers of ``spatial.knn_within_bucket_aggregate``: per-bucket KDTree pool, group-filtered neighbour compaction and per-bucket aggregates.

Re-exported from :mod:`mlframe.feature_engineering.spatial`, so existing imports and patch targets keep working.
"""
from __future__ import annotations

import numpy as np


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


def _bucket_self_index(self_pos: np.ndarray, ref_bucket: np.ndarray, bucket, q_idx: np.ndarray) -> np.ndarray:
    """Bucket-local tree position of each query row's own reference entry (-1 when the row has none in this bucket's tree)."""
    members = np.flatnonzero(ref_bucket == bucket)
    own = np.asarray(self_pos)[q_idx]
    local = np.searchsorted(members, own)
    clipped = np.minimum(local, max(members.size - 1, 0))
    valid = (own >= 0) & (local < members.size) & (members[clipped] == own) if members.size else np.zeros(own.shape, dtype=bool)
    return np.where(valid, local, -1)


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
