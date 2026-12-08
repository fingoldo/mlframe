"""Cross-fold anchor alignment shared by the anchor-attention transformers.

K-means anchors refit per OOF fold come out in an arbitrary order, so column ``a`` would mean a different cluster in every fold. Each fold's anchors are
Hungarian-matched (raw feature space) to reference anchors fitted once on the full train, so a column keeps its meaning across folds and in Mode B.
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ._squared_dists_shared import squared_dists as _squared_dists


def anchors_to_raw(anchors: np.ndarray, scaler: Optional[Any]) -> np.ndarray:
    """Express (possibly scaler-standardized) anchors in raw feature space."""
    if scaler is None:
        return np.asarray(anchors, dtype=np.float32)
    return np.asarray(scaler.inverse_transform(anchors), dtype=np.float32)


def alignment_permutation(anchors_raw: np.ndarray, reference_raw: np.ndarray) -> np.ndarray:
    """Hungarian permutation ``perm`` such that ``anchors_raw[perm[j]]`` is the anchor matched to reference anchor ``j``."""
    from scipy.optimize import linear_sum_assignment

    cost = _squared_dists(np.asarray(reference_raw, dtype=np.float32), np.asarray(anchors_raw, dtype=np.float32))
    _, col = linear_sum_assignment(np.nan_to_num(cost, nan=1e18))
    return np.asarray(col, dtype=np.intp)


def align_anchors(anchors: np.ndarray, reference_raw: np.ndarray, scaler: Optional[Any] = None) -> np.ndarray:
    """Reorder ``anchors`` (standardized by ``scaler`` when given) so row ``j`` is the cluster matching reference anchor ``j``."""
    return np.asarray(anchors[alignment_permutation(anchors_to_raw(anchors, scaler), reference_raw)])
