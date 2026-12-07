"""Row-filtering shared by the binary-scorer builders.

``_finite_binary`` is imported by five modules (binary, the decile table, decision_curve, model_card,
model_comparison, split_comparison), so it lives in a neutral module: having it in ``binary.py`` made every
one of those an importer of the whole panel module, and made the carved decile table import its parent back.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np

from mlframe.utils.array_shape import size_of

logger = logging.getLogger(__name__)


def _finite_binary_filter(y_true, y_score) -> Tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Filter to finite scores and labels in {0, 1}; the one place the masking rule lives.

    Returns ``(y int8, score float64, n_dropped_total, bad_labels)`` where ``bad_labels`` holds every finite label outside {0, 1} (one entry per row)
    (the callers differ only in what they log about the dropped rows).
    """
    yt_f = np.asarray(np.asarray(y_true).ravel(), dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    label_finite = np.isfinite(yt_f)
    label_ok = label_finite & ((yt_f == 0.0) | (yt_f == 1.0))
    mask = np.isfinite(ys) & label_ok
    return yt_f[mask].astype(np.int8), ys[mask], int(mask.size - np.count_nonzero(mask)), yt_f[label_finite & ~label_ok]


def _finite_binary(y_true, y_score) -> Tuple[np.ndarray, np.ndarray]:
    """Return finite (y_true in {0,1}, y_score) pairs as int8 / float64 arrays.

    Non-finite scores and labels outside {0, 1} are dropped (the binary panels are one-vs-rest
    on the positive class), mirroring how the regression panels drop non-finite pairs up front.
    """
    yt, ys, _n_dropped, bad_labels = _finite_binary_filter(y_true, y_score)
    # Dropping an off-{0,1} label silently means a multiclass target passed here by mistake yields confident
    # binary curves computed on whatever subset happened to be 0 or 1 -- a plausible-looking chart about a
    # question nobody asked. Say how many went, and name the offending labels.
    if bad_labels.size:
        logger.warning(
            "binary charts: dropped %d of %d rows whose label is outside {0, 1} (saw %s). These panels are "
            "one-vs-rest on the positive class; pass a binarised target, or use the multiclass composer.",
            bad_labels.size, size_of(y_true), np.unique(bad_labels)[:5].tolist(),
        )
    return yt, ys


__all__ = ["_finite_binary", "_finite_binary_filter"]
