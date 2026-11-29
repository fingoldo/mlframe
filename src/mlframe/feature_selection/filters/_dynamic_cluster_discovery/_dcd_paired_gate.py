"""Paired standard error of the aggregate-minus-anchor conditional MI, for the non-inferiority gate of the DCD swap.

The swap gate used to read ``rep_relevance > anchor_relevance`` on the two plug-in estimates. The aggregate of a cluster of noisy copies averages their noise, so its true relevance is the anchor's or a little
higher (a few percent when the anchor already carries most of the signal), and a plug-in estimate of that gap is smaller than its own sampling error at a few thousand rows: the gate was a coin flip (the swap
test frame at 4000 rows fired on three of six seeds with the aggregate 0.2373 against the anchor 0.2393). Both columns are scored on the SAME rows, so the error of their difference is the error of a paired
statistic, which a delete-one-fold jackknife measures directly: the gate then reads ``rep + z * se >= anchor`` with ``z`` the one-sided normal quantile of the swap level (the aggregate is not SIGNIFICANTLY worse than the anchor) and the permutation null stays
the significance test of the aggregate itself.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["paired_cmi_difference_se"]

#: rows of the subsample the jackknife runs on, and its folds; the standard error found there is scaled by sqrt(sub rows / rows) to the full sample.
_MAX_ROWS = 40_000
_FOLDS = 10


def paired_cmi_difference_se(data_with_rep: np.ndarray, nbins_with_rep: np.ndarray, rep_col: int, anchor_col: int, target: np.ndarray, z: np.ndarray, seed: int = 0) -> Optional[float]:
    """Jackknife standard error of ``I(rep; Y | Z) - I(anchor; Y | Z)`` at the full row count, or ``None`` when it cannot be measured (the caller keeps the strict gate)."""
    try:
        from ._dcd_member_rank_batch import batched_member_relevance

        n = int(data_with_rep.shape[0])
        rng = np.random.default_rng(int(seed))
        rows = np.sort(rng.choice(n, size=min(n, _MAX_ROWS), replace=False)) if n > _MAX_ROWS else np.arange(n)
        m = int(rows.shape[0])
        if m < 4 * _FOLDS:
            return None
        cols = np.unique(np.concatenate([[int(rep_col), int(anchor_col)], np.asarray(target, dtype=np.int64), np.asarray(z, dtype=np.int64)]))
        pos = {int(c): i for i, c in enumerate(cols)}
        sub = np.ascontiguousarray(np.asarray(data_with_rep)[np.ix_(rows, cols)])
        nb = np.asarray(nbins_with_rep, dtype=np.int64)[cols]
        t = np.asarray([pos[int(c)] for c in np.asarray(target, dtype=np.int64)], dtype=np.int64)
        zz = np.asarray([pos[int(c)] for c in np.asarray(z, dtype=np.int64)], dtype=np.int64)
        cand = np.asarray([pos[int(rep_col)], pos[int(anchor_col)]], dtype=np.int64)
        fold = rng.permutation(m) % _FOLDS
        diffs = np.empty(_FOLDS, dtype=np.float64)  # Intentional float64: statistic vector
        for k in range(_FOLDS):
            rel = batched_member_relevance(np.ascontiguousarray(sub[fold != k]), cand, t, list(zz), nb)
            diffs[k] = float(rel[0]) - float(rel[1])
        se_sub = float(np.sqrt((_FOLDS - 1) / _FOLDS * np.sum((diffs - diffs.mean()) ** 2)))
        return se_sub * float(np.sqrt(m / n)) if np.isfinite(se_sub) else None
    except Exception as exc:  # the strict gate stands
        logger.warning("DCD paired gate: standard error unavailable (%s: %s); the strict gate stands for this swap", type(exc).__name__, exc)
        return None
