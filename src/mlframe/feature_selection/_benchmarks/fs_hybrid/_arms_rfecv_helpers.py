"""RFECV result-reading helpers carved out of ``_arms.py``: the rank vector and the internal-optimum score of a fitted RFECV."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple

import logging

import numpy as np

logger = logging.getLogger(__name__)


def _rfecv_rank_vector(model: Any, names: Sequence[str], selected: Sequence[str]) -> np.ndarray:
    """Rank vector for an mlframe RFECV, tolerating the three shapes its ``ranking_`` actually takes.

    The class docstring promises sklearn's contract -- an integer array where ``ranking_[i]`` is the i-th
    feature's rank and every survivor is 1 -- but the attribute is set from
    ``_rank_features_by_importance``, which returns an ordered list of feature NAMES, and on the ordinary
    (p < n) path it is not set at all. Reading it blindly as float raised
    ``could not convert string to float: 'f453'`` on every wide bed. All three shapes are handled here
    rather than in a guard at the call site, because the shape depends on which internal branch the fit
    took and is not knowable in advance.

    Args:
        model: A fitted RFECV.
        names: The input feature names, in column order.
        selected: The names the selector kept, already intersected with ``names``.

    Returns:
        A float rank vector aligned to ``names``, lower meaning better, never containing NaN.
    """

    # The consensus order first, when the fit produced one. `ranking_` assigns rank 1 to EVERY survivor,
    # so on a bed where RFECV keeps most of the columns it is a single enormous tie group and the cut that
    # follows is decided by the tie-break rather than by the selector -- which is exactly the artefact that
    # made an earlier version of the atlas report a perfect parity result. The consensus ranking is a
    # strict order over all the features, computed by the fit and previously discarded.
    consensus = getattr(model, "consensus_ranking_", None)
    if consensus:
        order = {str(nm): pos for pos, nm in enumerate(consensus)}
        if set(order) & set(names):
            return np.asarray([float(order.get(str(nm), len(order))) for nm in names], dtype=np.float64)

    raw = getattr(model, "ranking_", None)
    if raw is not None and len(np.asarray(raw, dtype=object).ravel()) > 0:
        arr = np.asarray(raw, dtype=object).ravel()
        if np.issubdtype(np.asarray(raw).dtype, np.number):
            if arr.shape[0] == len(names):
                return np.asarray(raw, dtype=np.float64)
            # Numeric ranks over a different feature set cannot be aligned by name; the name-order branch would stringify them and match nothing (11-F9).
            logger.warning("RFECV ranking_ has %d numeric ranks for %d names; falling back to kept-vs-dropped ordering.", arr.shape[0], len(names))
        else:
            order = {str(nm): pos for pos, nm in enumerate(arr)}
            if set(order) & set(names):
                # An ordered NAME list: position in it IS the rank, and anything it omits ranks after all of it.
                return np.asarray([float(order.get(str(nm), len(order))) for nm in names], dtype=np.float64)
    # Attribute absent or unusable: fall back to the only ordering still available, kept-vs-dropped.
    keep = set(str(c) for c in selected)
    return np.asarray([0.0 if str(nm) in keep else 1.0 for nm in names], dtype=np.float64)


def _rfecv_internal_optimum(model: Any) -> Tuple[Optional[float], Optional[str]]:
    """Return ``(the CV score RFECV chose on, the name of the metric it is in)``.

    Both halves are needed and the second is the load-bearing one. With ``scoring=None`` this RFECV scores
    on ``probabilistic_multiclass_error`` (lower is better), not on the AUC the benchmark reports, so
    differencing the two would produce a number that is a unit mismatch wearing the costume of optimism.
    The metric travels with the score and the winner's-curse table refuses to subtract across a mismatch.
    """
    results = getattr(model, "cv_results_", None)
    chosen = getattr(model, "n_features_", None)
    score: Optional[float] = None
    if isinstance(results, dict) and chosen is not None and "nfeatures" in results and "cv_mean_perf" in results:
        sizes = list(results["nfeatures"])
        means = list(results["cv_mean_perf"])
        for size, mean in zip(sizes, means):
            if int(size) == int(chosen) and mean is not None and np.isfinite(float(mean)):
                score = float(mean)
                break
    if score is None:
        fallback = getattr(model, "best_score_", None)
        score = None if fallback is None else float(fallback)

    scorer = getattr(model, "scoring", None)
    func = getattr(scorer, "_score_func", None)
    fname = getattr(func, "__name__", None)
    metric = fname if fname else (scorer if isinstance(scorer, str) else None)
    return score, (str(metric) if metric else None)
