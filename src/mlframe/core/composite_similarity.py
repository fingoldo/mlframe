"""LENKOR: a learned metric as a coordinate-descent-tuned deformed combination of per-block similarities (PZAD recsys).

Dyakonov's LENKOR technique (Бизнес-Информатика 2012 №1(19) pp.32-39; ECML-PKDD 2011 Discovery Challenge, 1st
place) builds a similarity between two objects as a DEFORMED weighted combination of per-attribute-block
sub-similarities: ``sim(x, z) = f( Σ_b c_b · sim_b(x, z) )``, where each ``sim_b`` compares one block (authors,
category, title, co-view counts, ...), the weights ``c_b`` are tuned by coordinate descent DIRECTLY on the target
functional, and ``f`` is an optional nonlinear deformation (nesting sqrt's, slide 96). Unlike Mahalanobis metric
learning (NCA/LMNN, which learn a linear map on raw features), this learns to COMBINE already-computed heterogeneous
similarity matrices — the natural tool when "how to compare projects is unclear, but how to compare their authors /
sponsors / fields is clear" (slide 84).

`fit_composite_similarity(block_sims, y)` coordinate-descent-tunes the block weights to maximize a leave-one-out
kNN prediction metric over the combined similarity, and returns the weights plus a `combine` to build the metric for
new query-vs-bank blocks. Reusable well beyond recsys: any task with several precomputed similarity views to blend.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

try:
    import numba

    _HAS_NUMBA = True
except ImportError:  # numba is an optional accelerator
    _HAS_NUMBA = False

logger = logging.getLogger(__name__)

__all__ = ["fit_composite_similarity", "combine_block_similarities", "CompositeSimilarityResult", "DEFORMATIONS"]

DEFORMATIONS = ("linear", "sqrt")


def _knn_loo_predict_impl(S, y, k, classification):
    """Leave-one-out kNN prediction from a similarity matrix: each row predicted from its top-k most-similar OTHERS."""
    n = S.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        # find the k largest similarities among j != i (simple selection; k and n are modest here)
        best_idx = np.full(k, -1, dtype=np.int64)
        best_val = np.full(k, -np.inf, dtype=np.float64)
        for j in range(n):
            if j == i:
                continue
            v = S[i, j]
            # insert v into the running top-k (find current minimum slot)
            m = 0
            for t in range(1, k):
                if best_val[t] < best_val[m]:
                    m = t
            if v > best_val[m]:
                best_val[m] = v
                best_idx[m] = j
        wsum = 0.0
        acc = 0.0
        for t in range(k):
            j = best_idx[t]
            if j < 0:
                continue
            w = best_val[t]
            if w <= 0.0:
                w = 1e-12  # keep non-positive similarities from zeroing the vote
            wsum += w
            acc += w * y[j]
        if wsum > 0.0:
            out[i] = acc / wsum
    if classification:
        for i in range(n):
            out[i] = 1.0 if out[i] >= 0.5 else 0.0
    return out


def _knn_loo_predict_numpy(S: np.ndarray, y: np.ndarray, k: int, classification: bool) -> np.ndarray:
    """Vectorised twin of :func:`_knn_loo_predict_impl` for installs without numba (O(n^2 log n) in numpy instead of a Python triple loop).

    Same selection rule as the loop: the ``k`` largest similarities among ``j != i`` (which of several EQUAL similarities straddling the k-th place
    is kept is arbitrary in both implementations), ``-inf``/NaN similarities never selected, non-positive weights clamped to ``1e-12``.
    """
    sims = np.array(S, dtype=np.float64)
    n = sims.shape[0]
    np.fill_diagonal(sims, -np.inf)
    kk = min(int(k), n - 1)
    out = np.zeros(n, dtype=np.float64)
    if kk > 0:
        order = np.argsort(-sims, axis=1, kind="stable")[:, :kk]
        vals = np.take_along_axis(sims, order, axis=1)
        valid = vals > -np.inf
        w = np.where(valid, np.where(vals <= 0.0, 1e-12, vals), 0.0)
        wsum = w.sum(axis=1)
        acc = (w * np.asarray(y, dtype=np.float64)[order]).sum(axis=1)
        out = np.where(wsum > 0.0, acc / np.where(wsum > 0.0, wsum, 1.0), 0.0)
    if classification:
        out = np.where(out >= 0.5, 1.0, 0.0)
    return np.asarray(out, dtype=np.float64)


if _HAS_NUMBA:
    _knn_loo_predict_impl = numba.njit(cache=True, nogil=True)(_knn_loo_predict_impl)
else:
    _knn_loo_predict_impl = _knn_loo_predict_numpy


def _loo_class_vote(S: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Leave-one-out kNN class prediction by weighted vote per class. The weighted MEAN of the labels, rounded at 0.5, is only a vote for {0, 1}: for
    {0, 1, 2} it predicts 0 or 1 whatever the neighbours are (a 0/2 mix even lands on class 1)."""
    classes = np.unique(y)
    shares = np.stack([_knn_loo_predict_impl(S, (y == c).astype(np.float64), k, False) for c in classes], axis=1)
    return np.asarray(classes[np.argmax(shares, axis=1)])


@dataclass
class CompositeSimilarityResult:
    """Result of :func:`fit_composite_similarity`."""

    weights: np.ndarray
    score: float
    deformation: str
    k: int
    classification: bool
    history: list = field(default_factory=list)

    def combine(self, block_sims) -> np.ndarray:
        """Build the combined similarity from per-block similarity matrices using the fitted weights."""
        return combine_block_similarities(block_sims, self.weights, self.deformation)


def combine_block_similarities(block_sims: Sequence[np.ndarray], weights: Sequence[float] | np.ndarray, deformation: str = "linear") -> np.ndarray:
    """Weighted (optionally sqrt-deformed) combination of per-block similarity matrices."""
    w = np.asarray(weights, dtype=np.float64)
    S = np.zeros_like(np.asarray(block_sims[0], dtype=np.float64))
    for b in range(len(block_sims)):
        S = S + w[b] * np.asarray(block_sims[b], dtype=np.float64)
    if deformation == "sqrt":
        S = np.sqrt(np.clip(S, 0.0, None))
    elif deformation != "linear":
        raise ValueError(f"deformation must be one of {DEFORMATIONS}, got {deformation!r}.")
    return S


def _default_metric(classification):
    """Default ``(metric_fn, greater_is_better)`` pair for the LOO-kNN score: accuracy for classification, negative MSE for regression (both "greater is better" so the coordinate-descent maximizer is uniform across tasks)."""
    if classification:
        def acc(y, yhat):
            """Plain classification accuracy of the LOO-kNN predictions."""
            return float(np.mean(y == yhat))
        return acc, True
    def neg_mse(y, yhat):
        """Negative MSE of the LOO-kNN predictions (negated so higher is always better, matching the accuracy branch)."""
        return -float(np.mean((y - yhat) ** 2))
    return neg_mse, True


def fit_composite_similarity(
    block_sims: Sequence[np.ndarray],
    y: np.ndarray,
    *,
    k: int = 10,
    metric: Callable[[np.ndarray, np.ndarray], float] | None = None,
    greater_is_better: bool = True,
    classification: bool | None = None,
    deformation: str = "linear",
    grid: Sequence[float] | np.ndarray | None = None,
    max_iter: int = 15,
) -> CompositeSimilarityResult:
    """Tune per-block similarity weights by coordinate descent to maximize a leave-one-out kNN prediction metric.

    Parameters
    ----------
    block_sims : sequence of ``(n, n)`` similarity matrices (higher = more similar), one per attribute block.
    y : ``(n,)`` target aligned to the similarity rows.
    k : neighbours used in the leave-one-out kNN prediction.
    metric : ``metric(y_true, y_pred) -> float``; default is accuracy (classification) or negative MSE (regression).
    classification : force task type; auto-detected from ``y`` (<=10 unique integer-like values) when ``None``.
    deformation : ``'linear'`` or ``'sqrt'`` (elementwise sqrt of the weighted sum, LENKOR's diminishing-returns form).
    grid : candidate values tried for each weight per coordinate sweep; default a geometric grid ``[0,.25,.5,1,2,4,8]``.

    Returns a :class:`CompositeSimilarityResult` with the fitted ``weights``, the achieved ``score``, and ``combine``.
    """
    sims = [np.ascontiguousarray(s, dtype=np.float64) for s in block_sims]
    yy = np.ascontiguousarray(y).astype(np.float64).ravel()
    n = yy.shape[0]
    if any(s.shape != (n, n) for s in sims):
        raise ValueError("fit_composite_similarity: every block similarity must be an (n, n) matrix matching y.")
    if deformation not in DEFORMATIONS:
        raise ValueError(f"deformation must be one of {DEFORMATIONS}, got {deformation!r}.")
    if k < 1 or k >= n:
        raise ValueError("fit_composite_similarity: require 1 <= k < n.")
    if classification is None:
        uniq = np.unique(yy)
        classification = bool(uniq.shape[0] <= 10 and np.all(uniq == np.round(uniq)))
    if metric is None:
        metric, greater_is_better = _default_metric(classification)
    grid = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0] if grid is None else grid, dtype=np.float64)
    sign = 1.0 if greater_is_better else -1.0

    binary_labels = bool(np.all(np.isin(np.unique(yy), (0.0, 1.0))))

    def score(w):
        """Sign-adjusted LOO-kNN metric for a candidate per-block weight vector ``w`` (combine the blocks, run leave-one-out kNN prediction, score against ``yy``); the coordinate-descent loop below maximizes this."""
        S = combine_block_similarities(sims, w, deformation)
        pred = _loo_class_vote(S, yy, k) if (classification and not binary_labels) else _knn_loo_predict_impl(S, yy, k, classification)
        return sign * metric(yy, pred)

    K = len(sims)
    w = np.ones(K, dtype=np.float64)
    best = score(w)
    history = [best]
    for _ in range(max_iter):
        improved = False
        for j in range(K):
            for cand in grid:
                w2 = w.copy()
                w2[j] = cand
                if w2.sum() <= 0:
                    continue
                s = score(w2)
                if s > best + 1e-12:
                    best = s
                    w = w2
                    improved = True
        history.append(best)
        if not improved:
            break
    return CompositeSimilarityResult(weights=w, score=sign * best, deformation=deformation, k=k, classification=classification, history=history)
