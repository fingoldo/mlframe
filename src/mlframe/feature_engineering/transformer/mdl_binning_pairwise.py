"""MDL supervised binning (Fayyad-Irani) + top-K pairwise bin co-occurrence features.

Iter 97 mechanism. Agent A #2 ranked.

Per feature: recursive MDL entropy-split binning of x_j by target. Per query emit aggregate features.
"""
from __future__ import annotations

from typing import Any
import logging
import numpy as np
import polars as pl
from ._utils import require_seed, validate_numeric_input

try:
    from numba import njit

    _HAS_NUMBA = True
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    from mlframe._numba_fallback import njit


logger = logging.getLogger(__name__)


@njit(cache=True)
def _entropy_from_counts(counts, total):
    """Multi-class entropy in bits from an integer class-count vector and its sum.

    Replicates ``_entropy_multi`` numerics: ``p = count/total``, ``-sum(p*log2(p))`` over classes in index order, skipping p<=0.
    """
    if total == 0:
        return 0.0
    e = 0.0
    for c in range(counts.shape[0]):
        pi = counts[c] / total
        if pi > 0.0:
            e -= pi * np.log2(pi)
    return e


@njit(cache=True)
def _best_mdl_split_kernel(y_sorted, x_sorted, n_classes, min_size):
    """Single-pass Fayyad-Irani best-split scan over a range pre-sorted by x.

    Replaces the O(n^2) inner loop (which recomputed two ``np.bincount`` entropies per candidate split) with running prefix class
    counts updated incrementally as the split index advances; entropy is evaluated from the count vectors at each candidate, so the
    arithmetic order over classes matches ``_entropy_multi`` exactly (bit-identical selection).

    Returns (best_idx, best_thresh, best_gain, E_left_best, E_right_best). best_idx = -1 when no valid split exists.
    """
    n = y_sorted.shape[0]
    # H_S over the whole range.
    total_counts = np.zeros(n_classes, dtype=np.int64)
    for i in range(n):
        total_counts[y_sorted[i]] += 1
    H_S = _entropy_from_counts(total_counts, n)

    left_counts = np.zeros(n_classes, dtype=np.int64)
    # Prime left counts for the first candidate i == min_size.
    for i in range(min_size):
        left_counts[y_sorted[i]] += 1
    right_counts = total_counts - left_counts

    best_gain = -1.0
    best_idx = -1
    best_thresh = 0.0
    E_left_best = 0.0
    E_right_best = 0.0

    for i in range(min_size, n - min_size):
        if i > 0 and x_sorted[i] == x_sorted[i - 1]:
            left_counts[y_sorted[i]] += 1
            right_counts[y_sorted[i]] -= 1
            continue
        E_left = _entropy_from_counts(left_counts, i)
        E_right = _entropy_from_counts(right_counts, n - i)
        weighted = (i / n) * E_left + ((n - i) / n) * E_right
        gain = H_S - weighted
        if gain > best_gain:
            best_gain = gain
            best_idx = i
            best_thresh = (x_sorted[i - 1] + x_sorted[i]) / 2.0
            E_left_best = E_left
            E_right_best = E_right
        left_counts[y_sorted[i]] += 1
        right_counts[y_sorted[i]] -= 1

    return best_idx, best_thresh, best_gain, E_left_best, E_right_best, H_S


def _entropy_binary(p: float) -> float:
    """Binary entropy in bits for a class-1 proportion ``p``; 0 at the degenerate p<=0 or p>=1 extremes."""
    if p <= 0 or p >= 1:
        return 0.0
    return float(-p * np.log2(p) - (1 - p) * np.log2(1 - p))


def _entropy_multi(y_subset: np.ndarray, n_classes: int) -> float:
    """Multi-class entropy in bits over ``y_subset`` (pure-Python/numpy reference for ``_entropy_from_counts``)."""
    if y_subset.size == 0:
        return 0.0
    counts = np.bincount(y_subset.astype(np.int32), minlength=n_classes).astype(np.float64)
    p = counts / counts.sum()
    e = 0.0
    for pi in p:
        if pi > 0:
            e -= pi * np.log2(pi)
    return e


def _mdl_bin_edges(x: np.ndarray, y_class: np.ndarray, n_classes: int, max_bins=8, min_size=20, max_depth: int = 1) -> list[float]:
    """Fayyad-Irani MDL best-split binning. Returns sorted unique split points.

    ``max_depth=1`` (the default) is a single top-level split, pinned bit-identical to the pre-iter81 O(n^2) reference by
    ``tests/feature_engineering/transformer/test_mdl_binning_split_kernel.py``. ``max_depth > 1`` recurses into the two sides of every accepted
    split (full Fayyad-Irani), stopping at the MDL criterion, at ``min_size`` or when ``max_bins - 1`` edges exist; in that case ``max_bins`` bounds
    the result.
    """
    order0 = np.argsort(x, kind="stable")  # one global stable sort: each recursion range is then a contiguous slice of sorted rows
    x = np.ascontiguousarray(x[order0])
    y_class = y_class[order0]
    edges: list = []

    def _split(lo, hi, depth):
        """Evaluate the single best MDL split over ``x[lo:hi]`` and append its threshold to ``edges`` if it passes the MDL stop criterion; no-op (and not recursed) otherwise."""
        if hi - lo < 2 * min_size or len(edges) >= max_bins - 1:
            return
        sub_x = x[lo:hi]
        sub_y = y_class[lo:hi]
        n = hi - lo
        H_S = _entropy_multi(sub_y, n_classes)
        if H_S < 1e-6:
            return
        # Sort by x within range
        order = np.argsort(sub_x, kind="stable")
        x_sorted = np.ascontiguousarray(sub_x[order])
        y_sorted = np.ascontiguousarray(sub_y[order], dtype=np.int64)
        # Single-pass njit best-split scan (replaces the prior O(n^2) double-bincount inner loop). Returns the same best split + the
        # left/right entropies needed for the MDL stop term, bit-identical to recomputing _entropy_multi over the same slices.
        best_idx, best_thresh, best_gain, E_left_best, E_right_best, _H_S_sorted = _best_mdl_split_kernel(y_sorted, x_sorted, n_classes, min_size)
        if best_idx < 0:
            return
        # MDL stop criterion
        # Fayyad-Irani (1993): delta = log2(3^k - 2) - [k*Ent(S) - k1*Ent(S1) - k2*Ent(S2)] with k, k1, k2 the classes PRESENT in S and its two parts.
        k = int(np.count_nonzero(np.bincount(y_sorted, minlength=n_classes)))
        k1 = int(np.count_nonzero(np.bincount(y_sorted[:best_idx], minlength=n_classes)))
        k2 = int(np.count_nonzero(np.bincount(y_sorted[best_idx:], minlength=n_classes)))
        delta = np.log2(3**k - 2) - (k * H_S - k1 * E_left_best - k2 * E_right_best)
        if best_gain * n < np.log2(n - 1) + delta:
            return
        edges.append(float(best_thresh))
        if depth + 1 < max_depth:
            _split(lo, lo + best_idx, depth + 1)
            _split(lo + best_idx, hi, depth + 1)

    _split(0, x.size, 0)
    edges.sort()
    return edges


def compute_mdl_binning_pairwise_features(
    X_train: Any, y_train: Any, X_query: Any=None, splitter: Any=None, *, seed: int, task: str="regression",
    max_bins_per_feat: int=8, top_k_pairs: int=10, standardize: bool=True, column_prefix: str="mdlbin", dtype: type=np.float32, mdl_max_depth: int=1,
) -> pl.DataFrame:
    """Fit MDL bin edges per feature on train, then emit per-query aggregate bin/co-occurrence features.

    Mode A (no ``X_query``): out-of-fold via ``splitter`` - each fold's edges are fit on the train part and applied to
    its held-out val part, avoiding leakage. Mode B (``X_query`` given): edges fit once on the full ``X_train`` and
    applied to ``X_query`` directly (e.g. train->test scoring). Emits 5 columns: max/sum of per-row bin indices, the
    train-frequency of the (feature0, feature1) bin combo each query row falls into, and totals (n_edges, n_unique_combos).

    The co-occurrence feature uses ONLY the first two columns of the frame (not a ranked set of top pairs); ``top_k_pairs`` is a reserved
    parameter for a future ranked-pair selection and anything but the default 10 raises ``NotImplementedError``.

    ``mdl_max_depth`` is the recursion depth of the MDL split search per feature: 1 (default) gives at most one edge per feature, larger values
    recurse into both sides of every accepted split (up to ``max_bins_per_feat - 1`` edges).
    """
    if top_k_pairs != 10:
        raise NotImplementedError("compute_mdl_binning_pairwise_features: top_k_pairs is not implemented; only the default 10 is supported")
    # standardize is accepted for signature compatibility; this transform has no standardisation step, so it has no effect.
    seed = require_seed(seed)
    validate_numeric_input(X_train, name="X_train", allow_fp16=False)
    if X_query is not None:
        validate_numeric_input(X_query, name="X_query", allow_fp16=False)
    X_train_f = np.asarray(X_train, dtype=np.float32)
    y_train_f = np.asarray(y_train, dtype=np.float32).ravel()
    n_features_out = 5

    def _process(Xt, Xq, y_t):
        """Fit MDL bin edges on ``(Xt, y_t)`` and compute the 5 aggregate features for each row of ``Xq``."""
        d = Xt.shape[1]
        # Discretize y for MDL: regression -> quintile bin; binary -> as-is. Honours the caller's
        # explicit `task` (closed over from the outer function) instead of re-inferring it from
        # y_t's values -- a caller passing task="binary" for a {-1,1}- or {1,2}-coded target
        # previously silently got 5-class quantile binning instead of the requested 2-class binning.
        if task == "binary":
            # y_t's raw values are the caller's label CODES (e.g. {-1,1} or {1,2}), not necessarily
            # {0,1} class INDICES -- the downstream njit kernels index fixed-size (n_classes,) count
            # arrays with y_class directly, so a nonstandard code (e.g. 2) silently overruns the
            # array under real JIT (no bounds check) or raises IndexError with JIT disabled. Map to
            # {0,1} via the sorted unique values rather than casting the raw codes.
            uniq = np.unique(y_t)
            if uniq.size > 2:
                # The binary MDL kernels count exactly two classes; a third label would index past their count arrays. Refuse rather than mis-count.
                raise ValueError(f"task='binary' needs at most two distinct labels; got {uniq.size}. Use task='regression' to bin a multi-class target.")
            y_class = np.searchsorted(uniq, y_t).astype(np.int32)
            n_classes = 2
        else:
            qs = np.quantile(y_t, [0.2, 0.4, 0.6, 0.8])
            y_class = np.digitize(y_t, qs).astype(np.int32)
            n_classes = 5
        # MDL bin edges per feature
        all_edges = []
        for j in range(d):
            edges = _mdl_bin_edges(Xt[:, j], y_class, n_classes, max_bins=max_bins_per_feat, max_depth=mdl_max_depth)
            all_edges.append(edges)
        # Compute bin assignments per row
        train_bins = np.zeros((Xt.shape[0], d), dtype=np.int32)
        query_bins = np.zeros((Xq.shape[0], d), dtype=np.int32)
        for j in range(d):
            train_bins[:, j] = np.digitize(Xt[:, j], all_edges[j])
            query_bins[:, j] = np.digitize(Xq[:, j], all_edges[j])
        # Per-query aggregate features
        max_bin_idx = query_bins.max(axis=1).astype(np.float32)
        sum_bins = query_bins.sum(axis=1).astype(np.float32)
        # Pairwise co-occurrence: count rows in train sharing same bin combo for first 2 features.
        # Vectorised np.unique + searchsorted lookup replaces the per-query-row Counter.get() Python loop
        # (5-10x faster at n>=10k); counts are integers so the result is bit-identical to the dict path.
        if d >= 2:
            # np.digitize against len(edges) edges returns bin indices in [0, len(edges)], so the base
            # must exceed the largest possible bin1 index -- a hardcoded 100 silently collides distinct
            # (bin0, bin1) pairs into the same combo code once max_bins_per_feat (caller-settable) allows
            # >=100 bins for feature 1.
            combo_base = len(all_edges[1]) + 1
            train_combo = train_bins[:, 0] * combo_base + train_bins[:, 1]
            query_combo = query_bins[:, 0] * combo_base + query_bins[:, 1]
            uniq_combo, uniq_counts = np.unique(train_combo, return_counts=True)
            pos = np.searchsorted(uniq_combo, query_combo)
            pos_clipped = np.clip(pos, 0, uniq_combo.shape[0] - 1)
            matched = uniq_combo[pos_clipped] == query_combo
            combo_count_per_query = np.where(matched, uniq_counts[pos_clipped], 0).astype(np.float32)
            unique_combos = float(uniq_combo.shape[0])  # distinct combos in TRAIN: the query batch size must not change the feature
        else:
            combo_count_per_query = np.zeros(Xq.shape[0], dtype=np.float32)
            unique_combos = 1.0
        # n_edges_total
        n_edges_total = float(sum(len(e) for e in all_edges))
        return np.column_stack([
            max_bin_idx,
            sum_bins,
            combo_count_per_query,
            np.full(Xq.shape[0], n_edges_total, dtype=np.float32),
            np.full(Xq.shape[0], unique_combos, dtype=np.float32),
        ])

    def _make_df(feats):
        """Wrap the ``(n, 5)`` feature array from ``_process`` into a named, dtype-cast column dict for ``pl.DataFrame``."""
        cols = {}
        cols[f"{column_prefix}_max_bin"] = feats[:, 0].astype(dtype, copy=False)
        cols[f"{column_prefix}_sum_bins"] = feats[:, 1].astype(dtype, copy=False)
        cols[f"{column_prefix}_combo_count"] = feats[:, 2].astype(dtype, copy=False)
        cols[f"{column_prefix}_n_edges_total"] = feats[:, 3].astype(dtype, copy=False)
        cols[f"{column_prefix}_n_unique_combos"] = feats[:, 4].astype(dtype, copy=False)
        return cols

    if X_query is not None:
        Xq = np.asarray(X_query, dtype=np.float32)
        return pl.DataFrame(_make_df(_process(X_train_f, Xq, y_train_f)))
    if splitter is None:
        raise ValueError("Mode A requires splitter.")
    n_train = X_train_f.shape[0]
    out: np.ndarray = np.full((n_train, n_features_out), np.nan, dtype=dtype)  # NaN = no fold validated this row (06-F4)
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_train_f)):
        out[val_idx] = _process(X_train_f[train_idx], X_train_f[val_idx], y_train_f[train_idx]).astype(dtype, copy=False)
        logger.info("mdl_binning_pairwise: fold %d done", fold_idx + 1)
    return pl.DataFrame(_make_df(out))
