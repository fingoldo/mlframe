"""Cluster Stability Selection + Complementary Pairs Stability.

Two opt-in stability-selection variants for MRMR:

E11 - **Cluster Stability Selection** (Faletto & Bien 2022, arXiv:2201.00494,
*JMLR* 2024). Pre-clusters highly-correlated features then applies
stability selection at the CLUSTER level; gives selection-frequency error
bounds (Shah-Samworth 2013). Solves the "correlated features split votes"
problem of standard stability selection.

E12 - **Complementary Pairs Stability Selection** (Shah & Samworth 2013,
*JRSS-B* 75(1)). Run selection on B random HALF-SPLITS + their complements;
derive a tight error bound on falsely selected features without
exchangeability assumptions. Tighter than Meinshausen-Buhlmann 2010 bound.

Both are OPT-IN: off unless selected. The MRMR ``stability_selection``
constructor knob (already present per RFECV wave 4 work) is extended to
accept dict-style config:

    stability_selection = {
        'method': 'cluster' | 'complementary_pairs' | 'classic',
        'n_bootstrap': 100,
        'pi_threshold': 0.6,
        'corr_threshold': 0.8,  # cluster only
    }
"""
from __future__ import annotations

import logging
import os
from typing import Any, Callable

import numpy as np
from numba import njit, prange

from mlframe.utils.log_throttle import log_throttle
from ._fe_usability_signal import _crit_np_dtype as _stability_corr_dtype

logger = logging.getLogger(__name__)

# the pre-clustering correlation step doesn't need per-feature
# precision beyond the |corr|>=corr_threshold decision (a wide-margin threshold, typically 0.8), so it
# follows the same MLFRAME_CRIT_DTYPE_RELAXED convention _fe_usability_signal.py's usability-|corr| pass
# already uses for precision-non-critical thresholded correlations - float32 by default (~halves the
# (n, p) working-set RAM), set the env var to 0 to force strict float64.
# Analogous to the main fit path's ``sis_screen_threshold`` (``_mrmr_class.py``), which protects the
# O(p) screen step from unbounded wide-p input - ``cluster_stability_selection`` had no equivalent cap
# on its O(p^2) correlation-clustering step. Above this column count, a cheap O(p*n)
# marginal-|corr(x,y)| pre-rank keeps only the top-K columns before the O(p^2) pass; columns dropped by
# the pre-rank never enter clustering (a weak/irrelevant column is unlikely to be the sole representative
# of a real cluster) but ARE still visible to the bootstrap ``selector_fn`` on the ORIGINAL X, so they can
# still be individually selected - the cap only bounds clustering cost/memory, not selectability.
try:
    _CLUSTER_MAX_FEATURES = int(os.environ.get("MLFRAME_STABILITY_CLUSTER_MAX_FEATURES", "4000"))
except (ValueError, TypeError):
    _CLUSTER_MAX_FEATURES = 4000


def _find_factory(parent):
    """Bind a union-find root-lookup (with path compression) closure to the given ``parent`` array."""

    def _find(i):
        """Follow ``parent`` links to the root, compressing the path as it walks."""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    return _find


def _bootstrap_selection_freqs(
    X: Any, y: np.ndarray, selector_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], rng: np.random.Generator, n: int, p: int, _is_df: bool,
    n_bootstrap: int, cluster_id: np.ndarray, n_clusters: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Half-sample bootstrap selection; returns per-cluster and per-feature selection frequencies plus the success / failure counts."""
    # Intentional float64: selection-frequency counters (integer tallies over resamples), exact in f64.
    cluster_sel_freq = np.zeros(n_clusters, dtype=np.float64)
    # Intentional float64: selection-frequency counter (integer tally over resamples), exact in f64.
    feat_sel_freq = np.zeros(p, dtype=np.float64)
    half = n // 2
    # divide frequencies by the number
    # of SUCCESSFUL bootstraps, not the nominal ``n_bootstrap``. A selector_fn
    # that raises is silently ``continue``d; dividing by the nominal count then
    # scales every frequency by (n_success / n_bootstrap), systematically
    # deflating them toward 0 on an effective sample size the caller never sees
    # - which invalidates the Faletto-Bien / Shah-Samworth bounds (parameterised
    # by the number of subsamples). Track and surface n_effective / n_failed.
    n_success = 0
    n_failed = 0
    for _b in range(int(n_bootstrap)):
        idx = rng.permutation(n)[:half]
        try:
            sel = selector_fn(X.iloc[idx] if _is_df else X[idx], y[idx])
        except Exception as exc:
            # Log at debug so a systematically-broken
            # selector_fn is diagnosable from logs (with debug logging enabled) instead of needing a debugger.
            log_throttle(logger, "stability_cluster.bootstrap_selector_failed", logging.WARNING, "cluster_stability_selection: bootstrap %d's selector_fn raised, bootstrap skipped (result degraded): %r", _b, exc)
            n_failed += 1
            continue
        n_success += 1
        sel = np.asarray(sel, dtype=np.int64).ravel()
        sel = sel[(sel >= 0) & (sel < p)]
        feat_sel_freq[sel] += 1
        selected_clusters = np.unique(cluster_id[sel])
        cluster_sel_freq[selected_clusters] += 1
    if n_success == 0:
        # Mirrors StabilityMRMR.fit's post-B-14
        # contract - every bootstrap failing means the input is fundamentally too small/degenerate for
        # selector_fn at this sample size, not "some unlucky draws". Raise loudly instead of silently
        # returning an empty/"nothing is stable" result a caller could easily mistake for a real answer.
        raise RuntimeError(
            f"cluster_stability_selection: all {int(n_bootstrap)} bootstraps failed (selector_fn raised every "
            f"time); the input is too small/degenerate for selector_fn at this sample size (half={half})."
        )
    if n_failed:
        logger.warning(
            "cluster_stability_selection: %d/%d bootstraps failed; frequencies "
            "are computed over the %d successful runs (effective B), so the "
            "Faletto-Bien/Shah-Samworth bound is parameterised by %d, not %d.",
            n_failed, int(n_bootstrap), n_success, n_success, int(n_bootstrap),
        )
    _denom = max(float(n_success), 1.0)
    cluster_sel_freq /= _denom
    feat_sel_freq /= _denom
    return cluster_sel_freq, feat_sel_freq, n_success, n_failed


def _marginal_abs_corr_host(sub: np.ndarray, y: np.ndarray, dtype: type) -> np.ndarray:
    """Marginal ``|corr(x_j, y)|`` of every column of the numeric ``(n, k)`` matrix ``sub``; a column below the magnitude floor scores 0."""
    _yv = np.asarray(y, dtype=dtype).ravel() - np.asarray(y, dtype=dtype).ravel().mean()
    _ysd = float(_yv.std())
    if _ysd > 0.0:
        out = _marginal_corr_njit(np.ascontiguousarray(sub), np.ascontiguousarray(_yv, dtype=np.float64), _ysd, 32.0 * float(np.finfo(sub.dtype).eps))  # Intentional float64: sums run in double
        return out.astype(sub.dtype, copy=False)  # type: ignore[no-any-return]
    return np.zeros(sub.shape[1], dtype=_stability_corr_dtype())


@njit(cache=True, nogil=True, parallel=True)
def _marginal_corr_njit(sub, yv, ysd, eps32):
    """``|corr(x_j, y)|`` of every column ``j`` of ``sub`` against the centred ``yv``; a column below the magnitude floor scores 0."""
    n, k = sub.shape
    out = np.zeros(k)
    for j in prange(k):
        m = 0.0
        amax = 0.0
        for i in range(n):
            v = float(sub[i, j])
            m += v
            if abs(v) > amax:
                amax = abs(v)
        m /= n
        ss = 0.0
        cross = 0.0
        for i in range(n):
            d = float(sub[i, j]) - m
            ss += d * d
            cross += d * yv[i]
        sd = np.sqrt(ss / n)
        if sd > eps32 * amax:
            out[j] = abs(cross / n) / (sd * ysd)
    return out


def _capped_numeric_idx(Xn: np.ndarray, y: np.ndarray, _num_ok: np.ndarray, _dtype: type) -> np.ndarray:
    """Indices of the numeric columns to cluster: all of them, or the top ``_CLUSTER_MAX_FEATURES`` by marginal |corr(x, y)| above the cap."""
    # ---- p-cap: the O(p^2) correlation-clustering step below
    # has no analogue of the main fit path's sis_screen_threshold. Above ``_CLUSTER_MAX_FEATURES``,
    # cluster only the top-K numeric columns by cheap O(p*n) marginal |corr(x,y)| - the dropped columns
    # stay individually selectable via ``selector_fn`` on the full-p ORIGINAL X (only clustering, not
    # selectability, is capped).
    from ._stability_cluster_ktc import marginal_abs_corr_auto

    _numeric_idx = np.where(_num_ok)[0]
    if _numeric_idx.size > _CLUSTER_MAX_FEATURES:
        _marg_corr = marginal_abs_corr_auto(Xn[:, _numeric_idx], y, _dtype)
        _kept_numeric_idx = _numeric_idx[np.argsort(-_marg_corr)[:_CLUSTER_MAX_FEATURES]]
        logger.info(
            "cluster_stability_selection: %d numeric columns > cap %d; clustering only the top %d by "
            "marginal |corr(x,y)| (the rest stay individually selectable via the bootstrap selector on "
            "the full p, only clustering is capped).",
            _numeric_idx.size, _CLUSTER_MAX_FEATURES, _CLUSTER_MAX_FEATURES,
        )
    else:
        _kept_numeric_idx = _numeric_idx
    kept_idx: np.ndarray = _kept_numeric_idx
    return kept_idx


def _numeric_view(X: Any, n: int, p: int, _is_df: bool, _dtype: type) -> tuple[np.ndarray, np.ndarray]:
    """Numeric ``(n, p)`` view of ``X`` for the |Pearson| clustering plus the per-column numeric-ok mask (non-numeric columns stay singleton clusters)."""
    # Numeric view for the |Pearson| clustering. A raw categorical/string column (reaching here under skip_categorical_encoding) cannot enter a
    # correlation graph, so coerce per-column and flag the non-numeric ones - they stay SINGLETON clusters (never merged) yet remain selectable via
    # the bootstrap selector below, which is handed dtype-preserved rows so a classic sub-MRMR factorises them itself. Pre-fix a blanket
    # ``np.asarray(X, dtype=float64)`` raised "could not convert string to float" on such a column and the caller fell back to classic, disabling
    # cluster stability entirely on any data carrying a raw categorical.
    _num_ok = np.ones(p, dtype=bool)
    Xn: np.ndarray

    if not _is_df and np.issubdtype(np.asarray(X).dtype, np.number):
        Xn = np.asarray(X, dtype=_dtype)
    elif _is_df:
        # Single vectorised whole-frame cast for the common homogeneous-numeric-DataFrame case (no
        # (n, p) python per-column loop). Falls back to the loop only when the frame genuinely mixes
        # numeric + non-numeric columns (a single ``to_numpy(dtype=...)`` can't express "cast every
        # column except these").
        try:
            Xn = X.to_numpy(dtype=_dtype, copy=False)
        except (TypeError, ValueError):
            Xn = np.zeros((n, p), dtype=_dtype)
            for _c in range(p):
                _cast = _try_cast_col(X.iloc[:, _c].to_numpy(), _dtype)
                if _cast is None:
                    _num_ok[_c] = False
                else:
                    Xn[:, _c] = _cast
    else:
        Xn = np.zeros((n, p), dtype=_dtype)
        for _c in range(p):
            _cast = _try_cast_col(np.asarray(X)[:, _c], _dtype)
            if _cast is None:
                _num_ok[_c] = False
            else:
                Xn[:, _c] = _cast
    return Xn, _num_ok


def _try_cast_col(col_values: Any, dtype: type) -> "np.ndarray | None":
    """Cast one column to ``dtype``; ``None`` on failure (non-numeric column). Factored out of the
    per-column loops so the try/except lives in a called function rather than the loop body
    (PERF203)."""
    try:
        return np.asarray(col_values, dtype=dtype)
    except (TypeError, ValueError) as _exc:
        logger.debug("_try_cast_col fell back to its default after %s", type(_exc).__name__)
        return None


def cluster_stability_selection(
    X: Any, y: np.ndarray,
    selector_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    n_bootstrap: int = 100,
    pi_threshold: float = 0.6,
    corr_threshold: float = 0.8,
    rng_seed: int = 0,
    return_clusters: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Faletto-Bien 2022 Cluster Stability Selection.

    Step 1: pre-cluster columns of X by absolute Pearson correlation
    >= ``corr_threshold``. Single-linkage on the hard-thresholded
    similarity graph (single-linkage chains are explicitly intended here
    per Faletto-Bien 2022 sec. 3.1).

    Step 2: for ``b = 1..n_bootstrap``, draw a half-sample of rows, run
    ``selector_fn`` on it, and record per-CLUSTER (not per-feature) selection
    - a cluster is "selected" if ANY of its members is selected by the
    base selector.

    Step 3: keep clusters whose selection frequency >= ``pi_threshold``.
    Within each kept cluster, return the member with the highest base
    selection frequency.

    Args:
        X: 2-D ndarray of shape (n_samples, n_features).
        y: 1-D target.
        selector_fn: callable ``(X_sub, y_sub) -> ndarray of selected indices``.
        n_bootstrap: number of half-sample bootstrap runs.
        pi_threshold: selection-frequency cutoff for keeping a cluster.
        corr_threshold: |Pearson| cutoff for cluster merging.
        rng_seed: RNG seed.
        return_clusters: if True include the cluster assignments dict in the
            return tuple.

    Returns:
        selected_indices, per_feature_freq, info_dict
    """
    _is_df = hasattr(X, "iloc")
    n, p = X.shape
    y = np.asarray(y)  # positional row selection below: a Series with a non-default index would be indexed by label
    rng = np.random.default_rng(int(rng_seed))
    _dtype = _stability_corr_dtype()
    Xn, _num_ok = _numeric_view(X, n, p, _is_df, _dtype)
    _kept_numeric_idx = _capped_numeric_idx(Xn, y, _num_ok, _dtype)
    # ---- step 1: cluster by |Pearson| >= corr_threshold (kept numeric columns only; non-numeric AND
    # pre-rank-dropped columns stay singletons) ----
    _K = _kept_numeric_idx.size
    if _K > 1:
        # Z-standardise then correlation = (1/n) * Z.T @ Z, over the (possibly p-capped) kept subset only.
        _Xk = Xn[:, _kept_numeric_idx]
        # Guard rather than pad the std: an additive 1e-12 shrinks a genuinely tiny-scale column's z-scores, so it never correlates with (and
        # never clusters with) its own rescaled duplicate. The tolerance is relative to each column's own magnitude, so only a column whose spread is
        # rounding noise of its values (a constant) counts as degenerate; it gets a zero axis and stays a singleton.
        _sd_k = _Xk.std(axis=0)
        _good_k = _sd_k > 32.0 * np.finfo(_Xk.dtype).eps * np.abs(_Xk).max(axis=0)
        Z = np.where(_good_k, (_Xk - _Xk.mean(axis=0)) / np.where(_good_k, _sd_k, 1.0), 0.0)
        # Intentional float64: the threshold compare on the K x K correlation is kept in f64 by design.
        C = np.abs((Z.T @ Z / n).astype(np.float64))  # promote the K x K result to f64 for the threshold compare
    else:
        C = np.ones((1, 1))
    del Xn  # done with the (n, p) working copy once C is computed; free it before the bootstrap loop below.
    cluster_id = np.arange(p, dtype=np.int64)
    # Single-linkage union-find.
    parent = np.arange(p, dtype=np.int64)
    _find = _find_factory(parent)
    # Vectorise edge discovery: build the upper-triangular |corr|>=thr adjacency over the kept K x K
    # block, then union-find only over the actual edges (translated back to global p-indices). Same
    # single-linkage result as an O(p^2) Python double loop over all p, but the quadratic scan runs in
    # C instead of the interpreter and is bounded to K<=p columns.
    if _K > 1:
        adj = C >= float(corr_threshold)
        ii, jj = np.where(np.triu(adj, k=1))
        for _li, _lj in zip(ii.tolist(), jj.tolist()):
            i, j = int(_kept_numeric_idx[_li]), int(_kept_numeric_idx[_lj])
            ri, rj = _find(i), _find(j)
            if ri != rj:
                parent[ri] = rj
    # Compact ids.
    raw_ids = np.array([_find(i) for i in range(p)], dtype=np.int64)
    uniq = np.unique(raw_ids)
    id_map = {int(v): k for k, v in enumerate(uniq)}
    cluster_id = np.array([id_map[int(v)] for v in raw_ids], dtype=np.int64)
    n_clusters = uniq.size
    # ---- step 2: bootstrap selection ----
    cluster_sel_freq, feat_sel_freq, n_success, n_failed = _bootstrap_selection_freqs(X, y, selector_fn, rng, n, p, _is_df, n_bootstrap, cluster_id, n_clusters)
    # ---- step 3: keep clusters above threshold ----
    kept_clusters = np.where(cluster_sel_freq >= float(pi_threshold))[0]
    chosen = []
    for cid in kept_clusters:
        members = np.where(cluster_id == cid)[0]
        if members.size == 0:
            continue
        # Return the member with highest base selection freq.
        best = members[int(np.argmax(feat_sel_freq[members]))]
        chosen.append(int(best))
    info = {
        "n_clusters": int(n_clusters),
        "n_kept_clusters": int(kept_clusters.size),
        "cluster_sel_freq": cluster_sel_freq.tolist(),
        "feat_sel_freq": feat_sel_freq.tolist(),
        # effective subsample count
        # the frequencies (and the advertised bound) are actually based on.
        "n_effective": int(n_success),
        "n_failed": int(n_failed),
    }
    if return_clusters:
        info["cluster_id"] = cluster_id.tolist()
    return np.asarray(chosen, dtype=np.int64), feat_sel_freq, info


def complementary_pairs_stability(
    X: Any, y: np.ndarray,
    selector_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    n_pairs: int = 50,
    pi_threshold: float = 0.6,
    rng_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Shah-Samworth 2013 Complementary Pairs Stability Selection.

    For each of ``n_pairs`` half-splits ``(I_b, I_b^c)``:
      1. Run ``selector_fn`` on each half; record both selections.
      2. A feature is "complementary-selected" if it appears in BOTH halves.

    Final selection frequency = (1 / n_pairs) * count of pairs where the
    feature was complementary-selected. Keep features above ``pi_threshold``.

    The Shah-Samworth bound on expected number of falsely selected features
    is tighter than Meinshausen-Buhlmann's by leveraging the
    complementary-pair structure (no exchangeability assumption needed).
    """
    # complementary_pairs uses X only to feed the bootstrap selector (no correlation/clustering step), so keep the ORIGINAL dtype - a blanket
    # float64 coercion crashed on a raw categorical column. The selector is handed dtype-preserved rows (a classic sub-MRMR factorises categoricals).
    _is_df = hasattr(X, "iloc")
    n, p = X.shape
    y = np.asarray(y)  # positional row selection below: a Series with a non-default index would be indexed by label
    rng = np.random.default_rng(int(rng_seed))
    half = n // 2
    # Intentional float64: pair/union frequency counters (integer tallies over resamples), exact in f64.
    pair_complementary = np.zeros(p, dtype=np.float64)
    # Intentional float64: union frequency counter (integer tally over resamples), exact in f64.
    union_freq = np.zeros(p, dtype=np.float64)
    # count SUCCESSFUL pairs so the
    # frequencies divide by the effective sample size (see the cluster variant).
    n_success = 0
    n_failed = 0
    for _b in range(int(n_pairs)):
        idx = rng.permutation(n)
        idx_b = idx[:half]
        # the complement must be the
        # REST of the permutation (idx[half:]), not idx[half:2*half]. For odd n
        # the latter drops the middle row, so the two halves are not a true
        # partition of the sample - violating the complementary-pair structure
        # the Shah-Samworth bound assumes (it allows |I| and |I^c| to differ by
        # one, but requires I ∪ I^c = all rows).
        idx_bc = idx[half:]
        try:
            sel_b = np.asarray(selector_fn(X.iloc[idx_b] if _is_df else X[idx_b], y[idx_b]), dtype=np.int64).ravel()
            sel_bc = np.asarray(selector_fn(X.iloc[idx_bc] if _is_df else X[idx_bc], y[idx_bc]), dtype=np.int64).ravel()
        except Exception as exc:
            # Log at debug so a systematically-broken
            # selector_fn is diagnosable from logs (with debug logging enabled) instead of needing a debugger.
            log_throttle(logger, "stability_cluster.pair_selector_failed", logging.WARNING, "complementary_pairs_stability: pair %d's selector_fn raised, pair skipped (result degraded): %r", _b, exc)
            n_failed += 1
            continue
        n_success += 1
        sel_b = sel_b[(sel_b >= 0) & (sel_b < p)]
        sel_bc = sel_bc[(sel_bc >= 0) & (sel_bc < p)]
        # Complementary selection: feature in both halves.
        set_b = set(int(x) for x in sel_b)
        set_bc = set(int(x) for x in sel_bc)
        comp = set_b & set_bc
        union = set_b | set_bc
        for f in comp:
            pair_complementary[f] += 1
        for f in union:
            union_freq[f] += 1
    if n_success == 0:
        # Mirrors StabilityMRMR.fit's post-B-14
        # contract - see cluster_stability_selection's matching fix for the full rationale.
        raise RuntimeError(
            f"complementary_pairs_stability: all {int(n_pairs)} pairs failed (selector_fn raised every "
            f"time); the input is too small/degenerate for selector_fn at this sample size (half={half})."
        )
    if n_failed:
        logger.warning(
            "complementary_pairs_stability: %d/%d pairs failed; frequencies are "
            "computed over the %d successful pairs (effective B).",
            n_failed, int(n_pairs), n_success,
        )
    _denom = max(float(n_success), 1.0)
    pair_complementary /= _denom
    union_freq /= _denom
    chosen = np.where(pair_complementary >= float(pi_threshold))[0]
    info = {
        "n_pairs": int(n_pairs),
        "pair_complementary_freq": pair_complementary.tolist(),
        "union_freq": union_freq.tolist(),
        # effective pair count.
        "n_effective": int(n_success),
        "n_failed": int(n_failed),
    }
    return chosen, pair_complementary, info


__all__ = [
    "cluster_stability_selection",
    "complementary_pairs_stability",
]
