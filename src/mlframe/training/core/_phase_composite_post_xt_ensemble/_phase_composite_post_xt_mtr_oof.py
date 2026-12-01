"""Honest train-K-fold OOF weighting for the MULTI_TARGET_REGRESSION per-column ensemble.

The MTR per-column ensemble (``MTRPerColumnEqualMeanEnsemble``) can learn per-target NNLS weights. Fitting them on
the suite's val fold double-dips the early-stopping surface (the same leak as the single-target ensemble). This
helper computes an honest train-K-fold OOF prediction stack -- each component clone re-fit on K-1 folds, predicting
the held-out fold -- and returns the per-column NNLS weights derived from it, so the per-column weights never reuse
the surface the components were tuned against.

Bench: ``training/_benchmarks/bench_mtr_nnls_oof.py`` (honest-OOF NNLS beats equal_mean on 8/8 seeds, ~9% lower test
RMSE, and is leak-free vs val-fit).

cProfile (n=4000, K=3, 4 components, kfold=5;): ``compute_mtr_oof_nnls_weights`` is ~0.14 s/call, of
which ~77% is the inner component ``fit`` re-refits (the leak-free K-fold's irreducible cost) and ~2% is the
wrapper's own work; the NNLS solves, the per-component finite check (``np.isfinite(oof).all(axis=(1,2))``) and the
exclusion bookkeeping are in the noise. The per-component-exclusion path solves a ``<= n_comp``-wide NNLS submatrix
(survivors only), so it is strictly ``<=`` the prior full-matrix work -- no actionable wrapper speedup; the hot path
is the inner refits, which exist by design.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.training.core._phase_composite_post")


def _slice_rows_by_idx(X: Any, idx: np.ndarray) -> Any:
    """Row-subset a pandas / polars / ndarray frame by integer indices without copying the whole frame.

    Each fold's ``tr_idx`` is distinct, so the K slices are irreducible (no shared materialization to hoist) and
    already done once per fold OUTSIDE the component loop. ``reset_index`` is ~58% of the pandas slice wall (30.7 of
    53.2 ms @ n=100k, 2.36x) but is NOT droppable for free: it flips the gemv input layout. bench-attempt-rejected
    (_benchmarks/bench_mtr_oof_slice.py): reset_index.to_numpy() is NON-contiguous, raw iloc.to_numpy() is C-contig;
    same bytes, but BLAS reduces the two layouts in a different order -> NNLS-input predictions diverge ~1.4e-17 (5/5
    folds), so dropping reset_index is NOT bit-identical to the shipped path; kept. No free bit-identical alt exists
    (ascontiguousarray also relayouts -> same ~1e-17 vs reset). Divergence is ~14 orders below the 1e-3 selection
    threshold, but the conservative shipped layout is retained since the wall saving is pandas-only and small.
    """
    if hasattr(X, "iloc"):
        sub = X.iloc[idx]
        return sub.reset_index(drop=True) if hasattr(sub, "reset_index") else sub
    if hasattr(X, "filter") and hasattr(X, "slice"):
        # Polars gathers rows from an integer ndarray directly; the previous ``idx.tolist()`` built a Python list of
        # ~160k ints per fold and slice first, and its ``filter`` fallback was unreachable (a frame always has __getitem__).
        return X[np.asarray(idx, dtype=np.int64)]
    return X[idx]


def _nnls_one_column(A_k: np.ndarray, b_k: np.ndarray, kk: int, n_surv: int) -> np.ndarray:
    """NNLS for one target column. A non-convergent column gets zero weights, so only that column falls back (audit 37-F17)."""
    from scipy.optimize import nnls

    try:
        w_k, _ = nnls(A_k, b_k, maxiter=200)
        return np.asarray(w_k, dtype=np.float64)
    except RuntimeError as exc:
        # One hard column must not forfeit the NNLS win for every other column.
        logger.warning("[MTR CT_ENSEMBLE] NNLS did not converge for column %d (%s); equal-mean weights for that column only.", kk, exc)
        return np.zeros(n_surv, dtype=np.float64)


def _fold_oof_stack(components, X_train, y_arr, sw_arr, kfold, random_state):
    """Refit each component per fold; return ``(oof, excluded)`` with ``oof`` of shape (n_comp, n, k) and ``excluded`` mapping a component to its failure."""
    from sklearn.base import clone

    from mlframe.training.composite.ensemble.shared import maybe_pass_sample_weight as _maybe_pass_sample_weight

    n, k = y_arr.shape
    n_comp = len(components)
    oof = np.full((n_comp, n, k), np.nan, dtype=np.float64)
    # Per-component health: a component is excluded if ANY fold-refit raises
    # (recorded in ``excluded``) or it emits a non-finite OOF cell (detected
    # after the stack is built). Excluded components keep a zero weight-row.
    excluded: dict[int, str] = {}
    from mlframe.training.composite.discovery.shared import make_discovery_splitter  # the one place a shuffled discovery KFold is built

    kf = make_discovery_splitter(int(kfold), random_state=int(random_state))[0]
    for tr_idx, ho_idx in kf.split(np.arange(n)):
        X_tr = _slice_rows_by_idx(X_train, tr_idx)
        X_ho = _slice_rows_by_idx(X_train, ho_idx)
        y_tr = y_arr[tr_idx]
        sw_tr = None if sw_arr is None else sw_arr[tr_idx]
        for ci, comp in enumerate(components):
            if ci in excluded:
                continue  # already failed in an earlier fold -> skip the refit
            try:
                cl = clone(comp)
                _maybe_pass_sample_weight(cl, X_tr, y_tr, sw_tr, fitted_source=comp)
                p = np.asarray(cl.predict(X_ho), dtype=np.float64)
                if p.ndim == 1:
                    p = p.reshape(-1, 1)
                oof[ci, ho_idx, :] = p
            except Exception as exc:
                logger.debug("component %d fold refit raised: %s", ci, exc)
                excluded[ci] = f"fold refit raised ({exc})"
    return oof, excluded


def _survivor_nnls_weights(oof, y_arr, sw_arr, survivors, n_comp):
    """Per-target NNLS over the surviving components; excluded rows stay 0 in the full-width ``(n_comp, k)`` matrix."""
    n, k = y_arr.shape
    weights = np.zeros((n_comp, k), dtype=np.float64)
    surv_idx = np.asarray(survivors, dtype=np.intp)
    oof_surv = oof[surv_idx]  # (n_surv, n, k); all-finite by construction
    for kk in range(k):
        A_k, b_k = oof_surv[:, :, kk].T, y_arr[:, kk]
        if sw_arr is not None:
            # Weighted least squares: the blend minimises the SAME weighted objective the components were refit on (audit 47-F1).
            sqrt_w = np.sqrt(np.clip(np.nan_to_num(np.asarray(sw_arr, dtype=np.float64).reshape(-1)[:n], nan=0.0), 0.0, None))
            A_k, b_k = A_k * sqrt_w[:, None], b_k * sqrt_w
        w_k = _nnls_one_column(A_k, b_k, kk, len(survivors))
        if float(w_k.sum()) > 0:
            weights[surv_idx, kk] = w_k
        else:
            # Degenerate NNLS for this column -> equal-mean across SURVIVORS
            # only (excluded components stay 0).
            weights[surv_idx, kk] = 1.0 / len(survivors)
    return weights


def compute_mtr_oof_nnls_weights(
    components: list[Any],
    X_train: Any,
    y_train: np.ndarray,
    *,
    kfold: int = 5,
    random_state: int = 42,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray | None:
    """Return ``(n_components, n_targets)`` per-column NNLS weights from honest train-K-fold OOF, or ``None``.

    Each component is cloned and re-fit on K-1 folds to predict the held-out fold, assembling an OOF (n_comp, n,
    K) stack; per target column an independent NNLS solve recovers non-negative weights.

    Per-component exclusion (audit I7, implemented)
    ----------------------------------------------------------
    A SINGLE bad component (its fold-refit raises, or it emits a non-finite OOF cell) no longer forfeits the
    WHOLE benched ~9% honest-OOF win (``bench_mtr_nnls_oof.py``). The bad component is EXCLUDED -- its row in the
    returned ``(n_components, n_targets)`` weight matrix is left all-zero -- and the NNLS solve runs over the
    SURVIVING components only, so the ensemble keeps the honest weighting whenever >=2 components survive. A
    zero weight-row contributes nothing to the caller's ``np.einsum("cnk,ck->nk", stack, weights)`` apply, so
    the return contract is preserved: the matrix is still shaped to ALL components (the caller at
    ``_post_xt_ensemble_mtr.py`` injects weights of exactly that shape), the excluded component simply gets
    weight 0 on every target. This is strictly better than the previous all-or-nothing ``None`` return, which
    silently degraded the ensemble to equal-mean (a documented numerical loss) on the first bad component.

    ``None`` is returned only when the honest weighting cannot be formed at all:

    * Not applicable -- fewer than 2 components, or fewer than ``max(50, kfold * 2)`` rows: K-fold OOF is not
      meaningful and equal-mean is the correct, non-degraded answer. Stays quiet (no WARNING).
    * Too few survivors -- after exclusion fewer than 2 components remain usable: there is no ensemble left to
      weight, so equal-mean is again correct. Logged at WARNING (some honest weighting was forfeited).
    * Catch-all -- an unexpected error before any per-component result is available. Logged at WARNING.

    Each EXCLUDED component is logged once at WARNING naming the partial forfeiture so the degradation is visible
    in prod logs; the success (all components survive) and not-applicable paths stay quiet.

    ``sample_weight`` (aligned to ``X_train``/``y_train``), when given, is sliced per fold the same way ``y_tr``
    is and threaded into each component's fold-refit via ``_maybe_pass_sample_weight`` (graceful per-estimator
    fallback to unweighted, same helper the single-target cross-target ensemble path already uses) -- without
    it, a weighted suite's honest-OOF NNLS weights were silently fit as if every row were equally important.

    Bench note: per-component exclusion only ADDS rows to the survivor set relative to the previous code (which
    survived only when ALL components were clean); on the all-clean case it is bit-identical to the prior NNLS
    solve, so it cannot regress the ``bench_mtr_nnls_oof.py`` majority-win verdict (that bench has no failing
    component). It strictly salvages cases the old code dropped to equal-mean.
    """
    try:
        y_arr = np.asarray(y_train, dtype=np.float64)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        n = y_arr.shape[0]
        n_comp = len(components)
        if n_comp < 2 or n < max(50, kfold * 2):
            return None
        sw_arr = None if sample_weight is None else np.asarray(sample_weight)
        oof, excluded = _fold_oof_stack(components, X_train, y_arr, sw_arr, kfold, random_state)
        # Non-finite OOF cells exclude their component (not the whole weighting).
        # Components already excluded for a raise have NaN rows and are skipped here.
        finite_per_comp = np.asarray(np.isfinite(oof).all(axis=(1, 2)))  # (n_comp,)
        for ci in range(n_comp):
            if ci not in excluded and not bool(finite_per_comp[ci]):
                n_bad = int((~np.isfinite(oof[ci])).sum())
                excluded[ci] = f"non-finite OOF cells ({n_bad}/{oof[ci].size})"
        survivors = [ci for ci in range(n_comp) if ci not in excluded]
        for ci in sorted(excluded):
            log_throttle(
                logger,
                "xt_mtr_oof_component_excluded",
                logging.WARNING,
                "[MTR CT_ENSEMBLE] honest-OOF excluding component %d (%s); weighting the remaining "
                "%d/%d component(s) with the benched ~9%% NNLS surface (excluded component gets weight 0).",
                ci, excluded[ci], len(survivors), n_comp,
            )
        if len(survivors) < 2:
            logger.warning(
                "[MTR CT_ENSEMBLE] honest-OOF left only %d usable component(s) of %d after exclusion; "
                "forfeiting the benched ~9%% NNLS win and falling back to equal-mean per-column weights.",
                len(survivors), n_comp,
            )
            return None
        # NNLS over the survivor sub-matrix only; scatter back into a full-width
        # (n_comp, k) matrix so excluded rows stay 0 and the caller's einsum apply
        # over ALL components is unchanged.
        weights = _survivor_nnls_weights(oof, y_arr, sw_arr, survivors, n_comp)
        return np.asarray(weights)
    except Exception as exc:
        logger.warning(
            "[MTR CT_ENSEMBLE] honest-OOF NNLS weighting failed (%s); forfeiting the benched ~9%% NNLS win "
            "and falling back to equal-mean per-column weights.",
            exc,
        )
        return None
