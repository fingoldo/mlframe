"""Statistical + de-duplication helpers for the per-transform gain evaluator.

Carved out of ``_eval`` / ``_fit`` so those files stay under the monolith
threshold. The concerns living here:

* :func:`near_collinear_keep_mask` -- which feature columns to KEEP when a base's
  ``x_remaining`` is de-duplicated before the MI baseline.
* :func:`bootstrap_gain_p_value` -- a one-sided bootstrap p-value for the null
  ``mi_gain <= 0`` from the already-computed bootstrap gain replicates, used as
  the per-spec input to family-wise FDR control.
* :func:`benjamini_hochberg_reject` / :func:`benjamini_yekutieli_reject` /
  :func:`apply_fdr_control_to_candidates` -- the Benjamini-Hochberg step-up procedure, its
  Benjamini-Yekutieli arbitrary-dependence variant, and their application over the whole
  candidate family at a target FDR level. The candidate p-values are CORRELATED (specs share
  base columns and bootstrap resample structure), so the family control uses BY, not BH.
* :func:`apply_alpha_drift_gate` -- the rolling-origin alpha-drift Chow test for
  ``linear_residual`` specs, lifted from ``_fit`` to keep that file small.

The pure numpy helpers (mask / p-value / BH) are safe to call from the threading
pool that drives candidate evaluation; the two ``apply_*`` orchestrators run
serially in ``fit`` after the candidates are collected.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
from mlframe._numerical_floors import VARIANCE_FLOOR
from numpy.typing import ArrayLike

from ._rejection_ledger import RejectStage, ledger_append

logger = logging.getLogger(__name__)


def apply_fdr_control_to_candidates(
    candidates: list[dict[str, Any]], *, alpha: float,
) -> int:
    """Mark candidate entries that family-wise FDR control rejects.

    ``candidates`` is the list of per-spec entry dicts ``eval_one_transform``
    returns; each carries a ``bootstrap_p_value`` (NaN when no bootstrap ran).
    A per-spec bootstrap CI controls only that spec's OWN error rate, so testing
    a whole family of (base, transform) specs in one sweep inflates the chance
    that a noise spec spuriously "beats baseline". This runs Benjamini-Yekutieli
    (BH under arbitrary dependence) over the per-spec one-sided p-values (H0 ``mi_gain <= 0``)
    and stamps
    ``fdr_dropped=True`` + a ``reason`` on every spec BH does NOT reject at the
    target family FDR ``alpha``; the caller then skips those before the eps gate.

    Inactive under the shipped defaults: with the bootstrap disabled every p-value is NaN, so the finite-p set is empty and
    nothing is dropped; that is logged at INFO so "FDR control on" is never read as multiplicity control that did not run
    (a 50-replicate bootstrap costs ~70% more discovery wall at n=5000 and changes which specs are kept, so it stays opt-in).
    Returns the number of specs dropped so the caller can log the family-wise effect.
    """
    tested = [e for e in candidates if e.get("spec") is not None]
    scored = [e for e in tested if np.isfinite(e.get("bootstrap_p_value", float("nan")))]
    if not scored:
        if tested:
            logger.info(
                "[CompositeTargetDiscovery] FDR control is inactive: none of the %d candidate specs has a bootstrap p-value "
                "(mi_gain_bootstrap_n=0), so no multiplicity correction was applied. Set mi_gain_bootstrap_n > 0 to enable it.",
                len(tested),
            )
        return 0
    p_values = np.array(
        [float(e["bootstrap_p_value"]) for e in scored], dtype=np.float64,
    )
    reject = benjamini_yekutieli_reject(p_values, alpha)
    n_dropped = 0
    for entry, is_rejected in zip(scored, reject):
        if not is_rejected:
            entry["fdr_dropped"] = True
            entry["reason"] = (
                f"BY-FDR: bootstrap p={float(entry['bootstrap_p_value']):.4g} "
                f"not significant at family FDR alpha={alpha:.3f} "
                f"({len(scored)} specs tested)"
            )
            n_dropped += 1
    if n_dropped:
        logger.info(
            "[CompositeTargetDiscovery] BY-FDR dropped %d/%d bootstrapped specs "
            "as not significant at family alpha=%.3f.",
            n_dropped, len(scored), alpha,
        )
    return n_dropped


def near_collinear_keep_mask(
    feature_matrix: np.ndarray, *, corr_threshold: float,
) -> np.ndarray:
    """Boolean keep-mask dropping near-duplicate columns of ``feature_matrix``.

    Walks columns left to right; a column is DROPPED when its absolute Pearson
    correlation with any already-kept column exceeds ``corr_threshold``. The
    FIRST column of every collinear group is always kept, so the result is
    deterministic and order-stable (matching the column order the caller built).
    A near-duplicate sibling of a removed base left in ``x_remaining`` carries
    almost the base's information and inflates ``MI(y, x_remaining)`` without
    helping ``MI(T, x_remaining)`` -- dropping it de-biases ``mi_gain``.

    Correlation uses per-pair finite masking (rows where BOTH columns are
    finite); a pair with fewer than 3 jointly-finite rows is treated as
    uncorrelated (kept) since the estimate is meaningless. A constant column has
    zero variance and never correlates with anything, so it is always kept.

    Returns a length-``n_cols`` boolean array; an empty / 1-column / degenerate
    matrix returns an all-True mask (nothing to dedup).

    The ``O(B^2)`` pair walk dispatches to a numba kernel for large inputs (see
    ``_collinear_numba.near_collinear_keep_mask_fast``); tiny inputs stay on the
    numpy reference below. The dispatcher is bit-identical to this reference
    (borderline pairs are re-decided with the exact numpy primitives), so the
    public contract is unchanged.
    """
    from ._collinear_numba import near_collinear_keep_mask_fast

    return near_collinear_keep_mask_fast(
        feature_matrix,
        corr_threshold=corr_threshold,
        reference_fn=_near_collinear_keep_mask_numpy,
    )


def _near_collinear_keep_mask_numpy(
    feature_matrix: np.ndarray, *, corr_threshold: float,
) -> np.ndarray:
    """Pure-numpy reference walk for :func:`near_collinear_keep_mask`.

    Kept as the correctness baseline AND the small-input / no-numba fast path;
    the numba dispatcher must stay bit-identical to this implementation.
    """
    if feature_matrix.ndim != 2:
        raise ValueError("near_collinear_keep_mask expects a 2-D matrix")
    n_cols = feature_matrix.shape[1]
    keep = np.ones(n_cols, dtype=bool)
    if n_cols < 2 or feature_matrix.shape[0] < 3:
        return keep
    thr = float(corr_threshold)
    if not (thr < 1.0):  # threshold >= 1.0 disables dedup (no pair can exceed it).
        return keep
    # Precompute per-column finite masks + centred values lazily; the kept set is
    # small in practice (a handful of bases), so the O(kept * n_cols) pairwise
    # walk is cheap relative to the MI compute it protects.
    finite = np.isfinite(feature_matrix)
    kept_idx: list[int] = []
    for j in range(n_cols):
        col_j = feature_matrix[:, j]
        fin_j = finite[:, j]
        drop = False
        for k in kept_idx:
            col_k = feature_matrix[:, k]
            pair = fin_j & finite[:, k]
            n_pair = int(pair.sum())
            if n_pair < 3:
                continue
            a = col_j[pair]
            b = col_k[pair]
            a_dev = a - a.mean()
            b_dev = b - b.mean()
            va = float(np.dot(a_dev, a_dev))
            vb = float(np.dot(b_dev, b_dev))
            if va < VARIANCE_FLOOR or vb < VARIANCE_FLOOR:
                continue  # constant on the joint support -> no correlation.
            corr = abs(float(np.dot(a_dev, b_dev)) / np.sqrt(va * vb))
            if corr > thr:
                drop = True
                break
        if drop:
            keep[j] = False
        else:
            kept_idx.append(j)
    return keep


def bootstrap_gain_p_value(boot_gains: np.ndarray) -> float:
    """One-sided bootstrap p-value for H0: ``mi_gain <= 0`` from gain replicates.

    ``boot_gains`` is the per-replicate ``mi_t_b - mi_y_b`` array (possibly with
    NaN for failed replicates). The p-value is the bootstrap mass at or below
    zero: ``(#{g <= 0} + 1) / (n_finite + 1)`` -- the add-one (Davison-Hinkley)
    smoothing keeps the p-value strictly positive so a spec with zero replicates
    below zero is not assigned an impossible p=0 that the BH step would over-trust.
    Returns 1.0 (most conservative) when no finite replicate exists, so a spec
    whose bootstrap entirely failed never spuriously survives FDR control.
    """
    g = np.asarray(boot_gains, dtype=np.float64)
    g = g[np.isfinite(g)]
    n = g.size
    if n == 0:
        return 1.0
    n_le0 = int(np.count_nonzero(g <= 0.0))
    return float((n_le0 + 1.0) / (n + 1.0))


def benjamini_hochberg_reject(p_values: ArrayLike, alpha: float) -> np.ndarray:
    """Benjamini-Hochberg step-up: which of ``p_values`` are rejected at ``alpha``.

    Standard BH (1995): sort the m p-values ascending, find the largest rank k
    with ``p_(k) <= (k/m) * alpha``, and reject every hypothesis with
    ``p_(i) <= p_(k)``. Returns a boolean array aligned to the INPUT order
    (True = reject H0 = the spec's gain is judged real at FDR ``alpha``).
    NaN p-values are treated as non-rejectable (kept as False). An empty input
    returns an empty array.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    out = np.zeros(m, dtype=bool)
    if m == 0:
        return out
    a = float(alpha)
    finite = np.isfinite(p)
    n_test = int(finite.sum())
    if n_test == 0:
        return out
    idx_finite = np.flatnonzero(finite)
    p_fin = p[idx_finite]
    order = np.argsort(p_fin, kind="stable")
    ranks = np.arange(1, n_test + 1, dtype=np.float64)
    thresh = ranks * a / n_test
    sorted_p = p_fin[order]
    below = sorted_p <= thresh
    if not below.any():
        return out
    k = int(np.flatnonzero(below).max())  # largest rank index satisfying BH.
    cutoff = sorted_p[k]
    out[idx_finite] = p_fin <= cutoff
    return out


def benjamini_yekutieli_reject(p_values: np.ndarray, alpha: float) -> np.ndarray:
    """Benjamini-Yekutieli step-up: BH valid under ARBITRARY dependence among the p-values.

    Identical to :func:`benjamini_hochberg_reject` except the per-rank threshold is divided by the
    harmonic number ``c(m) = sum_{i=1..m} 1/i``: reject the largest rank k with
    ``p_(k) <= (k / (m * c(m))) * alpha``. BH controls FDR only under independence or positive
    regression dependence (PRDS); the candidate bootstrap p-values here are correlated through shared
    base columns and resample structure, where BH can over-reject. BY pays a ``c(m)`` (log m) stricter
    threshold to guarantee FDR control with no dependence assumption. Returns a boolean array aligned
    to the INPUT order; NaN p-values are non-rejectable; an empty input returns an empty array.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    out = np.zeros(m, dtype=bool)
    if m == 0:
        return out
    a = float(alpha)
    finite = np.isfinite(p)
    n_test = int(finite.sum())
    if n_test == 0:
        return out
    idx_finite = np.flatnonzero(finite)
    p_fin = p[idx_finite]
    order = np.argsort(p_fin, kind="stable")
    ranks = np.arange(1, n_test + 1, dtype=np.float64)
    c_m = float(np.sum(1.0 / ranks))  # harmonic number; the arbitrary-dependence penalty.
    thresh = ranks * a / (n_test * c_m)
    sorted_p = p_fin[order]
    below = sorted_p <= thresh
    if not below.any():
        return out
    k = int(np.flatnonzero(below).max())
    cutoff = sorted_p[k]
    out[idx_finite] = p_fin <= cutoff
    return out


def _alpha_drift_stats_for_spec(self, df, spec, train_idx, half, y_train_for_drift, drift_order, extract_column_array):
    """The two half-window slopes of one ``linear_residual`` spec, its drift z and its effect size, or ``None``.

    ``None`` means the spec cannot be judged here - a degenerate base, a non-finite half-fit, or a solver failure -
    and the caller keeps it, since an unmeasurable drift is not evidence of drift.
    """
    base_pool = self._auto_base_pool.get(spec.base_column)
    if base_pool is not None and drift_order is not None:
        base_pool = np.asarray(base_pool)[drift_order]  # the pool is aligned to the caller's train_idx order
    if base_pool is not None:
        base_t = base_pool
        base_h1 = base_pool[:half]
        base_h2 = base_pool[half:]
    else:
        base_full = extract_column_array(df, spec.base_column)
        base_t = base_full[train_idx]
        base_h1 = base_full[train_idx[:half]]
        base_h2 = base_full[train_idx[half:]]
    try:
        # Batched closed-form: the two half-fits are independent single-base
        # OLS systems; solving them in one pass via
        # _linear_residual_fit_batched pays the per-call dispatch ONCE
        # instead of two lstsq/SVD launches. Bit-identical to applying the
        # scalar closed-form per half (see the batched solver's contract).
        from mlframe.training.composite.transforms.shared import linear_residual_fit_batched as _linear_residual_fit_batched
        _alphas, _betas = _linear_residual_fit_batched(
            [np.asarray(base_h1), np.asarray(base_h2)],
            [np.asarray(y_train_for_drift[:half]), np.asarray(y_train_for_drift[half:])],
        )
        # A non-finite base/y half makes the closed-form sums NaN; mirror the
        # legacy lstsq-raises-on-NaN behaviour by skipping the spec.
        if not (np.isfinite(_alphas).all() and np.isfinite(_betas).all()):
            return None
        params1 = {"alpha": float(_alphas[0]), "beta": float(_betas[0])}
        params2 = {"alpha": float(_alphas[1]), "beta": float(_betas[1])}
    except Exception as e:
        logger.warning("split-window param extraction failed for drift check: %s", e)
        return None
    a1 = float(params1.get("alpha", 0.0))
    a2 = float(params2.get("alpha", 0.0))
    # Residual-based OLS slope SE: SE(alpha) = sqrt(SSE/(n-2)) / (sqrt(n)*base_std); the marginal y_std form overstates SE when the regressor explains most variance.
    finite_pair = np.isfinite(base_t) & np.isfinite(y_train_for_drift)
    base_finite = base_t[finite_pair]
    base_std = float(base_finite.std()) if base_finite.size > 1 else 1.0
    if base_std < 1e-12 or half < 2:
        return None
    y_finite = y_train_for_drift[finite_pair]
    n_pair = int(finite_pair.sum())
    if n_pair > 2:
        # Pooled OLS estimate (mean of the two half-fits) to compute residuals for the pooled residual scale.
        b1 = float(params1.get("beta", 0.0))
        b2 = float(params2.get("beta", 0.0))
        alpha_pool = 0.5 * (a1 + a2)
        beta_pool = 0.5 * (b1 + b2)
        residuals = y_finite - (alpha_pool * base_finite + beta_pool)
        sse = float(np.sum(residuals * residuals))
        sigma_resid = float(np.sqrt(max(sse / (n_pair - 2), 0.0)))
    else:
        sigma_resid = float(y_finite.std()) if y_finite.size > 1 else 1.0
    # a1-a2 is a difference of two independent half-fits, so Var(a1-a2)=2*sigma^2/(half*var_base); the sqrt(2) keeps the drift z from being inflated ~1.41x.
    se_alpha = sigma_resid * np.sqrt(2.0) / (np.sqrt(half) * base_std)
    z = abs(a1 - a2) / max(se_alpha, 1e-12)
    # Effect size: the half-to-half slope change scaled into y-units as a fraction of y_std. The z-test is
    # sample-size sensitive (SE ~ 1/sqrt(n)), so at multi-million-row train a negligible slope shift trips z >> 3;
    # requiring a practically-meaningful effect alongside z stops the cascade-drop of every spec on a base.
    y_std_drift = float(y_finite.std()) if y_finite.size > 1 else 1.0
    effect_size = abs(a1 - a2) * base_std / max(y_std_drift, 1e-12)
    return {"a1": a1, "a2": a2, "z": float(z), "effect_size": float(effect_size)}


def apply_alpha_drift_gate(
    self,
    kept_specs: list,
    *,
    df: Any,
    train_idx: np.ndarray,
    y_full: np.ndarray,
    extract_column_array: Callable,
) -> list:
    """Rolling-origin alpha-drift Chow test for ``linear_residual`` specs.

    Fits the OLS slope on the first and second halves of train, computes a
    Chow-style z-score on ``|alpha_1 - alpha_2|`` using a residual-based pooled
    SE, and records it in ``self._alpha_drift_flags``. ("Chow-style" only: this is a two-half
    slope-stability z-test, NOT the classic Chow F-test for a structural break -- it tests the single
    intercept/slope coefficient across one fixed midpoint split, with no F-statistic or pooled-vs-split
    SSR comparison.) When
    ``reject_on_alpha_drift`` is set, specs whose z exceeds
    ``alpha_drift_z_threshold`` are dropped. Returns the (possibly filtered)
    ``kept_specs`` list; a no-op (returns the input unchanged) when the feature
    is disabled, no ``linear_residual`` spec survived, or train is too small.
    """
    if not (getattr(self.config, "detect_linear_residual_alpha_drift", True) and any(s.transform_name == "linear_residual" for s in kept_specs)):
        return kept_specs
    self._alpha_drift_flags = {}
    drift_threshold = float(getattr(self.config, "alpha_drift_z_threshold", 3.0))
    reject_on_drift = bool(getattr(self.config, "reject_on_alpha_drift", True))  # the config default, for duck-typed configs too
    # "First half vs second half" must mean EARLIER vs LATER rows. The caller's frame need not be in time order, and the
    # MI screen's sort never reached this gate, so without re-applying the time key the two halves are arbitrary
    # partitions and the drift z-score tests nothing temporal.
    from ._fit_temporal import order_rows_by_time

    _drift_order = order_rows_by_time(train_idx, getattr(self, "_time_ordering_", None))
    if _drift_order is not None:
        train_idx = np.asarray(train_idx)[_drift_order]
    half = len(train_idx) // 2
    if half < 50:
        return kept_specs
    drift_dropped: list[tuple[str, float]] = []
    drift_kept: list = []
    _drift_dropped_bases: set = set()
    y_train_for_drift = y_full[train_idx]
    for s in kept_specs:
        if s.transform_name != "linear_residual":
            drift_kept.append(s)
            continue
        # ``self._auto_base_pool[base]`` already holds ``base_full[train_idx]`` (set during per-base setup); ``pool[:half]/pool[half:]/pool`` are bit-identical to re-extracting the column and indexing it.
        _drift_stats = _alpha_drift_stats_for_spec(self, df, s, train_idx, half, y_train_for_drift, _drift_order, extract_column_array)
        if _drift_stats is None:
            drift_kept.append(s)
            continue
        a1, a2, z, effect_size = _drift_stats["a1"], _drift_stats["a2"], _drift_stats["z"], _drift_stats["effect_size"]
        _min_effect = float(getattr(self.config, "alpha_drift_min_effect_size", 0.01))
        self._alpha_drift_flags[s.name] = {
            "alpha_first_half": a1,
            "alpha_second_half": a2,
            "z_score": float(z),
            "effect_size": float(effect_size),
        }
        if z > drift_threshold and effect_size >= _min_effect:
            if reject_on_drift:
                drift_dropped.append((s.name, float(z)))
                _drift_dropped_bases.add(s.base_column)
                ledger_append(
                    self, spec_name=s.name, stage=RejectStage.ALPHA_DRIFT,
                    reason=f"alpha drift z={z:.2f} > {drift_threshold} with effect_size={effect_size:.4f} >= {_min_effect}",
                    base_column=getattr(s, "base_column", ""), transform_name=getattr(s, "transform_name", ""),
                    numbers={"z_score": float(z), "effect_size": float(effect_size), "threshold": float(drift_threshold)},
                )
                continue
            # DEBUG not WARNING: many drift-flagged specs are later rejected by the raw-y baseline / Wilcoxon gate, so a per-spec WARNING here is dead-noise; a summary WARNING is emitted only for survivors at the end of discovery.
            logger.debug(
                "[CompositeTargetDiscovery] alpha drift candidate spec=%s "
                "(alpha first-half=%.4f, second-half=%.4f, z=%.2f > %.2f, effect_size=%.4f).",
                s.name, a1, a2, z, drift_threshold, effect_size,
            )
        elif z > drift_threshold:
            # Statistically detectable drift whose practical effect on the inverse is below the floor -- keep the spec.
            logger.debug(
                "[CompositeTargetDiscovery] alpha drift z=%.2f > %.2f for spec=%s but effect_size=%.4f < %.4f "
                "(negligible slope change at this n); keeping.",
                z, drift_threshold, s.name, effect_size, _min_effect,
            )
        drift_kept.append(s)
    # When the simplest (bounded-inverse) linear_residual on a base drifts, the base itself is
    # non-stationary -- drop EVERY other spec on it too, rather than letting a more violent nonlinear
    # inverse (poly2/yj/cbrt) survive on the same fragile base.
    _base_dropped: list[str] = []
    if reject_on_drift and _drift_dropped_bases and bool(getattr(self.config, "reject_base_on_alpha_drift", True)):
        _before = drift_kept
        drift_kept = [s for s in _before if s.base_column not in _drift_dropped_bases]
        _base_dropped = [s.name for s in _before if s.base_column in _drift_dropped_bases]
        for _s in _before:
            if _s.base_column in _drift_dropped_bases:
                ledger_append(
                    self, spec_name=_s.name, stage=RejectStage.ALPHA_DRIFT_BASE,
                    reason=f"base '{_s.base_column}' dropped: its linear_residual failed the alpha-drift gate",
                    base_column=getattr(_s, "base_column", ""), transform_name=getattr(_s, "transform_name", ""),
                )
    if drift_dropped:
        logger.info(
            "[CompositeTargetDiscovery] alpha drift gate dropped %d " "linear_residual spec(s): %s",
            len(drift_dropped),
            ", ".join(f"{n}(z={z:.2f})" for n, z in drift_dropped[:5]),
        )
    if _base_dropped:
        logger.info(
            "[CompositeTargetDiscovery] alpha drift gate also dropped %d non-linear-residual spec(s) "
            "on the same drifted base(s) %s (a base whose linear residual is non-stationary is unsafe "
            "under a more violent nonlinear inverse): %s",
            len(_base_dropped), sorted(_drift_dropped_bases), _base_dropped[:5],
        )
    return drift_kept


def apply_linear_residual_diff_collapse(
    self,
    kept_specs: list,
    *,
    df: Any,
    train_idx: np.ndarray,
    y_train: np.ndarray,
    extract_column_array: Callable,
) -> list:
    """Drop ``linear_residual`` specs that collapse to ``diff`` (alpha~1, beta~0).

    A ``linear_residual`` whose fitted ``alpha`` is ~1.0 (on the data scale) and ``beta`` ~0
    carries zero information advantage over the corresponding ``diff`` spec while spending two
    fitted params; when a ``diff`` spec for the SAME base also survived, the linear_residual is
    redundant and dropped. Scale-invariant: the alpha deviation is measured as
    ``|alpha - 1| * std(base) / std(y)`` so it does not depend on the units of base / y.
    Skipped when ``collapse_linear_residual_alpha_eps`` is 0 (feature disabled) or fewer than
    two specs survived. Returns the (possibly shorter) kept-specs list.
    """
    alpha_eps = float(getattr(self.config, "collapse_linear_residual_alpha_eps", 0.05))
    if not (alpha_eps > 0 and len(kept_specs) > 1):
        return kept_specs
    diff_bases = {s.base_column for s in kept_specs if s.transform_name == "diff"}
    collapsed: list = []
    collapsed_dropped: list[tuple[str, float]] = []
    # ``float(NaN) or 1.0`` is NaN-truthy (bool(NaN) is True), so an empty/all-NaN slice would set std_y=NaN and silently disable the collapse; gate on finiteness explicitly.
    _std_y = float(np.std(y_train[np.isfinite(y_train)])) if np.isfinite(y_train).any() else 0.0
    std_y = _std_y if (np.isfinite(_std_y) and _std_y > 0) else 1.0
    for s in kept_specs:
        if s.transform_name != "linear_residual" or s.base_column not in diff_bases:
            collapsed.append(s)
            continue
        alpha = float(s.fitted_params.get("alpha", float("nan")))
        beta = float(s.fitted_params.get("beta", 0.0))
        # Reuse the pooled ``base_full[train_idx]`` (bit-identical float32 values) instead of re-extracting + re-slicing.
        base_train = self._auto_base_pool.get(s.base_column)
        if base_train is None:
            base_train = extract_column_array(df, s.base_column)[train_idx]
        base_finite = np.isfinite(base_train)
        std_base = float(np.std(base_train[base_finite])) if base_finite.any() else 1.0
        if std_base < 1e-12:
            collapsed.append(s)
            continue
        alpha_dev = abs(alpha - 1.0) * std_base / std_y
        beta_dev = abs(beta) / std_y
        if alpha_dev < alpha_eps and beta_dev < alpha_eps:
            collapsed_dropped.append((s.name, float(alpha_dev)))
            ledger_append(
                self, spec_name=s.name, stage=RejectStage.LINRES_DIFF_COLLAPSE,
                reason=f"linear_residual collapsed into diff (alpha~1, beta~0): alpha_dev={alpha_dev:.4f} beta_dev={beta_dev:.4f} < {alpha_eps}",
                base_column=getattr(s, "base_column", ""), transform_name=getattr(s, "transform_name", ""),
                numbers={"alpha_dev": float(alpha_dev), "beta_dev": float(beta_dev), "eps": float(alpha_eps)},
            )
            continue
        collapsed.append(s)
    if collapsed_dropped:
        preview = ", ".join(f"{n}(alpha_dev={d:.4f})" for n, d in collapsed_dropped[:3])
        logger.info(
            "[CompositeTargetDiscovery] collapsed %d linear_residual spec(s) into diff (alpha~1): %s",
            len(collapsed_dropped), preview,
        )
    return collapsed


def base_carrying_keep_mask(
    x_matrix: np.ndarray | None, base_values: np.ndarray, *, nbins: int, n_permutations: int = 20, seed: int = 0,
    n_cols: int | None = None, column: Callable[[int], np.ndarray] | None = None,
) -> np.ndarray:
    """Boolean keep-mask dropping the columns of ``x_matrix`` that carry the base.

    A column carries the base when its binned MI with the base is above the largest of ``n_permutations`` binned MIs of the
    same column against shuffled base values: a calibrated null, so no fixed bar is needed. Such a column makes
    ``MI(y, X)`` and ``MI(T, X)`` both large for reasons that are not the transform, which biases ``mi_gain`` (the
    composite experiment: the sign is right in 6 of 6 processes once these columns are excluded, wrong in 2 of 6 without).
    Columns that are not finite on the base's rows are kept (no evidence either way).
    """
    from .screening import _mi_pair_bin

    # ``column(j)`` reads one column as floats without a full matrix (the lazy path has no float plane); the eager path indexes the matrix.
    if column is None:
        assert x_matrix is not None  # the eager path always passes the matrix
        n_cols = x_matrix.shape[1]
        read = lambda j: x_matrix[:, j]  # noqa: E731 -- a one-line column reader is clearer than a def here
    else:
        if n_cols is None:
            raise ValueError("base_carrying_keep_mask: n_cols is required with a column reader")
        read = column
    keep = np.ones(n_cols, dtype=bool)
    if n_cols == 0 or base_values.size < 50:
        return keep
    rng = np.random.default_rng(seed)
    base = np.asarray(base_values, dtype=np.float64).ravel()
    # One MI call per permutation per column (20 per column) is kept: the batched ``null_mis_binned`` kernel draws a block-shuffled null, a different statistic,
    # so swapping it in would change which columns pass (34-F17; needs a measured equivalence before it can replace this loop).
    for j in range(n_cols):
        col = np.asarray(read(j), dtype=np.float64)
        ok = np.isfinite(col) & np.isfinite(base)
        if int(ok.sum()) < 50:
            continue
        # Shuffle only the base values on the rows the column is scored on. Permuting the whole base and then indexing with ``ok``
        # let NaN base entries land inside the mask, where the binned MI silently dropped them, so the null was computed on fewer
        # rows than mi_j (audit 34-F19).
        base_ok = base[ok]
        col_ok = col[ok]
        mi_j = _mi_pair_bin(col_ok, base_ok, nbins=nbins)
        null = max(_mi_pair_bin(col_ok, rng.permutation(base_ok), nbins=nbins) for _ in range(int(n_permutations)))
        keep[j] = not (mi_j > null)
    return keep


def compose_keep(prev_mask: np.ndarray, new_mask: np.ndarray) -> np.ndarray:
    """Mask over the original columns for a second keep-mask applied to the columns that the first kept."""
    out = np.zeros(prev_mask.shape[0], dtype=bool)
    out[np.flatnonzero(prev_mask)[new_mask]] = True
    return out
