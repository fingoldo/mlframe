"""y-scale group-aware holdout gate for ``CompositeTargetDiscovery``.

Why this exists
---------------
Discovery selects composite specs on a FORWARD statistic -- ``mi_gain`` (and an
i.i.d. honest-holdout re-score of the same quantity). Production, however, runs
the INVERSE pipeline: a model predicts the transformed target ``T`` from the
features, then reconstructs ``y = transform.inverse(T_hat, base, params)``. On a
group-aware split (whole groups/wells held out) a residual spec whose inverse
amplifies a *standardized* base by ~``std(y)`` blows up: any train/holdout base
distribution shift is multiplied through the inverse, ``y_hat`` slams the
prediction envelope, collapses to ~constant, and ``R^2`` goes sharply negative.
The forward-only screens never observe this -- which is exactly how a prod run
selected, then spent hours training, ten composite targets that every collapsed
to ``R^2 = -146`` on the group-aware test split.

What it does
------------
After the winner set is final, replicate the production predict-T -> invert-to-y
path with a TINY model on a GROUP-DISJOINT holdout carved from the training
groups, and DROP any spec whose reconstructed y-scale RMSE either collapses
(predictions degenerate to ~constant / go non-finite) or loses to the raw-y tiny
baseline by more than ``yscale_holdout_gate_tolerance``. The gate no-ops (keeps
every spec) when group ids are absent or there are too few groups to carve a
disjoint holdout -- so non-group runs and small synthetics are unaffected.

100GB-frame rule: only the narrow per-column gathers on the bounded gate sample
are materialised; no frame copy.
"""
from __future__ import annotations

from mlframe.training.composite.estimator.shared import smeared_prediction
from ._spec_shared import spec_base_columns, rmse
from ._grouped_causal_bases import grouped_causal_bases_for_frame

import logging
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mlframe.utils.log_throttle import log_throttle

from ..transforms import UnknownTransformError, get_transform
from .screening import _extract_column_array, base_arg as _base_arg
from ._causal_lag import is_causal_base_name
from mlframe.training.composite.transforms.shared import call_transform
from ._fold_refit import refit_transform_on_fold
from ._yscale_scoring import median_filled_with_std
from ._rejection_ledger import RejectStage, ledger_append
from ._rejection_ledger import gate_error_reject as _gate_error_reject

logger = logging.getLogger(__name__)


def _carve_group_disjoint(sample_idx: np.ndarray, groups_sample: np.ndarray, holdout_frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split ``sample_idx`` into (fit_idx, eval_idx) with DISJOINT groups.

    Whole groups go to one side or the other -- mirroring the production group-aware split so the
    eval rows come from groups the tiny model never trained on (the regime where the inverse blows up).
    """
    # Missing group ids form ONE group of their own (``np.unique`` kept every NaN separate and ``nan in set`` is always False, so those rows could never be held out).
    codes, uniq = pd.factorize(np.asarray(groups_sample), use_na_sentinel=False)
    perm = rng.permutation(len(uniq))
    n_eval_groups = max(1, round(len(uniq) * holdout_frac))
    eval_mask = np.isin(codes, perm[:n_eval_groups])
    return sample_idx[~eval_mask], sample_idx[eval_mask]


def _inverse_base_sensitivity(spec, base_train: np.ndarray) -> float | None:
    """|dy/dbase| of the spec's inverse for the BASE-ADDITIVE transform family, else ``None``.

    The structural-fragility class is exactly the inverse forms that re-inject the base linearly:
    ``diff``/``additive_residual`` -> ``y = T_hat + base`` (s=1); ``linear_residual*`` ->
    ``y = T_hat + alpha*base`` (s=|alpha|); ``polynomial_residual_deg2`` ->
    ``y = T_hat + a1*base + a2*base^2`` (worst-case slope |a1| + 2|a2|*p99(|base|)). Unary / ratio /
    reciprocal / chain transforms are not in this class (return None) -- their fragility, when present,
    is caught by the val-split RMSE gate, not the additive-amplification structural gate.
    """
    name = spec.transform_name
    p = dict(getattr(spec, "fitted_params", {}) or {})
    if name in ("diff", "additive_residual"):
        return 1.0
    if name in ("linear_residual", "linear_residual_robust", "linear_residual_grouped"):
        return abs(float(p.get("alpha", 1.0)))
    if name == "linear_residual_multi":
        alphas = p.get("alphas")
        if alphas is not None:
            try:
                return float(sum(abs(float(a)) for a in alphas))
            except (TypeError, ValueError):
                pass
        return abs(float(p.get("alpha", 1.0)))
    if name == "polynomial_residual_deg2":
        a1 = abs(float(p.get("alpha1", 0.0)))
        a2 = abs(float(p.get("alpha2", 0.0)))
        bmax = 0.0
        if base_train is not None:
            bf = base_train[np.isfinite(base_train)]
            if bf.size:
                bmax = float(np.percentile(np.abs(bf), 99))
        return a1 + 2.0 * a2 * bmax
    # Chain transforms (chain_linres_cbrt / chain_linres_yj / chain_linres_cbrt_qn / chain_linear_residual_yj) wrap a
    # base-additive bivariate stage (linear_residual: T1 = y - alpha*base - beta) under a unary tail (cbrt / Yeo-Johnson
    # / quantile-normal). The unary only reshapes the residual; the inverse STILL re-injects alpha*base, so the
    # group-shift fragility is identical to plain linear_residual. (Prod TVT 2026-06: linresYj / linresCbrt on
    # pf_tvt_post_p90 slipped this gate -- _inverse_base_sensitivity returned None for them -- and collapsed to
    # R^2=-146 on unseen wells while plain linres / linresR / poly2 on the same base were correctly dropped.)
    if name.startswith("chain_") and isinstance(p.get("bivariate_params"), dict):
        bp = p["bivariate_params"]
        if "alpha" in bp:  # linear_residual-family bivariate -> y = T_hat + alpha*base + beta
            return abs(float(bp.get("alpha", 1.0)))
        return 1.0  # diff / additive-residual-family bivariate re-injects base with unit sensitivity
    return None


def _between_group_variance_ratio(values: np.ndarray, inverse: np.ndarray, n_groups: int) -> float:
    """Share of the variance of ``values`` that lies between groups, adjusted for the number of groups (adjusted eta squared, in [0, 1]).

    The plain between / total ratio of group means is ~1 for ANY column when the groups are tiny (a one-row group's mean is its own value), so a base with no group
    structure looked like a per-group level. Comparing the within-group mean square (SSW / (n - k)) with the total one (SST / (n - 1)) removes that bias: it is ~0 for
    an i.i.d. column however fine the grouping, and approaches the plain ratio when the groups are large.
    """
    n = values.shape[0]
    if n <= n_groups or n < 2:
        return 0.0
    sst = float(np.sum((values - values.mean()) ** 2))
    if sst <= 0.0:
        return 0.0
    gsum = np.bincount(inverse, weights=values, minlength=n_groups)
    gcnt = np.bincount(inverse, minlength=n_groups).astype(np.float64)
    ssw = float(np.sum((values - (gsum / np.maximum(gcnt, 1.0))[inverse]) ** 2))
    return float(min(1.0, max(0.0, 1.0 - (ssw / (n - n_groups)) / (sst / (n - 1)))))


def _structurally_exempt(spec, causal_exempt: bool, target_col) -> bool:
    """True when the structural gate does not judge ``spec``: no base, a multi-base spec (logged, audit 35-F36), or a causal base."""
    base_col = getattr(spec, "base_column", "")
    if not base_col or getattr(spec, "extra_base_columns", None):  # single-base only
        # Multi-base specs are not judged by this gate. The bypass used to be silent; it is logged now (audit 35-F36).
        if base_col:
            logger.warning("structural fragility gate not applied to multi-base spec %s (extra_base_columns=%s); it passes unchecked.",
                           getattr(spec, "name", base_col), tuple(getattr(spec, "extra_base_columns", ()) or ()))
        return True
    # Causal-provenance exemption: a strictly-causal base re-injects a REAL per-row previous value at inverse, so it stays
    # in-range on unseen groups. Provenance only, never a heuristic; gated by causal_base_gate_exempt.
    return bool(causal_exempt and is_causal_base_name(base_col, target_col))


def apply_structural_fragility_gate(
    self,
    df: Any,
    kept_specs: list,
    train_idx: np.ndarray,
    y_full: np.ndarray,
) -> list:
    """Drop base-ADDITIVE specs whose inverse re-injects a PER-GROUP-LEVEL base (fragile on unseen groups).

    Mechanism (the prod TVT residual): for a base-additive inverse ``y = T_hat + s*base``, an unseen
    well's base takes values OUTSIDE the train range; the tree's ``T_hat`` is clamped to the train
    range while ``s*base`` extrapolates, so ``y_hat`` blows past the envelope. The val-split gate
    catches most of these, but val is only ONE sample of unseen wells -- a base that extrapolates
    harder on TEST than on VAL slips through (observed: addres/diff on ``expected_tvt_in_layer_p50``
    passed val at y-RMSE~14 yet collapsed to R^2=-333 on test).

    This gate detects the risk from TRAIN ALONE: a base whose variance is dominated by BETWEEN-group
    (well) level differences (``between_var/total_var > frac``) will, on unseen groups, take
    out-of-range values; combined with a base-additive inverse of sensitivity ``s``, the reconstructed
    ``y`` shifts by ``s * between_group_std`` per unseen-group level offset. When that exceeds
    ``max_amplification_ratio * std(y)`` the spec is rejected. Only meaningful under a group-aware
    split (no group ids -> no-op); non-additive transforms are out of scope (return ``None``).
    """
    cfg = self.config
    if not getattr(cfg, "structural_fragility_gate_enabled", True) or not kept_specs:
        return kept_specs
    group_ids = getattr(self, "_group_ids_for_rerank", None)
    if group_ids is None:
        return kept_specs
    group_ids = np.asarray(group_ids)
    train_idx = np.asarray(train_idx)
    try:
        y_tr = np.asarray(y_full)[train_idx].astype(np.float64)
        g_tr = group_ids[train_idx]
    except (IndexError, TypeError) as _exc:
        logger.debug("apply_structural_fragility_gate fell back to its default after %s", type(_exc).__name__)
        return kept_specs
    std_y = float(np.std(y_tr[np.isfinite(y_tr)])) if y_tr.size else 0.0
    if std_y <= 0:
        return kept_specs

    frac = float(getattr(cfg, "structural_fragility_between_group_var_frac", 0.6))
    s_min = float(getattr(cfg, "structural_fragility_min_base_sensitivity", 0.5))

    n = train_idx.size
    cap = min(int(getattr(cfg, "yscale_holdout_gate_sample_n", 30_000)), n)
    rng = np.random.default_rng(int(getattr(cfg, "random_state", 42)))
    sub = np.arange(n) if cap >= n else np.sort(rng.choice(n, size=cap, replace=False))
    rows = train_idx[sub]
    g_sub = g_tr[sub]

    survivors: list = []
    rejected: list[tuple] = []
    _causal_exempt = bool(getattr(cfg, "causal_base_gate_exempt", True))
    _tcol = getattr(self, "_target_col", None)
    for spec in kept_specs:
        if _structurally_exempt(spec, _causal_exempt, _tcol):
            survivors.append(spec)
            continue
        base_col = getattr(spec, "base_column", "")
        try:
            base = _extract_column_array(df, base_col, rows=rows).astype(np.float64)
        except Exception as e:  # the same base is read at predict: a base the gate cannot read cannot be served
            # Logged and ledgered by the helper; kept out of ``rejected``, whose summary line formats fragility numbers.
            logger.debug("y-scale gate: base column %r could not be read for spec %s: %s: %s", base_col, getattr(spec, "name", spec), type(e).__name__, e)
            _gate_error_reject(self, spec, [], RejectStage.STRUCTURAL_FRAGILITY, f"base column {base_col!r} could not be read ({type(e).__name__}: {e})")
            continue
        s = _inverse_base_sensitivity(spec, base)
        if s is None or s < s_min:
            survivors.append(spec)
            continue
        fin = np.isfinite(base)
        if int(fin.sum()) < 50:
            survivors.append(spec)
            continue
        b = base[fin]
        gg = g_sub[fin]
        total_var = float(np.var(b))
        if total_var <= 0:
            survivors.append(spec)
            continue
        uniq, inv = np.unique(gg, return_inverse=True)
        if uniq.size < 3:
            survivors.append(spec)
            continue
        ratio = _between_group_variance_ratio(b, inv, uniq.size)
        # SCALE-INVARIANT predicate: a base whose variance is dominated by BETWEEN-group (well) level
        # differences is a per-group LEVEL -- on unseen groups it takes out-of-range values and a
        # base-additive inverse (s>=s_min, already checked) re-injects them, collapsing y. The absolute
        # amplitude (s*between_std vs std_y) is NOT used: the discovery frame may be pipeline-
        # standardized, so between_std is on a different scale than std(y) and the comparison silently
        # never fired. The between/total RATIO is scale-free and is the true "per-group level" signal.
        if ratio > frac:
            rejected.append((spec.name, s, ratio))
            ledger_append(
                self, spec_name=spec.name, stage=RejectStage.STRUCTURAL_FRAGILITY,
                reason=f"between/total group-var ratio {ratio:.3f} > {frac} with base sensitivity s={s:.3g}",
                base_column=getattr(spec, "base_column", ""), transform_name=getattr(spec, "transform_name", ""),
                numbers={"between_total_ratio": float(ratio), "base_sensitivity": float(s), "frac_threshold": float(frac)},
            )
            continue
        survivors.append(spec)

    if rejected:
        logger.warning(
            "[CompositeTargetDiscovery.structural_fragility_gate] dropped %d/%d base-additive spec(s) "
            "whose inverse re-injects a per-group-level base (fragile on unseen groups, before the "
            "val-split gate even runs): %s",
            len(rejected), len(kept_specs),
            ", ".join(f"{nm}(s={s:.2g}, between/total={r:.2f})" for nm, s, r in rejected[:5]),
        )
    return survivors


def _warn_domain_check_failed(transform_name: str, exc: Exception) -> None:
    """Warn that a transform's domain_check failed; once per transform, since every spec of that transform fails the same way."""
    log_throttle(
        logger, f"yscale_gate_domain_check_failed:{transform_name}", logging.WARNING,
        "domain_check of %s failed (%s), treating all rows as valid for every spec using it", transform_name, exc,
        max_count=1,
    )


def _val_group_labels(self, val_df: Any, eval_idx: np.ndarray) -> np.ndarray | None:
    """Group labels for the val-frame eval rows, read from the configured group column, or None when there is none.

    A grouped transform cannot be forwarded or inverted without them; the alternative is what used to happen, a rejection
    that reads like an inverse collapse.
    """
    col = getattr(self.config, "engineer_causal_group_column", None) or getattr(self.config, "group_column", None)
    if not col or val_df is None:
        return None
    try:
        out: np.ndarray = np.asarray(_extract_column_array(val_df, col))[np.asarray(eval_idx)]
        return out
    except Exception as err:
        logger.info("[CompositeTargetDiscovery.yscale_gate] no group labels for the val rows (%s); grouped specs cannot be scored here.", err)
        return None

class _SharedTinyLgb:
    """The gate's tiny LightGBM, fitted by row index on the shared fit matrix so every spec reuses one binned dataset.

    ``fit_rows(x, rows, y)`` trains on ``x[rows]`` through ``_lgb_shared_fold.fit_on_rows`` (keyed on the matrix object and
    the rows); ``predict`` delegates to the booster, which predicts like the sklearn wrapper's fit.
    """

    def __init__(self, params: dict, n_estimators: int) -> None:
        self.params, self.n_estimators = params, int(n_estimators)
        self.booster_: Any = None

    def fit_rows(self, x: np.ndarray, rows: np.ndarray, y: np.ndarray) -> "_SharedTinyLgb":
        """Train on the given rows of ``x``."""
        from ._lgb_shared_fold import fit_on_rows

        self.booster_ = fit_on_rows(x, np.asarray(rows), np.asarray(y, dtype=np.float64), params=self.params, n_estimators=self.n_estimators)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """The booster's prediction."""
        return np.asarray(self.booster_.predict(X), dtype=np.float64)


def _fit_model_on(model, x: np.ndarray, valid: np.ndarray | None, y: np.ndarray):
    """Fit ``model`` on ``x`` restricted to ``valid`` (all rows when None): by row index when it supports it."""
    if hasattr(model, "fit_rows"):
        rows = np.arange(x.shape[0]) if valid is None else np.flatnonzero(valid)
        return model.fit_rows(x, rows, y)
    model.fit(x if valid is None else x[valid], y)
    return model


def _reconstruct_on_eval(transform, transform_name: str, params: dict, valid: np.ndarray, y_fit: np.ndarray, base_fit: np.ndarray,
                         base_eval: np.ndarray, x_fit: np.ndarray, x_eval: np.ndarray, build_model,
                         groups_fit: np.ndarray | None = None, groups_eval: np.ndarray | None = None) -> np.ndarray:
    """One spec's predicted y on the eval rows: forward on the valid fit rows, a tiny model on T, then the inverse.

    This is the predict path in miniature, smearing included, so the gate judges the pipeline that ships rather than a
    proxy for it. The calls go through ``call_transform``, so a grouped transform gets its group labels: called bare it
    raised "groups kwarg is required" and every grouped spec was rejected as though its inverse had collapsed. Raises
    whatever the transform or the model raises; the caller turns that into a rejection.
    """
    base_fit_v = base_fit[valid] if base_fit.ndim == 1 else base_fit[valid, :]
    g_fit = None if groups_fit is None else np.asarray(groups_fit)[valid]
    t_fit = np.asarray(call_transform(transform, "forward", y_fit[valid], base_fit_v, params, groups=g_fit), dtype=np.float64)
    model = _fit_model_on(build_model(), x_fit, valid, t_fit)
    t_hat = np.asarray(model.predict(x_eval), dtype=np.float64)

    def _inverse(t):
        """Invert a T prediction on the eval rows with this spec's transform, base, params and group labels."""
        return np.asarray(call_transform(transform, "inverse", t, base_eval, params, groups=groups_eval), dtype=np.float64)

    # Smearing for curved unary inverses (see ``estimator._smearing``): judge the conditional mean of y.
    return smeared_prediction(transform_name, model, x_fit[valid], t_fit, t_hat, _inverse)


def _fold_local_params(transform, y_fit: np.ndarray, base_fit: np.ndarray, valid: np.ndarray, groups_fit: np.ndarray | None) -> tuple[dict, np.ndarray] | None:
    """The spec's params refit on the fit rows alone with their domain mask, or None when there is nothing to refit.

    On the fallback path the "unseen group" holdout is carved out of the very rows the spec's ``fitted_params`` were fit
    on, so alpha/beta, spline knots and per-group residual levels had already seen the evaluation groups and the collapse
    test came out optimistic - most of all for the grouped and level transforms it exists to catch. ``groups_fit`` is
    None on the val-split path, where the params were fit on train and the eval rows come from another frame entirely.
    """
    if groups_fit is None:
        return None
    base_v = base_fit[valid] if base_fit.ndim == 1 else base_fit[valid, :]
    refit = refit_transform_on_fold(transform, y_fit[valid], base_v, groups_fold=groups_fit[valid])
    if refit is None:  # degenerate fold: the shipped params are the only measurement available
        return None
    fold_params, valid_fold = refit
    full = np.zeros(valid.shape, dtype=bool)
    full[np.flatnonzero(valid)[valid_fold]] = True
    return (fold_params, full) if int(full.sum()) >= 50 else None


def _fit_domain_mask(transform, transform_name: str, y_fit: np.ndarray, base_fit) -> np.ndarray:
    """The transform's domain mask on the fit rows; all-True (with a warning on failure) when the check fails or returns a misshapen mask."""
    try:
        valid = np.asarray(transform.domain_check(y_fit, base_fit), dtype=bool)
    except Exception as e:
        logger.debug("y-scale gate: domain_check raised for %s: %s: %s", transform_name, type(e).__name__, e)
        _warn_domain_check_failed(transform_name, e)
        return np.ones(y_fit.shape, dtype=bool)
    return valid if valid.shape == y_fit.shape else np.ones(y_fit.shape, dtype=bool)


def _subsample_sorted(rng: np.random.Generator, idx: np.ndarray, n_cap: int) -> np.ndarray:
    """Cap ``idx`` to ``n_cap`` rows via a sorted random draw, leaving it unchanged when already within budget."""
    idx = np.asarray(idx)
    if n_cap <= 0 or idx.size <= n_cap:
        return idx
    return np.sort(rng.choice(idx, size=n_cap, replace=False))


def _gate_eval_split(
    self, df: Any, target_col: str, kept_specs: list, feats: list[str], screen_idx: np.ndarray, y_full: np.ndarray,
    val_df: Any, val_y: np.ndarray | None, cap: int, rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, str, Any] | None:
    """Form the unseen-group evaluation split, or ``None`` (logged) when none can be formed.

    Returns ``(fit_idx, eval_idx, y_fit, y_eval, fit_groups, eval_groups, gate_mode, eval_df)``: the VAL frame when supplied (preferred), else a
    group-disjoint carve of the training groups.
    """
    cfg = self.config
    _eval_df = df  # frame the eval rows are gathered from; df (train) for the fallback path
    if val_df is not None and val_y is not None and val_y.size >= 50:
        # Preferred path: fit on TRAIN (seen wells), evaluate on the VAL frame (unseen wells); group-disjoint by construction under the group-aware split.
        fit_idx = _subsample_sorted(rng, screen_idx, cap)
        eval_idx = _subsample_sorted(rng, np.arange(val_y.size), cap)
        # Engineered grouped causal features / bases exist only on the discovery frame; build them on val from val_y.
        _eval_df = grouped_causal_bases_for_frame(self, val_df, val_y, target_col, [*feats, *(c for s in kept_specs for c in spec_base_columns(s))])
        y_fit = y_full[fit_idx].astype(np.float64)
        y_eval = val_y[eval_idx].astype(np.float64)
        _fit_groups = None  # the params were fit on train and the eval rows come from the val frame: no refit needed
        _eval_groups = _val_group_labels(self, val_df, eval_idx)
        _gate_mode = "val-split"
    else:
        # Fallback: carve a group-disjoint holdout out of the training groups themselves.
        group_ids = getattr(self, "_group_ids_for_rerank", None)
        if group_ids is None:
            logger.info(
                "[CompositeTargetDiscovery.yscale_gate] no val frame and no group ids -- gate skipped "
                "(the inverse-collapse regime is unseen-group; nothing to validate against)."
            )
            return None
        group_ids = np.asarray(group_ids)
        sample_idx = _subsample_sorted(rng, screen_idx, cap)
        try:
            groups_sample = group_ids[sample_idx]
        except (IndexError, TypeError):
            logger.warning("[CompositeTargetDiscovery.yscale_gate] group ids not row-aligned -- gate skipped.")
            return None
        min_groups = int(getattr(cfg, "yscale_holdout_gate_min_groups", 4))
        if np.unique(groups_sample).size < min_groups:
            logger.info(
                "[CompositeTargetDiscovery.yscale_gate] only %d group(s) in the gate sample (<%d) and no "
                "val frame -- cannot carve a disjoint holdout; gate skipped.",
                np.unique(groups_sample).size, min_groups,
            )
            return None
        fit_idx, eval_idx = _carve_group_disjoint(sample_idx, groups_sample, float(getattr(cfg, "yscale_holdout_gate_holdout_group_frac", 0.3)), rng)
        y_fit = y_full[fit_idx].astype(np.float64)
        y_eval = y_full[eval_idx].astype(np.float64)
        _fit_groups = group_ids[fit_idx]  # the spec's params saw the holdout groups; refit them on the fit groups alone
        _eval_groups = group_ids[eval_idx]
        _gate_mode = "train-group-holdout"
    if fit_idx.size < 50 or eval_idx.size < 50:
        logger.info("[CompositeTargetDiscovery.yscale_gate] unseen-group eval set too small -- gate skipped.")
        return None
    return fit_idx, eval_idx, y_fit, y_eval, _fit_groups, _eval_groups, _gate_mode, _eval_df


def _select_worst_candidate(scored: list, y_eval: np.ndarray, fit_values: np.ndarray) -> np.ndarray:
    """The candidate reconstruction with the largest y-RMSE, scored after the judge's fill (``fit_values``, the rows the fit used).

    A NaN score counts as the worst. ``max()`` over NaN keys depended on the candidate order (audit 35-F34).
    """
    def _key(h: np.ndarray) -> float:
        """RMSE after the fill, with NaN as +inf."""
        score = rmse(y_eval, median_filled_with_std(h, fit_values)[0])
        return float(score) if np.isfinite(score) else float("inf")

    return max(scored, key=_key)


def _judge_reconstruction(
    self, spec: Any, y_hat: np.ndarray, y_fit: np.ndarray, valid: np.ndarray, y_eval: np.ndarray, y_eval_std: float, raw_rmse: float, tol: float,
    rejected: list[tuple[str, str, float]],
) -> bool:
    """Judge one spec's worst-case eval reconstruction against the raw-y baseline: True when it survives, else records the rejection and returns False."""
    finite = np.isfinite(y_hat)
    n_finite = int(finite.sum())
    _led_kw = dict(base_column=getattr(spec, "base_column", ""), transform_name=getattr(spec, "transform_name", ""))
    if n_finite < max(50, int(0.5 * y_hat.size)):
        _r = f"non-finite inverse ({n_finite}/{y_hat.size} finite)"
        rejected.append((spec.name, _r, float("inf")))
        ledger_append(self, spec_name=spec.name, stage=RejectStage.YSCALE_HOLDOUT, reason=_r,
                      numbers={"n_finite": n_finite, "n_total": int(y_hat.size)}, **_led_kw)
        return False
    y_hat, pred_std = median_filled_with_std(y_hat, y_fit[valid])  # score what predict() ships, on every eval row
    if y_eval_std > 0 and pred_std < 1e-4 * y_eval_std:
        _r = f"collapsed (pred_std={pred_std:.3g} vs y_std={y_eval_std:.3g})"
        rejected.append((spec.name, _r, float("inf")))
        ledger_append(self, spec_name=spec.name, stage=RejectStage.YSCALE_HOLDOUT, reason=_r,
                      numbers={"pred_std": pred_std, "y_eval_std": y_eval_std}, **_led_kw)
        return False
    rmse_y = rmse(y_eval, y_hat)
    if not np.isfinite(rmse_y) or rmse_y > raw_rmse * tol:
        _r = f"y-RMSE={rmse_y:.4g} > raw {raw_rmse:.4g} x {tol:.2f}"
        rejected.append((spec.name, _r, float(rmse_y)))
        ledger_append(self, spec_name=spec.name, stage=RejectStage.YSCALE_HOLDOUT, reason=_r,
                      numbers={"rmse_y": float(rmse_y), "raw_rmse": float(raw_rmse), "tol": float(tol)}, **_led_kw)
        return False
    object.__setattr__(spec, "yscale_holdout_rmse", float(rmse_y))
    object.__setattr__(spec, "yscale_holdout_raw_rmse", float(raw_rmse))
    return True


def _log_gate_outcome(rejected: list[tuple[str, str, float]], n_specs: int, gate_mode: str, raw_rmse: float, tol: float) -> None:
    """Log which specs the y-scale holdout gate dropped, or that all passed."""
    if rejected:
        logger.warning(
            "[CompositeTargetDiscovery.yscale_gate] dropped %d/%d spec(s) that collapse on the "
            "%s y-scale eval (raw-y baseline RMSE=%.4g, tol=%.2f): %s",
            len(rejected), n_specs, gate_mode, raw_rmse, tol,
            ", ".join(f"{n}({why})" for n, why, _ in rejected),
        )
    else:
        logger.info(
            "[CompositeTargetDiscovery.yscale_gate] all %d spec(s) passed the %s "
            "y-scale eval (raw-y baseline RMSE=%.4g).", n_specs, gate_mode, raw_rmse,
        )


def apply_yscale_holdout_gate(
    self,
    df: Any,
    target_col: str,
    kept_specs: list,
    usable_features: Sequence[str],
    screen_idx: np.ndarray,
    y_full: np.ndarray,
    val_df: Any = None,
    val_y: np.ndarray | None = None,
) -> list:
    """Drop specs whose predict-T -> invert-to-y pipeline collapses on UNSEEN groups.

    Evaluation set, in priority order:

    1. **The VAL split** (``val_df`` + ``val_y``) when supplied -- the production unseen-WELL
       distribution. Train groups and val groups are DISJOINT under the group-aware split, so fitting a
       tiny model on a train subsample and predicting on a val subsample reproduces the exact regime
       where a residual inverse extrapolates: the held-out wells' base values fall outside the train
       range, the tree's T_hat is clamped, ``y = T_hat + alpha*base`` blows past the envelope and
       collapses (R^2 << 0). A holdout carved from TRAIN groups CANNOT show this -- its base stays
       in-distribution -- which is why the train-group gate passed specs that then collapsed on test.
    2. **Group-disjoint carve from train** (fallback) when no val frame is available but group ids are.

    The discovery frame ``df`` is TRAIN-only, so the val split must be supplied as a separate frame
    (``val_df``, same feature columns) + its targets (``val_y``); the gate fits on ``df``/``y_full`` and
    evaluates the inversion on ``val_df``/``val_y``.

    Returns the surviving spec list (possibly empty -- the CORRECT outcome when every candidate
    collapses: better to train no composite than ten doomed ones). No-ops when the gate is disabled,
    there are no specs, or no usable unseen-group evaluation set can be formed.
    """
    cfg = self.config
    if not getattr(cfg, "yscale_holdout_gate_enabled", True) or not kept_specs:
        return kept_specs

    screen_idx = np.asarray(screen_idx)
    cap = int(getattr(cfg, "yscale_holdout_gate_sample_n", 30_000))
    rng = np.random.default_rng(int(getattr(cfg, "random_state", 42)))

    feats, val_y = list(usable_features), (None if val_y is None else np.asarray(val_y))
    split = _gate_eval_split(self, df, target_col, kept_specs, feats, screen_idx, y_full, val_df, val_y, cap, rng)
    if split is None:
        return kept_specs
    fit_idx, eval_idx, y_fit, y_eval, _fit_groups, _eval_groups, _gate_mode, _eval_df = split

    x_fit = self._build_feature_matrix(df, feats, fit_idx)
    x_eval = self._build_feature_matrix(_eval_df, feats, eval_idx)
    y_eval_std = float(np.std(y_eval))
    # The forward pass over the fit rows needs their group labels. On the val-split path ``_fit_groups`` is None on purpose (the params were fit on train, so the
    # fold-local refit is skipped), but a grouped transform still cannot be forwarded without labels: read them from the training frame.
    _fit_labels = _fit_groups if _fit_groups is not None else _val_group_labels(self, df, fit_idx)

    n_estimators = int(getattr(cfg, "tiny_model_n_estimators", 60))
    num_leaves = int(getattr(cfg, "tiny_model_num_leaves", 15))
    learning_rate = float(getattr(cfg, "tiny_model_learning_rate", 0.1))
    rs = int(getattr(cfg, "random_state", 42))

    def _tiny():
        """A fresh tiny model with the gate's configured capacity; the specs share each fit matrix's binned dataset."""
        from ._lgb_shared_fold import lgb_params

        return _SharedTinyLgb(lgb_params(num_leaves=num_leaves, learning_rate=learning_rate, random_state=rs, deterministic=False,
                                         num_threads=1), n_estimators)  # tiny model: one thread (see _honest_rmse_gate)

    def _fit_predict(y_target_fit: np.ndarray, valid_fit: np.ndarray | None = None) -> np.ndarray:
        """Fit a fresh tiny model on ``y_target_fit`` (optionally row-masked by ``valid_fit``, e.g. to drop out-of-domain rows for a transformed target) and predict on the shared unseen-group eval matrix ``x_eval``."""
        model = _fit_model_on(_tiny(), x_fit, valid_fit, y_target_fit if valid_fit is None else y_target_fit[valid_fit])
        return np.asarray(model.predict(x_eval), dtype=np.float64)

    # Raw-y tiny baseline on the SAME group-disjoint split (apples-to-apples).
    try:
        raw_pred = _fit_predict(y_fit)
        raw_rmse = rmse(y_eval, raw_pred)
    except Exception as exc:  # -- baseline failure -> can't gate, keep all
        logger.warning("[CompositeTargetDiscovery.yscale_gate] raw-y baseline fit failed (%s); gate skipped.", exc)
        return kept_specs
    if not np.isfinite(raw_rmse) or raw_rmse <= 0:
        return kept_specs

    tol = float(getattr(cfg, "yscale_holdout_gate_tolerance", 1.10))
    survivors: list = []
    rejected: list[tuple[str, str, float]] = []

    for spec in kept_specs:
        try:
            transform = get_transform(spec.transform_name)
        except UnknownTransformError:
            # Not in the registry, so it cannot be served either: keeping it would ship a spec no predict can invert.
            _gate_error_reject(self, spec, rejected, RejectStage.YSCALE_HOLDOUT, "transform is not registered")
            continue
        params = dict(spec.fitted_params)
        base_cols = spec_base_columns(spec)
        base_fit = _base_arg(df, base_cols, fit_idx)
        base_eval = _base_arg(_eval_df, base_cols, eval_idx)
        valid = _fit_domain_mask(transform, spec.transform_name, y_fit, base_fit)
        if int(valid.sum()) < 50:
            # Fail closed: a spec the gate cannot judge is rejected with a ledger entry, not shipped unchecked (audit 35-F35).
            _n_valid = int(valid.sum())
            _r = f"fewer than 50 in-domain fit rows ({_n_valid}); the y-scale gate cannot judge it"
            rejected.append((spec.name, _r, float("inf")))
            ledger_append(self, spec_name=spec.name, stage=RejectStage.YSCALE_HOLDOUT, reason=_r,
                          numbers={"n_valid": _n_valid}, base_column=getattr(spec, "base_column", ""),
                          transform_name=getattr(spec, "transform_name", ""))
            continue
        # Two reconstructions, and the spec has to survive the worse of them: the one its shipped params give (what predict will actually do), and the one
        # params refit on the fit groups alone give (leak-free, since on the fallback path the "unseen" holdout groups are carved out of the very rows the
        # shipped params were fit on).
        candidates = [(params, valid)]
        fold = _fold_local_params(transform, y_fit, base_fit, valid, _fit_groups)
        if fold is not None:
            candidates.append(fold)
        try:
            scored = [_reconstruct_on_eval(transform, spec.transform_name, p, v, y_fit, base_fit, base_eval,
                                           x_fit, x_eval, _tiny, _fit_labels, _eval_groups) for p, v in candidates]
        except Exception as exc:
            logger.debug("y-scale gate: fit/inverse raised for spec %s: %s: %s", getattr(spec, "name", spec), type(exc).__name__, exc)
            _gate_error_reject(self, spec, rejected, RejectStage.YSCALE_HOLDOUT, f"fit/inverse raised {type(exc).__name__}: {exc}")
            continue
        y_hat = _select_worst_candidate(scored, y_eval, y_fit[valid])

        if _judge_reconstruction(self, spec, y_hat, y_fit, valid, y_eval, y_eval_std, raw_rmse, tol, rejected):
            survivors.append(spec)

    _log_gate_outcome(rejected, len(kept_specs), _gate_mode, raw_rmse, tol)
    return survivors
