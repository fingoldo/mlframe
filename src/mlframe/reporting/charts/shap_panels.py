"""SHAP post-fit diagnostic panels (compute-gated).

Two matplotlib-native panels off ONE explainer + ONE SHAP-value computation:

* the beeswarm (summary) -- every feature's |SHAP| distribution, ranked top-down by mean |SHAP|
  so the model's headline drivers sit at the top;
* the top-K dependence scatters PACKED INTO A GRID (>= ``DEPENDENCE_GRID_COLS`` panels per figure, not one
  stacked figure per feature) -- each panel shows how that feature's value maps to its SHAP contribution and
  carries an AUTO-INTERPRETATION in its title: the monotone direction (Spearman of value vs SHAP), the SHAP
  impact range, and whether the curve is SMOOTH (a simple directional effect) or STEP/DISCONTINUOUS (a sharp
  learned threshold, with the threshold value marked) or non-monotone (interaction / mixed effect).

Compute gate (``is_tree_model``): tree models get ``shap.TreeExplainer`` which is exact and fast
(polynomial in tree size, independent of background size) -> a default-on diagnostic candidate.
Non-tree models fall back to ``shap.KernelExplainer``, whose cost is O(n_background * 2^features-ish)
sampling -- SLOW -- so it is OPT-IN (``allow_kernel=True``) and runs on a much smaller row cap.

Efficiency contract:
* rows are subsampled to ``max_rows`` BEFORE any SHAP work, STRATIFIED to keep the high-|error| / tail
  rows (``subsample_preserving_extremes`` on a residual / score proxy) so the tail the headline metrics
  quote is never silently dropped;
* the explainer is built ONCE and ``shap_values`` computed ONCE -- reused for the beeswarm and EVERY
  dependence plot (never one explainer / recompute per feature);
* KernelExplainer additionally caps the background to ``kernel_background`` rows (k-means summary) and
  the explained rows to ``kernel_max_rows`` so the opt-in path stays bounded.

Lifecycle mirrors the confidence-analysis beeswarm: snapshot ``plt.get_fignums()`` before each shap
plot, savefig, then ``_close_unless_interactive`` every figure shap opened so none leak in the registry.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from mlframe._output_paths import ensure_parent_dir
import numpy as np

from mlframe.reporting.spec import FIGSIZE_BANNER

try:
    import matplotlib.pyplot as plt
except ImportError:  # plt-using paths are guarded; matplotlib-less envs skip plotting
    plt = None  # type: ignore[assignment]

from mlframe.reporting.charts._layout import figsize_for_grid, pack_panels, base_for as _base_for  # noqa: F401  (pack_panels re-exported for grid composers / parity with pdp_ice)
from mlframe.reporting.charts._rank_stats import spearman
from mlframe.reporting.charts._coerce_shared import coerce_float_2d as _coerce_float_2d
from mlframe.reporting.charts._sampling import subsample_preserving_extremes
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

# Default row cap for the FAST (tree) path. TreeExplainer cost is ~linear in rows (per-row tree traversal), so this cap
# is the wall-time lever; the beeswarm density + the mean-|SHAP| feature ranking SATURATE well below 20k. Set to 8k
# (was 20k): measured on a 15-feature GBDT the top-6 dependence-panel feature set is IDENTICAL at 8k vs 20k and the
# mean-|SHAP| importances match to plotting tolerance, while the explain cost drops ~2.4x (3.78s -> 1.57s). The
# stratified subsample already force-keeps the high-|score| tail rows, so shrinking the random bulk does not drop the
# extreme points the beeswarm exists to show.
DEFAULT_MAX_ROWS: int = 8_000
# Number of top-|SHAP| features to draw a dependence scatter for. The beeswarm shows all; dependence
# plots past ~6 become an unreadable wall of small panels.
DEFAULT_TOP_K: int = 6
# Tail rows force-kept by the stratified subsample (the high-|score-proxy| rows the metrics quote).
_K_EXTREMES: int = 200
# KernelExplainer is SLOW; the opt-in path caps both the background summary and the explained rows hard.
KERNEL_BACKGROUND: int = 100
KERNEL_MAX_ROWS: int = 500

# Dependence panels are packed into a grid (>= this many per figure) instead of one-per-figure stacked
# vertically, so a top_k=6 run is ONE 2x3 figure rather than six stacked plots wasting screen height.
DEPENDENCE_GRID_COLS: int = 2
# A dependence curve is judged DISCONTINUOUS/STEP when the largest local jump in the value-sorted, smoothed
# SHAP curve exceeds this fraction of the curve's overall SHAP range -- i.e. the model has a sharp threshold
# in that feature rather than a gradual effect.
# Visibility floor only: the jump must be a readable fraction of the SHAP range before it is worth calling a step
# (a flat, noisy curve can produce a large z from nothing). Measured on the same synthetics: 0.058-0.062 for a real
# step, 0.019-0.021 for a smooth curve. This was 0.33, which SMOOTHING makes unreachable -- a step spread over the
# running-mean window never produces a single diff that large, so the step branch effectively never fired.
_STEP_JUMP_FRAC: float = 0.03
# The real test: robust sigmas by which the largest jump exceeds the curve's own typical jump. Scale-free, so it
# does not move with n the way the fraction rule did.
_STEP_JUMP_Z: float = 8.0
# Below this many finite (value, shap) points a per-feature interpretation is unreliable, so the panel just
# scatters without a verdict (never raises -- best-effort diagnostic).
_MIN_INTERP_POINTS: int = 20

# Substrings in a model's class MRO that mark a tree / GBDT model TreeExplainer handles exactly+fast.
_TREE_MARKERS: Tuple[str, ...] = (
    "randomforest", "extratrees", "decisiontree", "gradientboosting", "histgradientboosting",
    "xgb", "lgbm", "lightgbm", "catboost", "isolationforest", "baggingclassifier", "baggingregressor",
)


@dataclass
class ShapPanelsResult:
    """Outcome of :func:`shap_summary_and_dependence`.

    ``figures`` are the (still-open unless closed) matplotlib figures in draw order: beeswarm first,
    then the grouped dependence-grid figure(s) (top-K panels packed >= ``DEPENDENCE_GRID_COLS`` per
    figure, each auto-interpreted). ``paths`` are the files written (parallel to the plot kinds). ``top_features`` / ``mean_abs_shap`` rank the features by mean |SHAP| (descending).
    ``explainer_kind`` is ``"tree"`` / ``"kernel"``. ``skipped`` is a reason string when nothing ran.
    """

    figures: List[Any]
    paths: List[str]
    top_features: List[str]
    mean_abs_shap: np.ndarray
    explainer_kind: str
    skipped: Optional[str] = None


def is_tree_model(model: Any) -> bool:
    """True iff ``model`` is a tree / GBDT estimator ``shap.TreeExplainer`` handles exactly and fast.

    Drives the default gate: tree -> cheap exact explainer (default-on candidate); non-tree -> the
    slow sampling KernelExplainer (opt-in). Detection walks the class MRO names (so wrapped / subclassed
    estimators are caught) and also honours an explicit ``_is_tree`` marker an adapter may set.
    """
    if model is None:
        return False
    if bool(getattr(model, "_is_tree", False)):
        return True
    for klass in type(model).__mro__:
        name = klass.__name__.lower()
        if any(marker in name for marker in _TREE_MARKERS):
            return True
    return False


_CATBOOST_MULTI_OUTPUT_LOSS_PREFIXES: tuple = (
    "multilogloss", "multicrossentropy", "multiclass", "multiquantile", "multirmse",
)


def _is_multi_output_catboost(model: Any) -> bool:
    """True iff ``model`` is a CatBoost estimator trained with a multi-output leaf-value loss (MultiLogloss /
    MultiCrossEntropy, the multilabel losses; MultiClass / MultiClassOneVsAll, the multiclass losses; MultiQuantile,
    the quantile-regression loss; MultiRMSE, the native multi-target-regression loss -- these all carry one leaf
    value per output (class / quantile alpha / regression target), the same N-values-per-leaf layout that crashes
    shap's parser) -- see the caller for why shap's CatBoost parser crashes on these. Detected via
    ``get_all_params()['loss_function']`` (present on every fitted CatBoost estimator); matched by PREFIX rather
    than exact equality because CatBoost appends its own params to the loss string (e.g.
    ``"MultiQuantile:alpha=0.1,0.5,0.9"``, caught live via a fuzz combo: quantile_regression target -- an exact-set
    membership check would never match since the alpha suffix varies per model). Any lookup failure (non-CatBoost
    model, unfitted, API drift) is treated as "not the risky case" so this never masks an unrelated model type as
    tree/non-tree.
    """
    get_params = getattr(model, "get_all_params", None)
    if not callable(get_params):
        return False
    try:
        loss = str(get_params().get("loss_function", "")).lower()
    except Exception as e:
        log_throttle(logger, "shap_panels._is_multi_output_catboost", logging.WARNING, "get_all_params() probe failed (%s: %s) -- treating as not the CatBoost multi-output risky case", type(e).__name__, e)
        return False
    return loss.startswith(_CATBOOST_MULTI_OUTPUT_LOSS_PREFIXES)


def _model_has_catboost_embedding_features(model: Any) -> bool:
    """True iff ``model`` is a fitted CatBoost estimator with one or more ``embedding_features``.

    See the caller for why shap's own CatBoost Pool-rebuild path (which forwards only ``cat_features``) can't
    carry these through safely. Any lookup failure (non-CatBoost model, unfitted, API drift) is treated as "not
    the risky case", matching ``_is_multi_output_catboost``'s own fail-open convention.
    """
    get_indices = getattr(model, "get_embedding_feature_indices", None)
    if not callable(get_indices):
        return False
    try:
        return bool(get_indices())
    except Exception as e:
        log_throttle(logger, "shap_panels._model_has_catboost_embedding_features", logging.WARNING, "get_embedding_feature_indices() probe failed (%s: %s) -- treating as not the risky case", type(e).__name__, e)
        return False


def _as_category_or_none(col: Any) -> Any:
    """``col`` cast to 'category', or ``None`` when it holds unhashable elements (the column then stays object, like the probe leaves the vector columns)."""
    try:
        return col.astype("category")
    except TypeError as exc:
        logger.debug("SHAP carrier: column %r stays object (%s)", getattr(col, "name", None), exc)
        return None


def _carrier_with_categoricals(X: Any) -> Any:
    """Return ``X`` with object/string columns cast to pandas 'category' dtype (a new frame via assign -- untouched
    numeric blocks are reused, so no whole-frame copy on a possibly-huge carrier; the caller's frame is not mutated).

    ``shap.TreeExplainer`` runs the model's own ``predict`` internally, and LightGBM/other tree backends reject raw
    object/string feature columns ("could not convert string to float" / "categorical_feature do not match") -- they
    need 'category' dtype (the form they were trained on). Without this the ENTIRE SHAP panel was silently absent
    (dispatcher broad-except) for any model trained with string categoricals (surfaced by the 300k fuzz-profile loop
    on MRMR-engineered / string-cat combos). Non-pandas carriers and already-numeric/category columns are untouched.
    """
    import pandas as pd
    if not isinstance(X, pd.DataFrame):
        return X
    obj_cols = [c for c in X.columns if not (X[c].dtype.kind in "iufb" or isinstance(X[c].dtype, pd.CategoricalDtype))]
    # An object column holding non-scalar elements (e.g. a materialized embedding column reaching pandas as a
    # list per row) makes pandas' Categorical factorize() raise "TypeError: unhashable type: 'numpy.ndarray'" --
    # lists/arrays can't hash into the category-uniquing table. Drop such columns from the cast set (a single
    # embedding vector isn't a meaningful category anyway); they stay object dtype and the SHAP call downstream
    # either handles them natively (embedding_features) or fails on its own terms, same as any unsupported dtype.
    # Only the first non-null values are inspected (a column of per-row vectors is non-scalar from its first row): walking every value of every object column
    # of a 1M-row frame was ~10M Python isinstance calls (21-F14). A later non-scalar value still ends in the TypeError guard below.
    obj_cols = [c for c in obj_cols if not any(isinstance(v, (list, tuple, np.ndarray)) for v in X[c].dropna().iloc[:_NONSCALAR_PROBE_ROWS])]
    if not obj_cols:
        return X
    cast = {c: cat for c in obj_cols if (cat := _as_category_or_none(X[c])) is not None}
    return X.assign(**cast) if cast else X


def _xgboost_base_score_patched_config_json(model: Any) -> Optional[str]:
    """Return a corrected ``save_config()`` JSON string for an XGBoost model whose ``base_score`` is a
    bracketed single-value array string (e.g. ``"[4.1309687E-1]"``), or ``None`` if this model isn't
    XGBoost / isn't in that shape / any lookup fails.

    XGBoost 3.x's ``Booster.save_config()`` always emits ``base_score`` this way (reproduced directly: a
    freshly-fit ``XGBClassifier`` on this xgboost version round-trips its config with the bracketed form
    even right after ``load_config()`` is fed a plain scalar -- ``save_config()`` re-derives the array
    form from the booster's own internal state every time, so mutating the booster in place cannot make
    a LATER ``save_config()`` call return the scalar form). It is XGBoost's own on-disk representation,
    not a corruption. See ``_construct_tree_explainer_with_xgb_base_score_shim`` for how this is actually
    used: a SCOPED monkeypatch of ``save_config`` around one ``shap.TreeExplainer(model)`` retry, not a
    persistent rewrite of the model.
    """
    get_booster = getattr(model, "get_booster", None)
    booster = get_booster() if callable(get_booster) else (model if type(model).__name__ == "Booster" else None)
    if booster is None or not hasattr(booster, "save_config"):
        return None
    try:
        import orjson

        cfg = orjson.loads(booster.save_config())
        param = cfg["learner"]["learner_model_param"]
        base_score = param.get("base_score")
        if not isinstance(base_score, str):
            return None
        stripped = base_score.strip()
        if not (stripped.startswith("[") and stripped.endswith("]")):
            return None
        values = orjson.loads(stripped)
        if len(values) != 1:
            return None
        param["base_score"] = repr(float(values[0]))
        return orjson.dumps(cfg).decode("utf-8")
    except Exception as e:
        logger.warning("XGBoost base_score config patch skipped (%s: %s)", type(e).__name__, e)
        return None


def _construct_tree_explainer_with_xgb_base_score_shim(model: Any) -> Any:
    """``shap.TreeExplainer(model)``, retried once with a SCOPED, restored monkeypatch of the XGBoost
    booster's ``save_config()`` if construction fails with the exact incompatibility between XGBoost
    3.x's ``base_score`` config serialization (a bracketed single-value array string) and an
    older/pinned shap build's ``XGBTreeModelLoader``, which does a bare
    ``float(learner_model_param["base_score"])`` and raises ``ValueError: could not convert string to
    float: '[4.1309687E-1]'`` -- observed live (a real CI training run, XGBClassifier, both val and test
    SHAP panels silently lost via the dispatcher's broad except). A newer shap build that already
    tolerates or bypasses this (e.g. via ``ast.literal_eval`` or a UBJSON-based loader) never raises
    here, so this shim only ever engages on the builds that need it.

    Any other ``ValueError``, or an XGBoost model whose config isn't in the bracketed-single-value
    shape ``_xgboost_base_score_patched_config_json`` expects, re-raises unchanged so the caller's
    existing broad except still handles it (never masks an unrelated failure as "fixed").
    """
    import shap  # required dep; the caller (shap_summary_and_dependence) already imports it too

    try:
        return shap.TreeExplainer(model)
    except ValueError:
        get_booster = getattr(model, "get_booster", None)
        booster = get_booster() if callable(get_booster) else None
        fixed_json = _xgboost_base_score_patched_config_json(model) if booster is not None else None
        if fixed_json is None or booster is None:
            raise
        original_save_config = booster.save_config
        booster.save_config = lambda: fixed_json
        try:
            return shap.TreeExplainer(model)
        finally:
            booster.save_config = original_save_config


_NONSCALAR_PROBE_ROWS = 1000


def _carrier_and_names(X: Any, feature_names: Optional[Sequence[str]]) -> Tuple[Any, List[str]]:
    """``(carrier_for_shap, names)`` without the float matrix: a caller that reads only a row subset converts that subset itself (21-F14).

    ``carrier_for_shap`` keeps the original frame flavour where it has columns (shap indexes column-by-column and labels axes from it); a bare ndarray carrier is
    returned as-is. Object/string columns are cast to 'category' so shap's internal tree-model predict accepts them (see ``_carrier_with_categoricals``).
    """
    if hasattr(X, "columns") and not isinstance(X, np.ndarray):
        names = [str(c) for c in X.columns]
        return _carrier_with_categoricals(X), (list(feature_names) if feature_names is not None else names)
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_cols = arr.shape[1]
    return arr, (list(feature_names) if feature_names is not None else [f"f{i}" for i in range(n_cols)])


def _as_frame_and_names(X: Any, feature_names: Optional[Sequence[str]]) -> Tuple[Any, np.ndarray, List[str]]:
    """Return ``(carrier_for_shap, values_2d, names)``; ``values_2d`` is the float view used only for the residual proxy + dependence x-values, never a frame copy."""
    carrier, names = _carrier_and_names(X, feature_names)
    vals = X.to_numpy() if hasattr(X, "columns") and not isinstance(X, np.ndarray) and hasattr(X, "to_numpy") else np.asarray(carrier)
    return carrier, _coerce_float_2d(vals), names


# How many times the row cap the score proxy is allowed to score. The proxy only has to FIND the extreme rows, and
# the tail of a 10x pool is the tail of the data for this purpose; scoring all n rows to choose 8k of them was a
# full-data inference pass inside a diagnostic whose whole cost story is the cap.
_SCORE_PROXY_POOL_FACTOR: int = 10


def _pooled_score_proxy(model: Any, carrier: Any, n: int, cap: int, seed: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """``(pool_idx, proxy)``: the score proxy over a random pool of at most ``cap * _SCORE_PROXY_POOL_FACTOR`` rows, never the whole frame.

    ``proxy[k]`` scores row ``pool_idx[k]``; the caller picks its ``cap`` rows from the pool and maps back through ``pool_idx``.
    """
    pool_idx = np.arange(n)
    if n > cap * _SCORE_PROXY_POOL_FACTOR:
        pool_idx = np.sort(np.random.default_rng(seed).choice(n, size=cap * _SCORE_PROXY_POOL_FACTOR, replace=False))
    proxy = _score_proxy(model, _row_subset(carrier, pool_idx) if pool_idx.size != n else carrier, pool_idx.size)
    return pool_idx, proxy


def _score_proxy(model: Any, carrier: Any, n: int) -> Optional[np.ndarray]:
    """A per-row magnitude proxy so the subsample keeps the tail rows (large |score| / |residual|).

    Uses the model's own output (decision_function / predict_proba positive / predict) centred to its
    median, so the extreme-magnitude rows -- the ones a beeswarm tail and the headline metrics care
    about -- are force-kept. Returns ``None`` when no usable output (then the subsample is plain random).
    """
    for attr in ("decision_function", "predict_proba", "predict"):
        fn = getattr(model, attr, None)
        if not callable(fn):
            continue
        try:
            out = np.asarray(fn(carrier))
        except Exception as e:  # non-fatal by design, but the lost tail preservation is stated (21-F15)
            log_throttle(
                logger, f"shap_panels._score_proxy.{attr}", logging.WARNING,
                "%s() failed (%s: %s) -- the SHAP subsample loses its tail-row preservation for this call and falls back to the next output or a plain random draw",
                attr, type(e).__name__, e,
            )
            continue
        if out.ndim == 2:
            out = out[:, -1] if out.shape[1] >= 2 else out.ravel()
        out = np.asarray(out, dtype=np.float64).ravel()
        if out.shape[0] != n or not np.any(np.isfinite(out)):
            continue
        med = float(np.nanmedian(out[np.isfinite(out)]))
        return out - med
    return None


def _row_subset(carrier: Any, idx: np.ndarray) -> Any:
    """Row-subset the carrier in its native format (no whole-frame copy)."""
    if isinstance(carrier, np.ndarray):
        return carrier[idx]
    if hasattr(carrier, "iloc"):  # pandas
        return carrier.iloc[idx]
    try:  # polars
        return carrier[idx]
    except Exception as e:
        logger.debug("Native polars row-subset failed (%s: %s) -- falling back to np.asarray indexing", type(e).__name__, e)
        return np.asarray(carrier)[idx]


def _shap_values_2d(sv: Any) -> np.ndarray:
    """Extract the 2-D (n_rows, n_features) SHAP matrix from a shap Explanation / array / list.

    Binary classifiers return a 3-D (rows, features, classes) Explanation under the new API (or a
    list-of-2 under the legacy one); take the positive class. Regression / single-output is already 2-D.
    """
    values = getattr(sv, "values", sv)
    if isinstance(values, list):
        values = np.stack([np.asarray(v, dtype=np.float64) for v in values], axis=-1) if len(values) > 1 else values[0]
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 3:
        if values.shape[2] <= 2:
            return values[:, :, -1]
        # More than two classes: the last class alone ranks a feature that only separates the other classes at ~0. Each feature takes the
        # class it moves most (largest mean |SHAP|), keeping the sign of that class's values.
        best_class = np.abs(values).mean(axis=0).argmax(axis=1)
        return values[:, np.arange(values.shape[1]), best_class]
    return values


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation of ``x`` vs ``y``; 0.0 when either side is constant / degenerate.

    Rank-based so it reports the MONOTONE direction of the feature-value -> SHAP relationship regardless of
    curvature -- a smooth saturating curve still reads near +/-1, which is exactly the directional read wanted.
    Ties are AVERAGE-ranked (the shared helper): the ordinal ranks this used to compute depended on row order, so a
    low-cardinality feature reported a different number after a shuffle and could disagree with the sibling panel
    that always average-ranked.
    """
    return spearman(x, y, degenerate=0.0)


@dataclass
class _DepInterp:
    """Auto-interpretation of one feature's SHAP-vs-value dependence curve."""

    direction: float  # Spearman corr of feature value vs its SHAP (sign = effect direction)
    shap_range: float  # max - min SHAP for this feature (impact magnitude)
    shape: str  # "smooth (monotone)" / "non-monotone" / "step/discontinuous"
    step_value: Optional[float]  # approximate feature value where the sharpest jump sits (step shape only)
    enough: bool  # False -> too few finite points for a reliable verdict


def _interpret_dependence(feat_vals: np.ndarray, shap_vals: np.ndarray) -> _DepInterp:
    """Classify a feature's SHAP-vs-value curve: monotone direction, impact range, and SMOOTH vs STEP shape.

    Robust by construction (never raises): drops non-finite pairs, skips the verdict below ``_MIN_INTERP_POINTS``.
    Sorts SHAP by feature value and smooths with a small running mean (de-noises the scatter so a real threshold
    stands out from per-point jitter); a STEP/discontinuity is the largest local first-difference of that smoothed
    curve exceeding ``_STEP_JUMP_FRAC`` of the overall SHAP range. A near +/-1 Spearman with NO dominant jump is a
    simple directional effect (smooth monotone); a dominant jump means the model learned a sharp threshold there.
    """
    fv = np.asarray(feat_vals, dtype=np.float64).ravel()
    sv = np.asarray(shap_vals, dtype=np.float64).ravel()
    m = np.isfinite(fv) & np.isfinite(sv)
    fv, sv = fv[m], sv[m]
    n = fv.shape[0]
    rng = float(sv.max() - sv.min()) if n else 0.0
    if n < _MIN_INTERP_POINTS or rng <= 0.0:
        return _DepInterp(direction=0.0, shap_range=rng, shape="insufficient data", step_value=None, enough=False)

    direction = _spearman(fv, sv)
    order = np.argsort(fv, kind="mergesort")
    fv_s, sv_s = fv[order], sv[order]
    # Running-mean smooth so per-point scatter (interaction noise) doesn't masquerade as a discontinuity; window
    # scales with n but stays small so a genuine threshold survives.
    win = max(3, min(15, n // 20))
    kernel = np.ones(win, dtype=np.float64) / win
    smooth = np.convolve(sv_s, kernel, mode="valid")
    if smooth.size < 2:
        smooth = sv_s
    diffs = np.abs(np.diff(smooth))
    jmax = int(np.argmax(diffs)) if diffs.size else 0
    max_jump = float(diffs[jmax]) if diffs.size else 0.0
    jump_frac = max_jump / rng if rng > 0 else 0.0
    # Robust spread of the OTHER jumps (median + MAD, so the max itself does not inflate the reference).
    others = np.delete(diffs, jmax) if diffs.size > 1 else diffs
    med = float(np.median(others)) if others.size else 0.0
    mad = float(np.median(np.abs(others - med))) if others.size else 0.0
    # How far the largest jump stands out from the curve's OWN roughness, in robust sigmas (1.4826 * MAD estimates
    # sigma for a normal). Measured on synthetic step vs smooth dependences at n = 500 / 2k / 8k: a real step scores
    # 13.8-21.6 and a smooth tanh 4.0-5.9, both stable across n -- which is exactly the stability the fixed
    # fraction-of-range rule lacked.
    jump_z = (max_jump - med) / (1.4826 * mad) if mad > 0 else float("inf")

    if jump_z >= _STEP_JUMP_Z and jump_frac >= _STEP_JUMP_FRAC:
        # Map the smoothed-curve jump index back to an approximate feature value (smoothing trims win-1 points).
        pos = min(jmax + win // 2, fv_s.shape[0] - 1)
        return _DepInterp(direction=direction, shap_range=rng, shape="step/discontinuous", step_value=float(fv_s[pos]), enough=True)
    if abs(direction) >= 0.6:
        return _DepInterp(direction=direction, shap_range=rng, shape="smooth (monotone)", step_value=None, enough=True)
    return _DepInterp(direction=direction, shap_range=rng, shape="non-monotone", step_value=None, enough=True)


def _interp_title(name: str, interp: _DepInterp) -> str:
    """Two-line panel title: the feature name, then its plain-language verdict (direction / impact / shape)."""
    if not interp.enough:
        return f"{name}\n(too few finite points -- no verdict)"
    sign = "+" if interp.direction >= 0 else "-"
    arrow = "increasing" if interp.direction >= 0 else "decreasing"
    if interp.shape == "step/discontinuous":
        verdict = f"STEP at x~{interp.step_value:.3g} -- sharp threshold (jump stands out from the curve's own roughness)"
    elif interp.shape == "smooth (monotone)":
        verdict = f"smooth monotone ({arrow}) -- simple directional effect"
    else:
        verdict = "non-monotone -- interaction / mixed effect"
    return f"{name}\n{sign}dir rho={interp.direction:+.2f}, impact={interp.shap_range:.3g}; {verdict}"


def _skipped_result(reason: str, plot_file: Optional[str], plot_outputs: Optional[str], *,
                    top_names: Optional[Sequence[str]] = None, mean_abs: Optional[np.ndarray] = None,
                    kind: str = "none") -> "ShapPanelsResult":
    """A skipped ``ShapPanelsResult`` that also WRITES the reason to the requested path.

    Every skip path used to return the reason on the dataclass only, so the rendered report showed an absent panel
    and no way to tell "not requested" from "could not be computed". Routing them all through one constructor means
    a new skip cannot forget the notice.
    """
    return ShapPanelsResult(
        [],
        _write_skip_notice(reason, plot_file, plot_outputs),
        list(top_names) if top_names is not None else [],
        mean_abs if mean_abs is not None else np.empty(0),
        kind,
        skipped=reason,
    )


def _write_skip_notice(reason: str, plot_file: Optional[str], plot_outputs: Optional[str]) -> List[str]:
    """Write a one-line "why there is no SHAP panel" figure to the requested path; returns the files written.

    Without this the skip is invisible in the rendered report: the panel is simply not there, which reads the same
    as a panel nobody asked for.
    """
    if not plot_file or plt is None:
        return []
    try:
        fig = plt.figure(figsize=FIGSIZE_BANNER)
        fig.text(0.5, 0.5, "SHAP panels not produced:\n" + reason, ha="center", va="center", fontsize=10, wrap=True)
        written = _save_figure(fig, plot_file, plot_outputs)
        plt.close(fig)
        return written
    except Exception as exc:  # a notice must never be the thing that breaks a report
        # best-effort: the skip notice is cosmetic; if it cannot be written the report proceeds without it.
        logger.debug("shap skip-notice write failed (%s: %s)", type(exc).__name__, exc)
        return []


# Matches ``renderers/matplotlib.py``'s savefig, so a Path-B image is cropped like a FigureSpec one.
_SAVE_PAD_INCHES = 0.15


def _save_figure(fig: Any, base: str, plot_outputs: Optional[str], dpi: Optional[int] = None) -> List[str]:
    """Save ``fig`` to ``base`` honouring the format(s) in ``plot_outputs`` (matplotlib raster/vector only).

    ``plot_outputs`` is the project plot-output DSL (e.g. ``"matplotlib[png]"``); shap panels are
    matplotlib-native, so only matplotlib raster/vector formats are emitted (plotly clauses are ignored
    -- there is no plotly beeswarm). When ``plot_outputs`` is empty a single ``.png`` is written.
    """
    formats = _matplotlib_formats(plot_outputs)
    written: List[str] = []
    root, ext = os.path.splitext(base)
    if ext:  # explicit extension on base path wins, regardless of the DSL
        formats = [ext.lstrip(".").lower()]
    for fmt in formats:
        path = f"{root}.{fmt}"
        try:
            # Same crop and pixel density the FigureSpec renderer uses (``renderers/matplotlib.py``). These
            # images sit beside its output in one report, and a different pad or DPI shows up as a visibly
            # different text weight and a tighter crop on otherwise identical-looking charts.
            fig.savefig(ensure_parent_dir(path), bbox_inches="tight", pad_inches=_SAVE_PAD_INCHES, **({"dpi": dpi} if dpi is not None and dpi > 0 else {}))
            written.append(path)
        except Exception as save_err:
            log_throttle(logger, "shap_panel_savefig_failed", logging.WARNING, "SHAP panel savefig failed for %s: %s", path, save_err)
    return written


def _matplotlib_formats(plot_outputs: Optional[str]) -> List[str]:
    """Matplotlib raster/vector formats requested by the DSL; defaults to ``["png"]``."""
    if not plot_outputs:
        return ["png"]
    try:
        from mlframe.reporting.output import parse_plot_output_dsl
        spec = parse_plot_output_dsl(plot_outputs)
    except Exception as e:
        logger.debug("parse_plot_output_dsl(%r) failed (%s: %s) -- defaulting to ['png']", plot_outputs, type(e).__name__, e)
        return ["png"]
    fmts: List[str] = []
    for backend, formats in spec.backends:
        if str(backend).lower() != "matplotlib":
            continue
        for f in sorted(formats):  # frozenset -> deterministic order
            fl = str(f).lower()
            if fl not in fmts:
                fmts.append(fl)
    return fmts if fmts else ["png"]


def _close_figs(figs: List[Any]) -> None:
    """Close every shap-opened figure unless inside an interactive kernel (mirror confidence-analysis)."""
    if plt is None or not figs:
        return
    try:
        from mlframe.metrics.calibration.shared import show_plots_unless_agg
        from mlframe.metrics.calibration.shared import close_unless_interactive as _close_unless_interactive
        was_shown = show_plots_unless_agg()
        _close_unless_interactive(figs, was_shown=was_shown)
    except Exception:
        for fig in figs:
            try:
                plt.close(fig)
            except Exception as e:  # noqa: PERF203 -- per-iteration fault isolation is intentional, not a hoisting candidate; nosec B110 - swallow converted to debug-log, non-fatal by design
                logger.debug("suppressed: %s", e)
                pass


def _dependence_grid_figs(
    shap_mat: np.ndarray,
    vals_sample: np.ndarray,
    cols: Sequence[int],
    names: Sequence[str],
    top_names: Sequence[str],
    *,
    max_cols: int = DEPENDENCE_GRID_COLS,
    panels_per_fig: Optional[int] = None,
) -> List[Any]:
    """Build grouped dependence-grid figure(s): each panel scatters a feature's value vs its SHAP, auto-annotated.

    Replaces the prior one-figure-per-feature stack with a packed grid (``max_cols`` per row). The per-panel title
    carries the auto-interpretation from :func:`_interpret_dependence` (direction / impact / smooth-vs-step), so the
    reader gets the conclusion without eyeballing every curve. Robust: a feature with too few finite points is still
    drawn (scatter) but labelled "no verdict"; never raises.
    """
    if plt is None or len(cols) == 0:
        return []
    # All requested panels go in ONE figure by default (a top_k of 4-6 is a clean 2x2 / 2x3); callers wanting a
    # hard cap per figure pass ``panels_per_fig``.
    chunk = panels_per_fig if panels_per_fig is not None and panels_per_fig > 0 else len(cols)
    figs: List[Any] = []
    for start in range(0, len(cols), chunk):
        block = list(cols[start : start + chunk])
        ranks = list(range(start, start + len(block)))
        n_panels = len(block)
        n_cols = min(max_cols, n_panels)
        n_rows = int(np.ceil(n_panels / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize_for_grid(n_rows, n_cols, cell_width=5.0, cell_height=4.0), squeeze=False)
        flat_axes = axes.ravel()
        for slot, (rank, col) in enumerate(zip(ranks, block)):
            ax = flat_axes[slot]
            feat_vals = np.asarray(vals_sample[:, col], dtype=np.float64).ravel()
            shap_vals = np.asarray(shap_mat[:, col], dtype=np.float64).ravel()
            name = top_names[rank] if rank < len(top_names) else (names[col] if col < len(names) else f"f{col}")
            interp = _interpret_dependence(feat_vals, shap_vals)
            finite = np.isfinite(feat_vals) & np.isfinite(shap_vals)
            ax.scatter(feat_vals[finite], shap_vals[finite], s=8, alpha=0.4, color="#3182bd", edgecolors="none")
            ax.axhline(0.0, color="#969696", lw=0.6, ls="--")
            if interp.enough and interp.shape == "step/discontinuous" and interp.step_value is not None:
                ax.axvline(interp.step_value, color="#de2d26", lw=1.0, ls=":")
            ax.set_title(_interp_title(name, interp), fontsize=8)
            ax.set_xlabel(name, fontsize=8)
            ax.set_ylabel("SHAP value", fontsize=8)
            ax.tick_params(labelsize=7)
        for empty in flat_axes[n_panels:]:  # blank the padding cells in a partial last row
            empty.set_visible(False)
        fig.suptitle("SHAP dependence -- feature value vs SHAP (auto-interpreted)", fontsize=10)
        try:
            fig.tight_layout(rect=(0, 0, 1, 0.97))
        except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design
            logger.debug("suppressed: %s", e)
            pass
        figs.append(fig)
    return figs


def shap_summary_and_dependence(
    model: Any,
    X: Any,
    *,
    feature_names: Optional[Sequence[str]] = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    top_k: int = DEFAULT_TOP_K,
    plot_file: Optional[str] = None,
    plot_outputs: Optional[str] = None,
    allow_kernel: bool = False,
    kernel_background: int = KERNEL_BACKGROUND,
    kernel_max_rows: int = KERNEL_MAX_ROWS,
    seed: int = 0,
    plot_dpi: Optional[int] = None,
) -> ShapPanelsResult:
    """Beeswarm + top-K dependence plots off ONE explainer / ONE SHAP-value computation.

    Tree models use the exact fast ``shap.TreeExplainer`` (default-on candidate). Non-tree models need
    the slow sampling ``shap.KernelExplainer`` and run only when ``allow_kernel=True`` (and on the much
    smaller ``kernel_max_rows`` / ``kernel_background`` caps). Rows are subsampled to ``max_rows`` first,
    stratified to keep the high-|score-proxy| tail. Returns a :class:`ShapPanelsResult`; a degenerate /
    skipped input returns a result with ``skipped`` set and empty figures (best-effort diagnostic).

    ``plot_file`` is the base path (extension optional); ``plot_outputs`` selects matplotlib format(s).
    """
    import shap  # required dep; let ImportError surface to the caller

    carrier, names = _carrier_and_names(X, feature_names)
    n, n_features = int(carrier.shape[0]), int(carrier.shape[1])
    if n == 0 or n_features == 0:
        return _skipped_result("empty input (no rows or no feature columns reached the explainer)", plot_file, plot_outputs)

    tree = is_tree_model(model)
    if not tree and not allow_kernel:
        return _skipped_result(
            "non-tree model; KernelExplainer is slow -- pass allow_kernel=True to opt in", plot_file, plot_outputs,
        )
    _cb_skip = _catboost_unsupported_skip(model, tree, plot_file, plot_outputs)
    if _cb_skip is not None:
        return _cb_skip

    cap = max_rows if tree else min(max_rows, kernel_max_rows)
    pool_idx, proxy = _pooled_score_proxy(model, carrier, n, cap, seed)
    idx = pool_idx[subsample_preserving_extremes(
        np.arange(pool_idx.size), sample_size=min(cap, pool_idx.size), extreme_values=proxy,
        k_extremes=_K_EXTREMES, rng=seed,
    )]
    X_sample = _row_subset(carrier, idx)
    vals_sample = _coerce_float_2d(X_sample.to_numpy() if hasattr(X_sample, "to_numpy") else np.asarray(X_sample))

    if tree:
        try:
            from mlframe.inference.tree_shap import TreeExplainer as _TreeExplainer, is_supported as _tree_supported

            if _tree_supported(model):
                # mlframe's own TreeSHAP computes the values; the public library only draws below
                shap_values = _TreeExplainer(model).explain(X_sample)
            else:
                explainer = _construct_tree_explainer_with_xgb_base_score_shim(model)
                shap_values = explainer(X_sample, check_additivity=False)
        except Exception as _shap_exc:
            # Tree-SHAP on categorical / text / non-pandas frames is fragile across shap + backend versions. shap runs
            # the model's OWN predict internally, so the carrier must be in the exact form each backend expects: shap
            # may float-convert a string-categorical column (ValueError "could not convert string to float"); LightGBM
            # raises on a category-set mismatch ("categorical_feature do not match"); CatBoost raises its own
            # CatBoostError on a polars String / text feature column ("Unsupported data type String for a numerical
            # feature column"). The carrier is cast to 'category' upstream, which fixes the common pandas-categorical
            # cases (validated on LightGBM / XGBoost / CatBoost), but text features and polars-String carriers are
            # genuinely out of SHAP's scope here. Rather than let ANY backend error raise into the dispatcher's broad
            # except (a noisy ERROR + a vanished panel with no reason), degrade to a clean skip carrying the cause --
            # this is a best-effort VISUAL diagnostic, never fatal. Broad ``except Exception`` is deliberate: the
            # backends raise library-specific error types (CatBoostError etc.), not a common base beyond Exception.
            logger.debug("Tree-SHAP explain failed (%s: %s) -- skipping the panel with the cause carried in skipped=", type(_shap_exc).__name__, _shap_exc)
            return _skipped_result(
                f"tree SHAP unavailable for this feature frame ({type(_shap_exc).__name__}: {str(_shap_exc)[:80]})",
                plot_file, plot_outputs,
            )
        explainer_kind = "tree"
    else:
        bg = shap.sample(X_sample, min(kernel_background, len(idx)), random_state=seed)
        # A bound ``predict_proba`` is not proof of a classifier: mlframe's PartialFitESWrapper always defines the method and raises at CALL time when wrapping a regressor. Probe once on the tiny background sample and fall back to ``predict`` so KernelSHAP works for regression models instead of raising mid-explain.
        predict = getattr(model, "predict_proba", None)
        if predict is None:
            predict = getattr(model, "predict")
        if predict is not getattr(model, "predict", None):
            try:
                predict(bg[:1])
            except (AttributeError, NotImplementedError, TypeError):
                predict = getattr(model, "predict")
        explainer = shap.KernelExplainer(predict, bg)
        shap_values = explainer.shap_values(X_sample)
        explainer_kind = "kernel"

    shap_mat = _shap_values_2d(shap_values)
    mean_abs = np.abs(shap_mat).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top_names = [names[i] if i < len(names) else f"f{i}" for i in order[: max(int(top_k), 1)]]

    if plt is None:
        return _skipped_result("matplotlib unavailable", plot_file, plot_outputs, top_names=top_names, mean_abs=mean_abs, kind=explainer_kind)

    figures, paths = _render_shap_figures(shap, shap_mat, vals_sample, names, order, top_names, top_k, plot_file, plot_outputs, plot_dpi)

    return ShapPanelsResult(figures, paths, top_names, mean_abs, explainer_kind)


def _catboost_unsupported_skip(
    model: Any,
    tree: bool,
    plot_file: Optional[str],
    plot_outputs: Optional[str],
) -> Optional[ShapPanelsResult]:
    """Skip result for CatBoost models whose leaf layout or embedding features make shap's TreeExplainer crash natively; ``None`` when supported."""
    if tree and _is_multi_output_catboost(model):
        # shap's CatBoost tree parser (shap/explainers/_tree.py TreeEnsemble.get_trees) assumes ONE scalar leaf
        # value per tree and rebuilds the binary-index arrays (children_left/children_right/...) via a `2**counter`
        # size formula derived from len(leaf_values). Any CatBoost loss whose leaf_values are a FLAT list of
        # n_leaves*n_outputs entries (multiple values per leaf) breaks that formula -- confirmed for MultiLogloss/
        # MultiCrossEntropy (multilabel; caught live via a fuzz combo: models=('cb',) target=multilabel_classification)
        # AND for MultiClass/MultiClassOneVsAll (multiclass, one leaf value per class -- caught live via a separate
        # fuzz combo: models=('cb','lgb') target=multiclass_classification, cat_feature_count=15) AND for
        # MultiQuantile (quantile regression, one leaf value per alpha -- caught live via a third fuzz combo:
        # models=('cb','lgb','linear','xgb') target=quantile_regression) AND for MultiRMSE (native multi-target
        # regression, one leaf value per target -- caught live via a fourth fuzz combo:
        # models=('cb','hgb','lgb','linear','mlp') target=multi_target_regression). All four produce
        # malformed/wrongly-sized child-index arrays; SingleTree.__init__ then walks them and reads out of bounds,
        # crashing the WHOLE PROCESS with a native access violation before any Python-catchable exception, so this
        # must be caught BEFORE shap.TreeExplainer(model) is ever constructed. Skip rather than risk the crash.
        return _skipped_result(
            "CatBoost multi-output (MultiLogloss/MultiCrossEntropy/MultiClass/MultiClassOneVsAll/MultiQuantile/"
            "MultiRMSE) leaf values are not supported by shap's TreeExplainer CatBoost parser -- constructing it "
            "risks a native crash (see shap_panels.py comment)",
            plot_file, plot_outputs,
        )
    if tree and _model_has_catboost_embedding_features(model):
        # shap's own CatBoost path (shap/explainers/_tree.py TreeExplainer.shap_values) rebuilds a fresh
        # ``catboost.Pool(X, cat_features=self.model.cat_feature_indices)`` -- it forwards ONLY cat_features,
        # never embedding_features. A model fit with embedding_features then gets its embedding column fed back
        # to CatBoost as a plain NUMERIC feature, which cannot convert a Python list to float: a clean
        # CatBoostError in isolation, but a native access violation under some data/threading conditions (caught
        # live via a fuzz combo: models=('cb','hgb','linear','xgb') target=binary_classification, an emb_0
        # embedding column present, crash inside shap's TreeExplainer -> CatBoost Pool._init). Must be caught
        # BEFORE shap.TreeExplainer(model) is ever called with the embedding column present. Skip rather than
        # risk the crash -- shap has no supported way to carry embedding_features through its own Pool rebuild.
        return _skipped_result(
            "CatBoost model has embedding_features -- shap's TreeExplainer CatBoost parser rebuilds its own Pool "
            "without forwarding embedding_features, so the embedding column reaches CatBoost as a plain numeric "
            "feature and can crash the process (see shap_panels.py comment)",
            plot_file, plot_outputs,
        )
    return None


def _render_shap_figures(
    shap: Any,
    shap_mat: np.ndarray,
    vals_sample: Any,
    names: Any,
    order: np.ndarray,
    top_names: List[str],
    top_k: int,
    plot_file: Optional[str],
    plot_outputs: Optional[str],
    plot_dpi: Optional[int],
) -> Tuple[List[Any], List[str]]:
    """Render the beeswarm and the dependence grids (saving them when ``plot_file`` is set); returns (figures, saved paths).

    The returned figures are already CLOSED (the ``finally`` closes every figure shap opened), so they can be inspected but not re-added to a report; save through ``plot_file`` (21-F26).
    """
    figures: List[Any] = []
    paths: List[str] = []

    figs_before = set(plt.get_fignums())
    try:
        # Beeswarm SUMMARY from the 2-D per-sample SHAP matrix (positive class for a classifier). Passing the raw
        # Explanation makes shap render a per-class / interaction grid instead of the canonical dot beeswarm.
        shap.summary_plot(
            shap_mat, vals_sample, feature_names=names, plot_type="dot",
            max_display=max(int(top_k), 1), show=False,
        )
        beeswarm = plt.gcf()
        # Widen so the "SHAP value (impact on model output)" x-axis label is not clipped by the colorbar.
        beeswarm.set_size_inches(9.0, max(4.0, 0.5 * min(len(names), max(int(top_k), 1)) + 2.0))
        figures.append(beeswarm)
        if plot_file:
            paths.extend(_save_figure(beeswarm, _base_for(plot_file, "shap_beeswarm"), plot_outputs, plot_dpi))

        # Dependence panels GROUPED into grid figure(s) (>= DEPENDENCE_GRID_COLS per row) instead of one stacked
        # figure per feature, each panel auto-annotated with its monotone direction / impact / smooth-vs-step verdict.
        cols = order[: max(int(top_k), 1)].tolist()
        for fig_rank, dep_fig in enumerate(_dependence_grid_figs(shap_mat, vals_sample, cols, names, top_names)):
            figures.append(dep_fig)
            if plot_file:
                paths.extend(_save_figure(dep_fig, _base_for(plot_file, f"shap_dependence_grid{fig_rank}"), plot_outputs, plot_dpi))
    finally:
        # Close EVERY figure shap opened (not just the ones we tracked) so a mid-flow error never leaks.
        leaked = [plt.figure(num) for num in plt.get_fignums() if num not in figs_before]
        _close_figs(leaked or figures)
    return figures, paths


__all__ = [
    "DEFAULT_MAX_ROWS",
    "DEFAULT_TOP_K",
    "DEPENDENCE_GRID_COLS",
    "KERNEL_BACKGROUND",
    "KERNEL_MAX_ROWS",
    "ShapPanelsResult",
    "is_tree_model",
    "shap_summary_and_dependence",
]
