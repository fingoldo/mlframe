"""Usability-aware retention of PURE single-pair engineered forms (default post-FE pass).

The post-FE greedy ranks engineered candidates by conditional MI. On an ADDITIVE target whose terms
share operands - e.g. F2 ``y = a**2/b + log(c)*sin(d)`` - a single CROSS-MIX feature built from one
operand of EACH term (``sub(invcbrt(add(reciproc(c),invsquared(d))), log(div(sqr(a),neg(b))))``) has
higher marginal/joint MI than either pure pair form (it informs about BOTH additive components), so the
greedy keeps the cross-mix and drops the pure ``a**2/b`` and ``log(c)*sin(d)`` forms as conditionally
redundant. That is the rational MAX-MI pick for a TREE model - but a LINEAR model cannot use the lossy
cross-mix the way it can use the clean pure forms (the cross-mix is a monotone-warped blend, not the
additive term the linear objective needs). The pure form is then absent from ``get_feature_names_out``
even though it is the genuinely useful feature for the deployed linear/additive model.

This pass RE-ATTACHES a pure single-pair engineered form whenever a CROSS-VALIDATED LINEAR wrapper
(``usability_greedy``) confirms it lowers the linear CV-MAE on top of the current selection AND the
pair is NOT already represented by a pure (<=2-operand) selected feature. The recovered form is a
replayable :class:`EngineeredRecipe` appended to ``_engineered_recipes_`` - it rides the existing
engineered-output path (``transform`` replays it; ``get_feature_names_out`` lists it) and never touches
``support_`` or the screening matrix. It is purely ADDITIVE: nothing the MI greedy chose is removed, so
a tree pipeline keeps its features and only gains the pure forms a linear model needs.

The CV-MAE gate is the firing discriminator: on a dataset where the pure form adds no linear value
(its operands carry no joint interaction, or the MI selection already holds the pure form) the greedy
does not pick it and the pass is a no-op - so the default selection stays byte-identical there.


Backends and memory (2026-11-16): the pass scores on a row block of at most ``max_rows`` rows (the CV scoring subsample) over at most ``max_base_features`` base columns, so its working set is bounded by those caps and not by
the frame. The relevance gate has its device form in ``_fe_pure_form_retention_gpu_resident`` (host twin ``_pure_form_gate_njit``, tuned choice) and the usability greedy a resident scorer
(``_usability_greedy_gpu_resident``); STRICT-GPU and the AUTO fit-size gate route to them. ``audits/2026-10-22/profiles/_fe_pure_form_retention.md`` has the measured figures.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
import re
from typing import Any

import numpy as np
from numba import njit
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from ._safe_scale_ktc import standardise_auto
from mlframe.feature_selection.filters._lazy_host_codes import shape_of
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

# Splits an engineered-feature name into raw-operand tokens (any run of non-word chars).
_OPERAND_TOKEN_RE = re.compile(r"[^0-9A-Za-z_]+")


def _gpu_usability_on() -> bool:
    """Whether the gated cupy usability-scoring path is active (``MLFRAME_FE_GPU_USABILITY`` + live
    cupy + global GPU not disabled). Default OFF; the CPU sklearn path is the proven, selection-exact
    default. Lazy import so a no-cupy host never touches the GPU module."""
    try:
        from ._usability_gpu import fe_gpu_usability_enabled

        return fe_gpu_usability_enabled()
    except Exception as e:
        # fallback: usability_gpu is an optional GPU module; when it cannot load the CPU sklearn path is used.
        log_throttle(
            logger,
            "fe_pure_form_retention.gpu_usability_check",
            logging.WARNING,
            "_gpu_usability_on: usability_gpu check failed, staying on the CPU sklearn path: %s",
            e,
        )
        return False


@njit(cache=True, nogil=True)
def _finite_std_kernel(v: np.ndarray) -> float:
    """Population standard deviation of the finite entries of the 1-D float array ``v`` in two passes (double accumulators, no copy of the column); 0.0 when none is finite."""
    count = 0
    total = 0.0
    for i in range(v.shape[0]):
        x = float(v[i])  # double even for a float32 column: the interpreter would keep a float32 sum
        if np.isfinite(x):
            count += 1
            total += x
    if count == 0:
        return 0.0
    mean = total / count
    sq = 0.0
    for i in range(v.shape[0]):
        x = float(v[i])  # double even for a float32 column: the interpreter would keep a float32 sum
        if np.isfinite(x):
            d = x - mean
            sq += d * d
    return float(np.sqrt(sq / count))


def _finite_std(values: np.ndarray) -> float:
    """Standard deviation over the finite entries of ``values``; 0.0 for a column with none, so it never poisons a sort key with NaN.

    One compiled pass over the native float column without the interpreter lock (the numpy form, ``_finite_std_numpy``, copies the column to double, builds the finite mask and a masked copy:
    about 1 ms a column, 100 columns on the serial tail)."""
    arr = np.asarray(values)
    if arr.ndim == 1 and arr.dtype in (np.float32, np.float64):  # Intentional float64: the kernel's native dtype set, not a narrowing choice
        return float(_finite_std_kernel(np.ascontiguousarray(arr)))
    return _finite_std_numpy(values)


def _finite_std_numpy(values: np.ndarray) -> float:
    """The numpy form of :func:`_finite_std` (its reference, and the route of a non-float column)."""
    v = np.asarray(values, dtype=np.float64)  # Intentional float64: ranking statistic
    v = v[np.isfinite(v)]
    return float(v.std()) if v.size else 0.0


def _column_stds(X, names) -> dict:
    """``{name: standard deviation over the finite entries}`` of the columns ``names`` of ``X``. The columns of a frame built from a 2-D array are strided views of one matrix and a column-at-a-time pass
    over them costs a cache line an element (10.6 s for 1000 columns of 500000 rows on the serial tail): their variances come from one row-major pass over the matrix (``column_variances``), and a column
    with a non-finite value, or any column that pass cannot take, keeps the per-column :func:`_finite_std`."""
    names = list(names)
    arrays = [X[nm].to_numpy() for nm in names]
    out: dict = {}
    try:
        from ._column_scan import column_variances

        floats = [i for i, a in enumerate(arrays) if a.ndim == 1 and a.dtype.kind == "f" and a.shape[0] > 0]
        from ._fe_frame_device_store import frame_tags

        tags = frame_tags(X, [names[i] for i in floats]) if hasattr(X, "attrs") else None
        var = column_variances([arrays[i] for i in floats], tags=tags) if len(floats) >= 16 else None  # the frame store's device columns when it holds them
        if var is not None:
            for i, v in zip(floats, var.tolist()):
                if v == v and v >= 0.0:
                    out[names[i]] = float(np.sqrt(v))
    except Exception as exc:  # the per-column pass below answers for every column left
        logger.debug("_column_stds: matrix pass unavailable (%s: %s)", type(exc).__name__, exc)
    for nm, a in zip(names, arrays):
        if nm not in out:
            out[nm] = _finite_std(a)
    return out


def _base_trim_select(mrmr, X, base_names, k):
    """Pick ``k`` base features: half by marginal MI with the target, the rest by standard deviation.

    MI alone pushed the additive-term operands out of the linear base (the usability test then lost them); std alone let
    noise columns (std 1.0) and proxies (std about 0.8) fill the base ahead of binary operands (std 0.5), so a proxy of an
    operand passed the usability test without its operand in the base. The MI half keeps the strong operands in; the std
    half keeps the linear-term operands in. Ties break by name. Falls back to std only when no MI cache is available.
    """
    k = int(k)
    if len(base_names) <= k:
        return list(base_names)
    cached = getattr(mrmr, "cached_MIs", None)
    names_in = list(getattr(mrmr, "feature_names_in_", []))
    pos = {nm: i for i, nm in enumerate(names_in)}
    stds = _column_stds(X, base_names)
    by_std = sorted(base_names, key=lambda nm: (-stds[nm], str(nm)))
    if not (isinstance(cached, dict) and all(nm in pos for nm in base_names)):
        return by_std[:k]
    by_mi = sorted(base_names, key=lambda nm: (-float(cached.get((pos[nm],), 0.0)), str(nm)))
    chosen = list(dict.fromkeys(by_mi[: k // 2]))
    for nm in by_std:
        if len(chosen) >= k:
            break
        if nm not in chosen:
            chosen.append(nm)
    return chosen


def _retention_prep(
    mrmr: Any,
    X: Any,
    y_cont: "np.ndarray | None",
    *,
    seed: int = 0,
    max_base_features: int = 14,
    max_rows: int = 3000,
    is_clf: "bool | None" = None,
) -> "dict[str, Any]":
    """Shared numeric-dtype ``base_names`` filter + std-based trim-to-``max_base_features`` + seeded
    row-subsample-to-``max_rows`` for :func:`retain_usable_pure_forms` and :func:`retain_usable_raw_columns`.

    Both callers run this SAME prep independently on the SAME ``(X, y_cont)`` from the identical call
    site (same ``seed`` -> the identical row draw ``_idx``), so ``X.iloc[_idx]`` was being copied twice
    per fit. Call once at the shared call site and pass the result into both functions via their
    ``_prep`` kwarg; each function still recomputes internally when ``_prep`` is None (standalone /
    test call), so the public API and behavior of each is unchanged when called alone.
    """
    import pandas as pd

    feat_in = list(getattr(mrmr, "feature_names_in_", []))
    base_names = [nm for nm in feat_in if nm in X.columns and pd.api.types.is_numeric_dtype(X[nm].dtype)]
    base_names_trimmed = base_names
    if len(base_names) > max_base_features:
        base_names_trimmed = _base_trim_select(mrmr, X, base_names, max_base_features)

    X_fit, y_fit = X, y_cont
    n_rows = len(X)
    if n_rows > max_rows and y_cont is not None:
        if is_clf is None:
            from ._fe_accuracy_gate import infer_classification

            is_clf = bool(infer_classification(y_cont))
        _rng = np.random.default_rng(int(seed))
        from ._fe_subsample import _resolve_fe_subsample_stratify, stratified_subsample_idx

        if _resolve_fe_subsample_stratify(getattr(mrmr, "fe_subsample_stratify", None), y_cont, is_clf=is_clf):
            _idx = stratified_subsample_idx(_rng, y_cont, int(max_rows), is_clf=is_clf)
        else:
            _idx = np.sort(_rng.choice(n_rows, size=max_rows, replace=False))
        X_fit = X.iloc[_idx]
        y_fit = y_cont[_idx]
    return {
        "base_names": base_names,
        "base_names_trimmed": base_names_trimmed,
        "X_fit": X_fit,
        "y_fit": y_fit,
        "is_clf": is_clf,
    }


_INSAMPLE_GATE_MIN_ROWS_PER_COL = 10  # in-sample gate scores need at least this many rows per column, else the gate scores held-out


def _raws_already_explain_y(X: Any, y_cont: np.ndarray, base_names: list, is_clf: bool, seed: int) -> bool:
    """Cheap gate: ``True`` when a linear / logistic fit on the raw bases already explains the target, so no trapped nonlinear pair form can help."""
    # CHEAP LINEAR-FIT GATE: the trap conditions above are NECESSARY but not sufficient -
    # ``trap_b`` (no pure pair form present) is true on almost every regression fit, including ones whose
    # y is simply ADDITIVE-LINEAR in the raws (no interaction to recover at all). The expensive pool build
    # (O(pairs x unary^2 x binary) MI evals - ~88% of fit time when it fires) must therefore ALSO be
    # gated on evidence that a nonlinear pair interaction even EXISTS: fit a plain linear model on the raw
    # bases and skip when it already explains y well (high R^2 -> the linear downstream is already served
    # by the raws, no pure form can help). a**2/b / log(c)*sin(d) / a*b leave large linear residual (low
    # R^2) -> proceed; y = sum(raws) + noise fits ~0.98 -> skip. One cheap fit vs a 200s pool build.
    try:
        from ._linear_probes import ScaledLogistic, ScaledOLS, cross_val_r2

        _ng = len(y_cont)
        if _ng > 2000:
            _rg = np.random.default_rng(int(seed) + 5)
            _gi = np.sort(_rg.choice(_ng, size=2000, replace=False))
            _Xg = X.iloc[_gi][base_names].to_numpy(dtype=_crit_np_dtype(), copy=False)
            _yg = y_cont[_gi]
        else:
            _Xg = X[base_names].to_numpy(dtype=_crit_np_dtype(), copy=False)
            _yg = y_cont
        _Xg = np.nan_to_num(_Xg, nan=0.0, posinf=0.0, neginf=0.0)
        # an in-sample score is inflated once the column count nears the row count (pure noise clears 0.92 at p ~ 0.95 n), which would silently skip the pass
        _wide = _Xg.shape[1] * _INSAMPLE_GATE_MIN_ROWS_PER_COL > _Xg.shape[0]
        if is_clf:
            # CLASSIFICATION analogue: fit a logistic model on the raw bases and skip when the raws
            # already linearly SEPARATE the classes well (held-in AUC>=0.92 binary / accuracy>=0.92
            # multiclass) - no trapped nonlinear interaction a pure form could recover. A polynomial /
            # interaction target leaves the raw-only logistic AUC well below 0.92 -> proceed.
            from mlframe.metrics.core import fast_roc_auc as _auc

            _ycodes_g = np.unique(_yg, return_inverse=True)[1]
            if np.unique(_ycodes_g).size >= 2:
                if _wide:
                    from sklearn.model_selection import StratifiedKFold

                    _binary = np.unique(_ycodes_g).size == 2
                    _fold_scores = []
                    for _tr, _va in StratifiedKFold(3).split(_Xg, _ycodes_g):
                        _m = ScaledLogistic(max_iter=200).fit(_Xg[_tr], _ycodes_g[_tr])
                        _fold_scores.append(
                            float(_auc(_ycodes_g[_va], _m.predict_proba(_Xg[_va])[:, 1])) if _binary else float(np.mean(_ycodes_g[_va] == _m.predict(_Xg[_va])))
                        )
                    _sc = float(np.mean(_fold_scores))
                else:
                    _clf = ScaledLogistic(max_iter=200).fit(_Xg, _ycodes_g)
                    if np.unique(_ycodes_g).size == 2:
                        _sc = float(_auc(_ycodes_g, _clf.predict_proba(_Xg)[:, 1]))
                    else:
                        # multiclass accuracy = fraction correct (accuracy_ratio is CAP-AR, a different quantity)
                        _sc = float(np.mean(_ycodes_g == _clf.predict(_Xg)))
                if _sc >= 0.92:
                    return True  # raws already separate the classes - nothing nonlinear to recover
        else:
            if _wide:
                from sklearn.model_selection import KFold

                _cv_r2 = cross_val_r2(ScaledOLS, _Xg, _yg, list(KFold(3, shuffle=True, random_state=int(seed)).split(_Xg)))
                _r2 = float(_cv_r2) if _cv_r2 is not None else 0.0
            else:
                _r2 = float(ScaledOLS().fit(_Xg, _yg).score(_Xg, _yg))
            if _r2 >= 0.92:
                return True  # raws already fit y linearly - no trapped nonlinear interaction to recover
    except Exception as e:  # nosec B110 - optional/best-effort path, rationale documented
        log_throttle(
            logger, "fe_pure_form_retention.raws_gate_failed", logging.WARNING, "linear-fit gate check failed, falling through to the full path: %s", e
        )  # gate is an optimisation; on any failure fall through to the (correct) full path
    return False


def _abscorr(u, v):
    """Absolute Pearson correlation between ``u`` and ``v``, returning 0.0 when either is (near-)constant to avoid a divide-by-zero."""
    u = u - u.mean()
    v = v - v.mean()
    du, dv = float(np.sqrt((u * u).sum())), float(np.sqrt((v * v).sum()))
    if du <= 1e-12 or dv <= 1e-12:
        return 0.0
    return abs(float((u * v).sum()) / (du * dv))


def _single_operand_basis(x):
    """Build a small additive nonlinear basis (square/cube/signed-sqrt/signed-log1p/reciprocal) for a single standardized operand, spanning separable single-variable nonlinearities so a genuinely joint (non-separable) form can be told apart from a sum of per-operand transforms."""
    # any SEPARABLE function f(a)+g(b) lives in the span of [basis(a)] + [basis(b)], so a cross-pair form that merely sums two single-operand
    # nonlinearities (a**3 + sqrt(d)) is reconstructed here with ~0 residual, while a genuine
    # NON-separable joint form (a**2/b is a ratio, log(c)*sin(d) a product) is not.
    xs = standardise_auto(x)
    cols = [xs, xs * xs, xs * xs * xs, np.sign(xs) * np.sqrt(np.abs(xs)), np.sign(xs) * np.log1p(np.abs(xs)), 1.0 / (np.abs(xs) + 1.0)]
    return cols


def _build_form_pool(mrmr: Any, X_fit: Any, _yv: np.ndarray, base_names: list, is_clf: bool) -> Any:
    """Build the usability candidate pool over the base operands (joint-MI-ranked pairs, wider per-pair cap for classification)."""
    from ._usability_aware_selection import build_usability_candidate_pool

    # max_per_pair: 3 for REGRESSION (the genuine joint form is the top-joint-MI form for its pair, so
    # top-3 reliably keeps it). For CLASSIFICATION the binned-MI ranking favours high-MI quadratic-WARP
    # forms whose joint residual is IRRELEVANT to the class indicator, burying the genuinely usable
    # ratio/product form (e.g. on y=sign(0.7*x0^2-0.5*x1^2+0.3*x0*x1) the relevant div(abs(x0),sqrt(x1))
    # - class-indicator corr ~0.47 - only survives the per-pair cap at >=8). Widen the cap to 8 so the
    # downstream non-separability + class-relevance filter has the genuine form to keep; the filter
    # discards the rest, so the extra replay cost is bounded.
    _max_per_pair = 8 if is_clf else 3
    # An explicit ``min_relevance_gain_mode='absolute'`` floor is a verbatim caller contract that every
    # selection path honours; this pool is built outside the screen, so it applies the floor itself.
    # The default relative mode keeps the pool's own 0.02 floor (retention exists to rescue forms the
    # relative screen under-ranks).
    _pool_mi_floor = 0.02
    _pool_mi_floor = _retain_usable_pure_relative_screen_under_ranks(mrmr, _pool_mi_floor)
    pool = build_usability_candidate_pool(
        X_fit,
        _yv,
        base_names,
        max_pairs=10,
        max_per_pair=_max_per_pair,
        rank_pairs_by_joint_mi=True,
        mi_floor=_pool_mi_floor,
    )
    return pool


def _pure_form_trap_present(existing: Any, base_names: list, is_clf: bool, _clf_form_relevant: Any) -> bool:
    """Cheap trap pre-check: ``True`` when a cross-mix recipe exists or no pure pair form is present (>=2 raw numeric bases), i.e. a pure form may be trapped."""
    # CHEAP TRAP PRE-CHECK: the whole point of this pass is to rescue a pure single-pair
    # form the MI greedy TRAPPED - either inside a high-MI CROSS-MIX (>2 distinct operands) or in
    # separate raw operands on a single-step fit that never produced the pure pair form. If NEITHER
    # trap is plausibly present, no pure form can be trapped and the (expensive) pool build + CV greedy
    # cannot recover anything, so return [] BEFORE paying that cost. This makes the pass zero-cost and
    # side-effect-free on the vast majority of fits (no cross-mix and a pure pair already engineered),
    # which is what was shifting survivor sets / adding per-fit cost on unrelated fits.
    #   (a) a CROSS-MIX recipe exists: an engineered entry whose src_names has >2 DISTINCT names - the
    #       blend that traps pure pairs; OR
    #   (b) NO pure (<=2-operand) pair engineered form already survives (with >=2 raw numeric bases) -
    #       the greedy either picked raw operands instead of the pure pair form (MS_three_tier
    #       ``y = 5*a*b``) or a multi-step composite subsumed and dropped it (the user's F2
    #       ``a**2/b + log(c)*sin(d)``).
    # Count DISTINCT RAW OPERANDS, not src_names ENTRIES: on a MULTI-step fit a recipe's ``src_names``
    # are themselves COMPOSITE expression strings (e.g. ``mul(exp(a),sqr(c))``), so a true 4-raw
    # cross-mix ``div(sqr(add(invcbrt(b),prewarp(d))),invsqrt(mul(exp(a),sqr(c))))`` has only TWO
    # src_names entries and would be mis-counted as a pure PAIR. Resolve each src token down to the
    # raw bases it references (intersect its name tokens with the input feature set) so the
    # cross-mix-vs-pure-pair classification is over genuine raw-operand arity.
    _raw_base_set = set(base_names)

    _raw_operands = _retain_usable_pure_f_step3_cross_mix_vs(_raw_base_set)

    has_cross_mix = False
    has_pure_pair = False
    has_cross_mix, has_pure_pair = _retain_usable_pure_existing_2(existing, _raw_operands, is_clf, _clf_form_relevant, has_cross_mix, has_pure_pair)
    # (b) NO pure (<=2-operand) pair engineered form already survives, yet >=2 raw numeric bases exist.
    # The MI greedy then either picked raw operands instead of the pure pair form (single-step
    # ``y = 5*a*b`` MS_three_tier case) OR - on a MULTI-step fit - built a higher-order composite that
    # subsumed the pure pair and dropped it (the user's F2 ``a**2/b + log(c)*sin(d)``: the 2nd FE step
    # fuses a cross-mix and the post-FE greedy drops the pure ``a**2/b`` parent). Either way the pure
    # pair is trapped and recoverable, so the (multi-step) restriction the earlier draft placed on
    # fe_max_steps==1 was too narrow - it suppressed the F2 recovery this pass exists for. Gate only on
    # "a pure pair form is not already present", independent of step count.
    trap_b = len(base_names) >= 2 and not has_pure_pair
    return has_cross_mix or trap_b


def _existing_form_coverage(mrmr: Any, X: Any, is_clf: bool, _clf_classes: Any, _y_codes: Any) -> tuple:
    """Existing engineered recipes and the operand pairs they already cover; returns ``(existing, covered_pairs, clf_form_relevant)``."""
    # Operand-pairs already covered by a PURE (<=2-operand) selected engineered form: those are
    # not trapped, so do not duplicate them. Cross-mix forms (>2 operands) do NOT count - they
    # are exactly what traps the pair.
    existing = getattr(mrmr, "_engineered_recipes_", None) or []

    # CLASSIFICATION lossy-form detection: the bug this pass fixes for classification is
    # that the MI greedy keeps a LOSSY pure pair form (e.g. div(invqubed(x0),invqubed(x1)) on the
    # polynomial-interaction target) that a logistic model cannot use, while the genuinely usable form
    # (div(abs(x0),sqrt(x1)), class-indicator corr ~0.47) is absent. A lossy existing form sets
    # has_pure_pair / covered_pairs and would wrongly suppress recovery. So for classification a pair
    # counts as COVERED only if its best existing pure-pair form is actually class-relevant (replayed
    # value's |point-biserial corr with the class indicator| >= this floor); a lossy form leaves the
    # pair recoverable. Regression keeps presence-only coverage (byte-identical).
    _CLF_COVER_CORR = 0.20

    _clf_form_relevant = _retain_usable_pure_f_step1_pair_recoverable_regression(X, _clf_classes, _y_codes, _CLF_COVER_CORR)

    covered_pairs: set[Any] = set()
    _retain_usable_pure_existing(existing, is_clf, _clf_form_relevant, covered_pairs)
    return existing, covered_pairs, _clf_form_relevant


def _detect_pure_form_task(y_cont: np.ndarray) -> tuple:
    """Classification-vs-regression detection for the cast target; returns ``(is_clf, y_codes, clf_classes)`` (codes / classes are ``None`` for regression)."""
    from ._fe_accuracy_gate import infer_classification

    # TASK DETECTION: the call-site passes ``_fe_prewarp_y_continuous_`` (any 1D numeric y
    # cast to float64), so a CLASSIFICATION target arrives here as its float-cast integer labels.
    # ``infer_classification`` distinguishes a low-cardinality discrete label vector from a genuine
    # continuous regression target. For classification the LINEAR downstream is a LOGISTIC model and the
    # gates below switch to a class-indicator (point-biserial) relevance test + a CV-logloss greedy;
    # the regression path stays byte-identical (is_clf=False).
    is_clf = bool(infer_classification(y_cont))
    _y_codes: Any = None
    _clf_classes: Any = None
    if is_clf:
        _clf_classes, _y_codes = np.unique(y_cont, return_inverse=True)
    return is_clf, _y_codes, _clf_classes


def _make_nonlinear_value_gate(min_resid_frac: float, min_resid_corr: float, _f64: Any, _scrub: Any, X_fit: Any, _nrows: int, is_clf: bool, _rel_y: Any) -> Any:
    """Build the per-candidate non-separability gate: the form must be genuinely nonlinear in its raw operands and that nonlinearity relevant to the target."""
    # NONLINEAR-RESIDUAL-VS-Y GATE. The CV-MAE greedy alone over-fires (adversarial-found):
    # it admits a linear SUM like add(x1,x2) - a linear model ALREADY builds it from the raw operands -
    # and CROSS-PAIR / noise-operand forms that lower MAE on a fold by chance. The retention's whole
    # point is the NONLINEAR interaction a linear model cannot build from the raws (a**2/b,
    # log(c)*sin(d)). Discriminator that avoids the other-additive-term variance confound (a global
    # CV-MAE-over-raws comparison is dominated by the UNEXPLAINED term's variance, so a genuine form's
    # relative gain can fall below any fixed threshold): regress the FORM on its two raw operands, take
    # the RESIDUAL (the part the raws cannot linearly reproduce), and require BOTH (a) the residual is
    # non-negligible (the form is genuinely nonlinear in its raws - rejects add(x1,x2), whose residual
    # ~0) AND (b) that residual correlates with y (the nonlinearity is RELEVANT - rejects a cross-pair
    # / noise form whose nonlinear part is unrelated to the target). a**2/b: large residual, correlated
    # with y -> kept; both holes -> rejected.
    # Cache the (nm_a, nm_b) additive-basis design matrix, ALREADY StandardScaler-transformed, keyed
    # by the unordered operand pair: it depends only on (xa, xb), not on the per-candidate form
    # values, yet _adds_nonlinear_value is called once per CANDIDATE and up to 8/3 candidates can
    # share the same pair - rebuilding + refitting the scaler from scratch each time was pure waste.
    # Only the OLS leg (which fits the candidate-specific target) still runs per candidate.
    _basis_cache: "dict[frozenset, np.ndarray]" = {}

    # min_resid_frac / min_resid_corr are exposed as tunable kwargs (default 0.10 / 0.08). bench-attempt-rejected: lowering
    # min_resid_corr 0.08 -> 0.05 to recover weak-but-relevant joint forms is a DEAD KNOB at tractable scale - on every synthetic tried (weak-joint
    # additive + control + a strongly-nonlinear a**2/b + log(c)*sin(d) target with raw-linear R2=0.10) the MI greedy ALREADY selected the pure pair
    # forms, so the trap pre-check (has_cross_mix OR no-pure-pair) returns [] BEFORE this gate runs and the corr floor never fires (+0 retained at corr in
    # {0.08, 0.05, 0.0}). Bench: _benchmarks/fs_quality/qual23_pure_form_resid_corr.py. Not flipped; re-test on a dataset where the greedy traps a pure pair.
    _adds_nonlinear_value = _retain_usable_pure_f_step4_bench_benchmarks_fs(
        min_resid_frac, min_resid_corr, _f64, _scrub, X_fit, _nrows, _basis_cache, _single_operand_basis, is_clf, _abscorr, _rel_y
    )
    return _adds_nonlinear_value


@fe_timed("stage:retain_pure_forms")
def retain_usable_pure_forms(
    mrmr: Any,
    X: Any,
    y_cont: "np.ndarray | None",
    *,
    w: float = 0.7,
    K: int = 6,
    seed: int = 0,
    max_added: int = 4,
    max_base_features: int = 14,
    max_rows: int = 3000,
    min_resid_frac: float = 0.10,
    min_resid_corr: float = 0.08,
    verbose: int = 0,
    _prep: "dict[str, Any] | None" = None,
) -> list:  # unused-ok: verbose: stage signature shared with the other retention passes; diagnostics go through logger levels
    """Return ``[(recipe, name), ...]`` of PURE single-pair engineered forms to ADD to
    ``mrmr._engineered_recipes_`` so a linearly-usable pair interaction the MI greedy left trapped
    inside a cross-mix (or only as separate raw operands) is recovered.

    Gated and best-effort: any failure (no continuous target, degenerate pool, non-numeric frame)
    returns ``[]`` and never disturbs the fit. ``max_added`` caps the blast radius; ``w`` leans the
    usability pre-rank toward linear usability; the COMMIT decision is always the CV-MAE improvement
    inside :func:`usability_greedy`.

    bench-attempt-rejected (FE-wall /loop, 2026-06-22): F2 100k warm-fit cProfile (cprof seed=7) attributes
    this function 4.72s cumtime, of which 4.56s is ``build_usability_candidate_pool`` (the pair pool +
    replay-verify), 0.31s ``_adds_nonlinear_value`` (per-candidate sklearn residual fit), 0.06s
    ``usability_greedy``. The pool itself is dominated by ALREADY-njit'd parallel kernels
    (``_pair_combo_mi_njit_table_parallel`` ~1.0s, ``_combine_factorize_njit`` ~0.87s) plus first-touch
    numba JIT compilation in the replay-verify path - no Python-loop / O(n^2) hotspot remains here. The only
    measurable Python overheads are below the 0.5% ship floor on this SELECTION-CRITICAL stage and were NOT
    shipped: registry rebuilds (``create_unary/binary_transformations`` total 0.06s/fit across 69 calls -
    dispatchers already process-cached via ``_NJIT_DISPATCHER_CACHE``, so lru_cache-by-preset saves only the
    dict churn), and the double quantile-bin of the ~5 base columns when ``rank_pairs_by_joint_mi=True``
    (~1.5ms/fit). Next wall lever is the kernel/JIT itself, not this CPU glue."""
    if y_cont is None:
        return []
    try:
        import pandas as pd

        if not isinstance(X, pd.DataFrame):
            return []
        y_cont = np.asarray(y_cont, dtype=_crit_np_dtype()).ravel()
        if y_cont.shape[0] != len(X) or not np.isfinite(y_cont).any():
            return []

        is_clf, _y_codes, _clf_classes = _detect_pure_form_task(y_cont)
        if is_clf and _clf_classes.size < 2:
            return []  # degenerate single-class -> nothing to recover

        existing, covered_pairs, _clf_form_relevant = _existing_form_coverage(mrmr, X, is_clf, _clf_classes, _y_codes)

        # Base operands: numeric raw columns only (the usability pool builds pair forms over these).
        # feature_names_in_ is an ndarray; "or []" would test truthiness and raise on a multi-element array.
        base_names = _retain_usable_pure_f_step2_feature_names_ndarray(_prep, mrmr, X, pd)
        if len(base_names) < 2:
            return []

        if not _pure_form_trap_present(existing, base_names, is_clf, _clf_form_relevant):
            return []

        if _raws_already_explain_y(X, y_cont, base_names, is_clf, seed):
            return []

        # Scope wide frames: keep the highest-variance base operands so the O(pairs) pool stays bounded
        # (the usability pool itself also caps pairs, but trimming here bounds its input). ROW SUBSAMPLE
        # for the pool build + CV greedy: recovering WHICH pure pair forms are linearly usable is a
        # representative-sample question, and the chosen form is a replayable recipe whose quantile edges
        # from a subsample track the full-column edges closely. Bounds the O(pool*folds) CV cost so the
        # retention does not blow the per-fit budget at large n. Shared with ``retain_usable_raw_columns``
        # via ``_prep`` (same seed -> same draw) when the call site precomputes it; falls back to the
        # identical inline computation for a standalone call (e.g. unit tests).
        X_fit, base_names, y_fit = _retain_usable_pure_identical_inline_computation_standalone(
            _prep, max_base_features, X, y_cont, max_rows, seed, mrmr, is_clf, base_names
        )

        from ._usability_aware_selection import (
            usability_greedy,
            _f64,
            _scrub,
        )

        _yv = _scrub(np.asarray(y_fit, dtype=_crit_np_dtype()))
        _nrows = _yv.shape[0]
        # RELEVANCE TARGET for the non-separability gate's part (b). For REGRESSION this is the continuous y.
        # For CLASSIFICATION the analogue is the class-indicator (point-biserial correlation): a binary y
        # uses the {0,1} positive-class indicator; a multiclass y uses the one-vs-rest indicator of its
        # majority class. ``_abscorr(resid, _rel_y)`` then measures whether the form's joint nonlinearity is
        # RELEVANT to class membership.
        _rel_y = _retain_usable_pure_relevant_class_membership(is_clf, _yv)
        _adds_nonlinear_value = _make_nonlinear_value_gate(min_resid_frac, min_resid_corr, _f64, _scrub, X_fit, _nrows, is_clf, _rel_y)

        # Build the candidate pool, then FILTER pair forms by the non-separability gate BEFORE the greedy.
        # The CV-MAE greedy, given the raw pool, prefers a SEPARABLE cross-pair form (it absorbs the CV
        # gain first), so a post-greedy gate would reject the cross-pair and leave nothing - the genuine
        # JOINT form was never selected. Filtering the pool to non-separable joint forms first makes the
        # greedy optimise CV-MAE over GENUINE interactions only, so it picks a**2/b / g/k / log(c)*sin(d).
        # max_per_pair=3 (not 8): the pool replay-VERIFIES a recipe for every kept form (apply_recipe ~0.35s
        # each - the dominant retention cost), but the non-separability filter below discards most of them,
        # so building+verifying 8/pair was wasted work. The genuine joint form is the top-joint-MI form for
        # its pair, so top-3 reliably keeps it (verified: F2 / I5 / MS still recover). max_pairs stays high -
        # a pure-synergy pair (c,d) has ~0 marginal and ranks LOW, so trimming pairs would drop it.
        # SMART-SEARCH: rank pairs by MM-corrected JOINT MI and enumerate only the top max_pairs (=10).
        # The per-pair unary^2*binary enumeration is the ~100s core; joint-MI ranking surfaces the genuine
        # synergy pairs (a,b)/(c,d) - highest joint MI - into the top few while the noise pairs (joint MI
        # ~0) drop out, so a SMALL max_pairs runs fast without losing a genuine pair (top-K is robust where
        # an absolute joint-MI floor mis-prunes a genuine pair whose MM-debited value is small). Measured:
        # structured n=10000 fit 193s -> ~71s, recovery intact.
        pool = _build_form_pool(mrmr, X_fit, _yv, base_names, is_clf)
        # GPU-RESIDENT non-separability filter (MLFRAME_FE_GPU_STRICT + ..._RESIDENT, default OFF). The
        # per-candidate ``_adds_nonlinear_value`` gate (each call re-uploads the form column + both raw
        # operand columns and pulls the (n,) residual back - ~3P bulk H2D + P bulk D2H over the pool) is
        # replaced under the resident flag by ONE batched call that uploads the candidate value matrix +
        # every distinct raw operand column ONCE and pulls back only the bounded per-candidate scalars the
        # gate compares. REGRESSION only (the classification relevance gate is a different discriminator);
        # any cupy/device/import error or flag-off -> ``_resid_verdicts`` stays None and the loop runs the
        # exact per-candidate CPU/sklearn ``_adds_nonlinear_value`` (default byte-identical).
        _resid_verdicts = None
        _resid_verdicts = _retain_usable_pure_exact_per_candidate_cpu(
            is_clf, pool, base_names, _scrub, X_fit, _rel_y, min_resid_frac, min_resid_corr, _resid_verdicts
        )

        filtered: list[Any] = []
        _retain_usable_pure_cand_pool(pool, filtered, _resid_verdicts, _adds_nonlinear_value)
        # a pair form must beat its better side: max(abs(x), sin(noise)) passed the gates through abs(x) alone and displaced it
        from ._fe_pure_form_sides import drop_forms_not_beating_their_sides

        filtered = drop_forms_not_beating_their_sides(filtered, X_fit, _yv, classification=is_clf, seed=int(seed))
        usable = usability_greedy(
            filtered,
            _yv,
            w=w,
            K=K,
            seed=int(seed),
            n_folds=3,
            shortlist=15,
            classification=is_clf,
        )

        existing_names = set(getattr(mrmr, "_engineered_features_", []) or [])
        out: list[Any] = []
        _retain_usable_pure_cand_usable(usable, covered_pairs, existing_names, out, max_added)
        return out
    except Exception as e:
        logger.warning("retain_usable_pure_forms: pure-form recovery pass failed, retaining nothing (default selection unaffected): %s", e)
        return []


def _retain_usable_pure_f_step1_pair_recoverable_regression(X, _clf_classes, _y_codes, _CLF_COVER_CORR):
    """Step 1 of retain_usable_pure_forms: lines starting at ``def _clf_form_relevant(recipe) -> bool:``."""

    def _clf_form_relevant(recipe) -> bool:
        """Replay ``recipe`` and test whether its values are class-relevant (|point-biserial corr with the class indicator| >= ``_CLF_COVER_CORR``); used to distinguish a genuinely-usable existing pure-pair form from a lossy one that should not count as coverage."""
        try:
            from mlframe.feature_selection.filters.engineered_recipes import apply_recipe

            vals = np.asarray(apply_recipe(recipe, X), dtype=_crit_np_dtype()).ravel()
            if vals.shape[0] != len(X):
                return False
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            pos = (
                (_y_codes == 1).astype(_crit_np_dtype())
                if _clf_classes.size == 2
                else (_y_codes == int(np.argmax(np.bincount(_y_codes)))).astype(_crit_np_dtype())
            )
            u = vals - vals.mean()
            v = pos - pos.mean()
            du, dv = float(np.sqrt((u * u).sum())), float(np.sqrt((v * v).sum()))
            if du <= 1e-12 or dv <= 1e-12:
                return False
            return bool(abs(float((u * v).sum()) / (du * dv)) >= _CLF_COVER_CORR)
        except Exception as e:
            logger.warning("_clf_form_relevant: recipe replay/corr failed for %r, treating as not class-relevant (pair stays recoverable): %s", recipe, e)
            return False

    return _clf_form_relevant


def _retain_usable_pure_f_step2_feature_names_ndarray(_prep, mrmr, X, pd):
    """Step 2 of retain_usable_pure_forms: lines starting at ``base_names = _prep["base_names"] if _prep is not None else [``."""
    base_names = (
        _prep["base_names"]
        if _prep is not None
        else [nm for nm in list(getattr(mrmr, "feature_names_in_", [])) if nm in X.columns and pd.api.types.is_numeric_dtype(X[nm].dtype)]
    )
    return base_names


def _retain_usable_pure_f_step3_cross_mix_vs(_raw_base_set):
    """Step 3 of retain_usable_pure_forms: lines starting at ``def _raw_operands(recipe) -> set:``."""

    def _raw_operands(recipe) -> set:
        """Resolve a recipe's ``src_names`` tokens down to the set of genuine raw base-column names they reference, so multi-step composite expressions (whose src_names are themselves nested formula strings) are classified by raw-operand arity rather than by entry count."""
        toks = set()
        for s in getattr(recipe, "src_names", ()) or ():
            for t in _OPERAND_TOKEN_RE.split(str(s)):
                if t in _raw_base_set:
                    toks.add(t)
        return toks

    return _raw_operands


def _ols_projector_basis(X: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the span of the centred columns of ``X`` (the left singular vectors whose singular values pass the rank cut ``eps * s_max`` that ``scipy.linalg.lstsq`` applies): the residual of
    ``LinearRegression().fit(X, y)`` is ``y_c - B (B' y_c)`` with ``y_c`` the centred target."""
    Xc = np.asarray(X, dtype=np.float64)  # Intentional float64: least-squares residual in double, as the sklearn solve
    Xc = Xc - Xc.mean(axis=0)  # one double copy of X, then the centred one (the two casts made three)
    u, sv, _vt = np.linalg.svd(Xc, full_matrices=False)
    rank = int((sv > np.finfo(np.float64).eps * sv[0]).sum()) if sv.size and sv[0] > 0 else 0  # Intentional float64: machine epsilon of the double solve
    return np.ascontiguousarray(u[:, :rank])


def _retain_usable_pure_f_step4_bench_benchmarks_fs(
    min_resid_frac, min_resid_corr, _f64, _scrub, X_fit, _nrows, _basis_cache, _single_operand_basis, is_clf, _abscorr, _rel_y
):
    """Step 4 of retain_usable_pure_forms: lines starting at ``def _adds_nonlinear_value(form_vals, nm_a, nm_b, min_resid_frac=min_re``."""

    def _adds_nonlinear_value(form_vals, nm_a, nm_b, min_resid_frac=min_resid_frac, min_resid_corr=min_resid_corr):
        """Gate a candidate pure-pair form: regress it on the additive single-operand basis of both raw operands, and require the residual to be BOTH non-negligible (genuinely non-separable in its operands) AND correlated with the target (the nonlinearity is target-relevant) before treating the form as worth retaining."""
        try:
            xa = _f64(_scrub(X_fit[nm_a].to_numpy()))
            xb = _f64(_scrub(X_fit[nm_b].to_numpy()))
            fv = _f64(_scrub(np.asarray(form_vals)))
            if xa.shape[0] != _nrows or fv.shape[0] != _nrows:
                return False
            f_std = float(np.std(fv))
            if f_std <= 1e-12:
                return False
            # residual of the form after the ADDITIVE single-operand basis of BOTH operands: the part
            # that is genuinely a JOINT (non-separable) interaction of the two operands.
            # GATED GPU PATH (MLFRAME_FE_GPU_USABILITY, default OFF): compute the additive-basis
            # residual on cupy (the SAME 6-fn basis, mean-centered OLS == StandardScaler+LinReg). Any
            # cupy/device error -> the exact sklearn CPU path. The relevance gate below (_abscorr) is
            # ULP-sensitive, so this is enabled only on a host the gate-on pytest verified.
            resid = None
            if _gpu_usability_on():
                try:
                    from mlframe.feature_selection.filters._usability_gpu import gpu_additive_basis_residual

                    resid = gpu_additive_basis_residual(fv, xa, xb)
                except Exception as e:
                    logger.warning("gpu_additive_basis_residual failed, falling back to the host residual: %s", e)
                    resid = None
            if resid is None:
                _pair_key = frozenset((nm_a, nm_b))
                basis = _basis_cache.get(_pair_key)
                if basis is None:
                    Xr = stack_columns(_single_operand_basis(xa) + _single_operand_basis(xb))
                    from ._linear_probes import standardised

                    basis = _ols_projector_basis(standardised(Xr))
                    _basis_cache[_pair_key] = basis
                # the residual of the least-squares fit with an intercept = the centred form minus its projection on the span of the centred basis (``LinearRegression().fit`` then ``predict`` gave the same
                # residual through a solve per form; the span of the pair's basis is computed once)
                fc = fv - fv.mean()
                resid = fc - basis @ (basis.T @ fc)
            # (a) the form must be genuinely NON-separable in its operands (rejects a linear sum AND a
            #     separable cross-pair sum-of-single-operand-nonlinearities).
            if float(np.std(resid)) < min_resid_frac * f_std:
                return False
            if is_clf:
                # (b') CLASSIFICATION: the relevance of a usable form to the CLASS indicator can live in
                # the separable PART (e.g. div(abs(x0),sqrt(x1)) on the quadratic target has whole-form
                # point-biserial ~0.47 but a non-separable-residual corr of only ~0.05). Gating on the
                # residual corr (the regression discriminator) therefore starves the greedy of the
                # genuinely usable form. Use the WHOLE-form point-biserial corr with the class indicator
                # for relevance instead - a noise-pair form is ~0 here and still rejected, while the
                # CV-logloss greedy is the final commit gate that rejects anything that does not
                # generalise. Part (a) non-separability still rejects a trivial linear sum a logistic
                # model already builds from the raws.
                return _abscorr(fv, _rel_y) >= min_resid_corr
            # (b) that joint structure must be RELEVANT to y (rejects a non-separable but useless form).
            return _abscorr(resid, _rel_y) >= min_resid_corr
        except Exception as e:
            logger.warning("_adds_nonlinear_value: non-separability gate failed for (%r, %r), rejecting the candidate form: %s", nm_a, nm_b, e)
            return False

    return _adds_nonlinear_value


def _retain_usable_pure_existing(existing, is_clf, _clf_form_relevant, covered_pairs):
    """Block of retain_usable_pure_forms starting at ``for r in existing:``."""
    for r in existing:
        src = tuple(getattr(r, "src_names", ()) or ())
        uniq = frozenset(src)
        if 1 <= len(uniq) <= 2:
            if is_clf and not _clf_form_relevant(r):
                continue  # lossy existing form -> pair stays trapped/recoverable
            covered_pairs.add(uniq)


def _retain_usable_pure_cand_pool(pool, filtered, _resid_verdicts, _adds_nonlinear_value):
    """Block of retain_usable_pure_forms starting at ``for cand in pool:``."""
    cand: Any = None
    for cand in pool:
        recipe = getattr(cand, "recipe", None)
        if recipe is None:
            filtered.append(cand)  # raw passthrough: the linear baseline the greedy builds on
            continue
        src = tuple(getattr(cand, "src", ()) or ())
        if len(set(src)) != 2:
            continue
        _retain_usable_pure_resid_verdicts_none(_resid_verdicts, cand, filtered, _adds_nonlinear_value, src)


def _retain_usable_pure_existing_2(existing, _raw_operands, is_clf, _clf_form_relevant, has_cross_mix, has_pure_pair):
    """Block of retain_usable_pure_forms starting at ``for r in existing:``."""
    for r in existing:
        ops_set = _raw_operands(r)
        if len(ops_set) > 2:
            has_cross_mix = True
        elif len(ops_set) == 2:
            # For classification, a LOSSY existing pure pair form does NOT count as covering the pair
            # (it cannot serve the logistic downstream) - the pair stays trapped and recoverable.
            if is_clf and not _clf_form_relevant(r):
                continue
            has_pure_pair = True
    return has_cross_mix, has_pure_pair


def _retain_usable_pure_identical_inline_computation_standalone(_prep, max_base_features, X, y_cont, max_rows, seed, mrmr, is_clf, base_names):
    """Block of retain_usable_pure_forms starting at ``if _prep is not None:``."""
    if _prep is not None:
        base_names = _prep["base_names_trimmed"]
        X_fit, y_fit = _prep["X_fit"], _prep["y_fit"]
    else:
        if len(base_names) > max_base_features:
            base_names = _base_trim_select(mrmr, X, base_names, max_base_features)

        X_fit, y_fit = X, y_cont
        n_rows = len(X)
        if n_rows > max_rows:
            _rng = np.random.default_rng(int(seed))
            # R1: stratify the pool/CV row subsample on the target when the MRMR knob resolves ON
            # (per-class for classification, y-quantile for regression) so a rare class / target tail
            # is not dropped from the linear-usability recovery. Default-OFF path is byte-identical.
            from mlframe.feature_selection.filters._fe_subsample import _resolve_fe_subsample_stratify, stratified_subsample_idx

            if _resolve_fe_subsample_stratify(getattr(mrmr, "fe_subsample_stratify", None), y_cont, is_clf=is_clf):
                _idx = stratified_subsample_idx(_rng, y_cont, int(max_rows), is_clf=is_clf)
            else:
                _idx = np.sort(_rng.choice(n_rows, size=max_rows, replace=False))
            X_fit = X.iloc[_idx]
            y_fit = y_cont[_idx]
    return X_fit, base_names, y_fit


def _retain_usable_pure_relevant_class_membership(is_clf, _yv):
    """Block of retain_usable_pure_forms starting at ``if is_clf:``."""
    if is_clf:
        _codes_fit = np.unique(_yv, return_inverse=True)[1]
        if np.unique(_codes_fit).size == 2:
            _rel_y = (_codes_fit == 1).astype(_crit_np_dtype())
        else:
            _maj_fit = int(np.argmax(np.bincount(_codes_fit)))
            _rel_y = (_codes_fit == _maj_fit).astype(_crit_np_dtype())
    else:
        _rel_y = _yv
    return _rel_y


def _retain_usable_pure_relative_screen_under_ranks(mrmr, _pool_mi_floor):
    """Block of retain_usable_pure_forms starting at ``if getattr(mrmr, "min_relevance_gain_mode", None) == "absolute":``."""
    if getattr(mrmr, "min_relevance_gain_mode", None) == "absolute":
        _abs_floor = getattr(mrmr, "_effective_min_relevance_gain_", None)
        if _abs_floor is not None and np.isfinite(_abs_floor):
            _pool_mi_floor = max(_pool_mi_floor, float(_abs_floor))
    return _pool_mi_floor


def _retain_usable_pure_exact_per_candidate_cpu(is_clf, pool, base_names, _scrub, X_fit, _rel_y, min_resid_frac, min_resid_corr, _resid_verdicts):
    """Block of retain_usable_pure_forms starting at ``if not is_clf:``."""
    if not is_clf:
        try:
            from mlframe.feature_selection.filters._gpu_strict_fe._entry import fe_gpu_strict_resident_enabled
        except ImportError:
            try:
                from mlframe.feature_selection.filters._gpu_strict_fe import fe_gpu_strict_resident_enabled
            except ImportError:
                fe_gpu_strict_resident_enabled = None  # type: ignore[assignment]
        if fe_gpu_strict_resident_enabled is not None and fe_gpu_strict_resident_enabled():
            try:
                from mlframe.feature_selection.filters._fe_pure_form_retention_gpu_resident import adds_nonlinear_value_batch_gpu_resident

                _pair_cands = [c for c in pool if getattr(c, "recipe", None) is not None and len(set(getattr(c, "src", ()) or ())) == 2]
                if _pair_cands:
                    _form_vals = [getattr(c, "values", None) for c in _pair_cands]
                    _src_pairs = [tuple(getattr(c, "src", ()) or ()) for c in _pair_cands]
                    _base_cols = [_scrub(X_fit[nm].to_numpy()) for nm in base_names]
                    _verdicts = adds_nonlinear_value_batch_gpu_resident(
                        _form_vals,
                        _src_pairs,
                        base_names,
                        _base_cols,
                        _rel_y,
                        min_resid_frac=min_resid_frac,
                        min_resid_corr=min_resid_corr,
                    )
                    if _verdicts is not None and len(_verdicts) == len(_pair_cands):
                        _resid_verdicts = {id(c): bool(v) for c, v in zip(_pair_cands, _verdicts)}
            except Exception as e:
                logger.warning("resident-batch verdict computation failed, falling back to the per-candidate CPU path: %s", e)
                _resid_verdicts = None  # any failure -> exact per-candidate CPU path below
    return _resid_verdicts


def _retain_usable_pure_resid_verdicts_none(_resid_verdicts, cand, filtered, _adds_nonlinear_value, src):
    """Block of retain_usable_pure_forms starting at ``if _resid_verdicts is not None:``."""
    if _resid_verdicts is not None:
        if _resid_verdicts.get(id(cand), False):
            filtered.append(cand)
    elif _adds_nonlinear_value(getattr(cand, "values", None), src[0], src[1]):
        filtered.append(cand)


def _retain_usable_pure_cand_usable(usable, covered_pairs, existing_names, out, max_added):
    """Block of retain_usable_pure_forms starting at ``for cand in usable:``."""
    for cand in usable:
        recipe = getattr(cand, "recipe", None)
        if recipe is None:
            continue  # raw passthrough - raw retention handles those
        src = tuple(getattr(cand, "src", ()) or ())
        pair = frozenset(src)
        if len(pair) != 2:
            continue  # only genuine single-PAIR forms
        if pair in covered_pairs:
            continue  # a pure form for this pair already survives
        name = getattr(cand, "name", None)
        if not name:
            name = getattr(recipe, "name", None)
        if name is None or name in existing_names:
            continue
        out.append((recipe, name))
        covered_pairs.add(pair)
        existing_names.add(name)
        if len(out) >= max_added:
            break


def _is_group_leak_raw(X_fit, name, y_values, n_bins: int = 8, *, X_full: Any = None, y_full: "np.ndarray | None" = None) -> bool:
    """True when group_aware_mi is active and raw column ``name`` is a between-group leak (no within-group signal).

    Both sides are quantile-binned here (the retention probe is continuous); the group segments must cover the same rows as
    ``X_fit``, otherwise the verdict cannot be formed and the column is not treated as a leak.
    """
    from mlframe.feature_selection.filters.info_theory.shared import get_group_mi, group_leak_verdict

    payload = get_group_mi()
    if payload is None:
        return False
    sort_idx, group_offsets, min_rows, size_weighted = payload
    n = len(y_values)
    if int(shape_of(sort_idx)[0]) != n and X_full is not None and y_full is not None and int(shape_of(sort_idx)[0]) == len(y_full) == len(X_full):
        # the probe ran on a row subsample but the group segments index the full frame: judge the verdict on the full rows
        X_fit, y_values, n = X_full, y_full, len(y_full)
    if int(shape_of(sort_idx)[0]) != n or len(X_fit) != n:
        return False

    def _quantile_codes(v: np.ndarray) -> np.ndarray:
        """Quantile bin codes of a continuous vector, in ``[0, n_bins)``."""
        edges = np.quantile(v, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
        return np.searchsorted(edges, v, side="right").astype(np.int64)

    codes_x = _quantile_codes(np.nan_to_num(np.asarray(X_fit[name].to_numpy())))
    codes_y = _quantile_codes(np.nan_to_num(np.asarray(y_values)))
    _, is_leak = group_leak_verdict(codes_x, codes_y, sort_idx, group_offsets, n_bins, n_bins, min_rows=min_rows, size_weighted=size_weighted)
    return bool(is_leak)


@fe_timed("stage:retain_raw_columns")
def retain_usable_raw_columns(
    mrmr: Any,
    X: Any,
    y_cont: "np.ndarray | None",
    *,
    w: float = 0.7,
    K: int = 8,
    seed: int = 0,
    max_added: int = 4,
    max_base_features: int = 14,
    max_rows: int = 3000,
    verbose: int = 0,
    _prep: "dict[str, Any] | None" = None,
) -> list:  # unused-ok: verbose: stage signature shared with the other retention passes; diagnostics go through logger levels
    """Return ``[raw_name, ...]`` of RAW columns the MI greedy dropped from ``support_`` even though a
    CROSS-VALIDATED LINEAR wrapper confirms they carry genuine linear-usable signal toward y.

    WHY THIS EXISTS (companion to :func:`retain_usable_pure_forms`)
    --------------------------------------------------------------
    MRMR's Fleuret objective ranks raws by BINNED MI, which systematically UNDER-values a raw that is
    linearly useful but whose marginal-MI estimate is small - e.g. the operands ``g``/``k`` of a WEAK
    additive ratio term ``+ g/k`` in ``y = w*a**2/b + g/k + log(c)*sin(d)``: their binned MI is ~0.01-0.02
    (below the relevance floor) yet their linear correlation with y is ~0.15-0.24 and a tree recovers the
    ratio from them. The MI greedy drops both, the pure-form retention cannot rescue the pair (the clean
    ``g/k`` engineered form is a pool-generation lottery - on some subsamples only monotone-warped variants
    survive, whose joint residual is no longer linearly aligned with y), and the existing marginal-MI raw
    re-attach also skips them (their MI is below the floor AND they are not operands of a surviving recipe).
    The FE feature space then LOSES the g/k signal -> a downstream model scores BELOW raw-only (BUG3's
    "FE harmful" mode; the I5 ratio_plus_trig case).

    The discriminator is the SAME CV-MAE forward-selection wrapper :func:`usability_greedy` the module
    already trusts, run over the RAW PASSTHROUGH candidates only: a raw with genuine linear signal lowers
    the K-fold CV-MAE on a MAJORITY of folds, while a pure-noise raw (``e``) does not improve the average
    CV-MAE and is rejected. Measured 2026-06-18: on the I5 case the greedy picks ``[a,c,b,g,k]`` (recovers
    g,k, drops noise e and the interaction-only d); on the adversarial datasets it picks only the genuine
    signal raws and rejects every noise operand (additive-linear: x3 dropped; case2: e dropped; single-pair:
    c,d dropped). Returns ONLY raws NOT already in ``support_``; never touches engineered recipes.
    Best-effort: any failure returns ``[]`` and never disturbs the fit.
    """
    if y_cont is None:
        return []
    try:
        import pandas as pd

        if not isinstance(X, pd.DataFrame):
            return []
        y_cont = np.asarray(y_cont, dtype=_crit_np_dtype()).ravel()
        if y_cont.shape[0] != len(X) or not np.isfinite(y_cont).any():
            return []

        # raws already in support_ are kept anyway - only propose ADDITIONS.
        # feature_names_in_ is an ndarray; "or []" would test truthiness and raise on a multi-element array.
        feat_in = list(getattr(mrmr, "feature_names_in_", []))
        _sup_raw = getattr(mrmr, "support_", None)
        support = np.asarray(_sup_raw, dtype=np.int64).ravel() if _sup_raw is not None else np.array([], dtype=np.int64)
        already = {feat_in[int(i)] for i in support if 0 <= int(i) < len(feat_in)}

        base_names = [nm for nm in feat_in if nm in X.columns and pd.api.types.is_numeric_dtype(X[nm].dtype)]
        if len(base_names) < 2:
            return []
        # Shared with ``retain_usable_pure_forms`` via ``_prep`` (same seed -> the same row draw) when
        # the call site precomputes it; falls back to the identical inline computation standalone.
        if _prep is not None:
            base_names = _prep["base_names_trimmed"]
            X_fit, y_fit = _prep["X_fit"], _prep["y_fit"]
        else:
            if len(base_names) > max_base_features:
                base_names = _base_trim_select(mrmr, X, base_names, max_base_features)

            X_fit, y_fit = X, y_cont
            n_rows = len(X)
            if n_rows > max_rows:
                _rng = np.random.default_rng(int(seed))
                # R1: stratify the raw-passthrough row subsample on the target when the MRMR knob resolves
                # ON. is_clf is detected locally (this probe otherwise treats y as continuous). Default-OFF
                # path is byte-identical to the legacy uniform draw.
                from ._fe_accuracy_gate import infer_classification
                from ._fe_subsample import _resolve_fe_subsample_stratify, stratified_subsample_idx

                _is_clf = bool(infer_classification(y_cont))
                if _resolve_fe_subsample_stratify(getattr(mrmr, "fe_subsample_stratify", None), y_cont, is_clf=_is_clf):
                    _idx = stratified_subsample_idx(_rng, y_cont, int(max_rows), is_clf=_is_clf)
                else:
                    _idx = np.sort(_rng.choice(n_rows, size=max_rows, replace=False))
                X_fit = X.iloc[_idx]
                y_fit = y_cont[_idx]

        from ._usability_aware_selection import (
            build_usability_candidate_pool,
            usability_greedy,
            _scrub,
        )

        _yv = _scrub(np.asarray(y_fit, dtype=_crit_np_dtype()))
        # max_pairs=0 -> the pool builds ONLY the raw passthrough candidates and skips the expensive
        # unary x unary x binary pair-form enumeration entirely. This pass uses raws only (below), so
        # building pair forms just to discard them was pure waste - it ran the full FE pool on every
        # continuous-y fit, blowing per-fit budgets. Raws-only keeps the linear-usability probe cheap.
        pool = build_usability_candidate_pool(
            X_fit,
            _yv,
            base_names,
            max_pairs=0,
            max_per_pair=8,
        )
        # RAW PASSTHROUGHS ONLY: the CV-MAE greedy over the raw columns is the linear-usability probe that
        # MI is blind to. Engineered pair forms are handled by retain_usable_pure_forms; mixing them in
        # here would let the greedy spend its budget on a composite instead of surfacing the under-ranked raw.
        raws = [c for c in pool if getattr(c, "recipe", None) is None]
        if len(raws) < 2:
            return []
        usable = usability_greedy(raws, _yv, w=w, K=K, seed=int(seed), n_folds=3, shortlist=15)

        out = []
        for cand in usable:
            nm = getattr(cand, "name", None)
            if nm is None or nm in already or nm not in X.columns:
                continue
            if _is_group_leak_raw(X_fit, nm, _yv, X_full=X, y_full=_scrub(y_cont)):
                # A between-group leak is demoted under group_aware_mi; the global linear probe must not re-admit it.
                continue
            out.append(nm)
            if len(out) >= max_added:
                break
        return out
    except Exception as e:
        logger.warning("retain_usable_raw_columns: raw-column linear-usability probe failed, retaining nothing (default selection unaffected): %s", e)
        return []


__all__ = ["retain_usable_pure_forms", "retain_usable_raw_columns"]
