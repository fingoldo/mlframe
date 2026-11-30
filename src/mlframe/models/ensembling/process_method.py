"""Per-method ensemble dispatcher for ``mlframe.models.ensembling``.

Split out of ``ensembling.py`` to keep the parent below the 1k-line monolith
threshold. ``_process_single_ensemble_method`` is the per-method worker that
``score_ensemble`` fans out via joblib; the parent re-exports it so
``score_ensemble``'s call sites continue to resolve identity-equal.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from .base import build_predictive_kwargs
from .predict import ensemble_probabilistic_predictions

logger = logging.getLogger("mlframe.models.ensembling")


def _entry_of(member):
    """Return the member's entry namespace. A level-1 member arrives as ``train_and_evaluate_model``'s tuple
    ``(entry, train_df, val_df, test_df)``; attribute reads on the tuple always miss, so the entry is unwrapped (audit 18-F4)."""
    if isinstance(member, tuple) and member and not isinstance(member[0], (bool, int, float, str)):
        return member[0]
    return member


def _select_member_probs(member, split: str, use_calibrated: bool) -> Optional[np.ndarray]:
    """Return AP12-calibrated probs when available + opt-in, else raw probs.

    AP12 ``post_calibrate_model`` stamps ``.calibrated_<split>_probs`` on the
    inner model object when ``CalibrationConfig.policy_auto_pick=True``. When opt-out OR no AP12 stamp on the member, falls back to raw
    ``.<split>_probs``. The RRF flavour is rank-based and intentionally bypasses
    this helper (scale-invariant by design).

    Lookup order on the member: ``calibrated_<split>_probs`` direct attribute,
    then ``<inner_model>.calibrated_<split>_probs``, then raw ``<split>_probs``.
    SimpleNamespace members carried by the suite expose the raw split arrays at
    top level and may also expose the calibrated mirror after post-calibration
    propagates the stamp.
    """
    member = _entry_of(member)
    if use_calibrated:
        cal_attr = f"calibrated_{split}_probs"
        cal = getattr(member, cal_attr, None)
        if cal is None:
            inner = getattr(member, "model", None)
            if inner is not None:
                cal = getattr(inner, cal_attr, None)
        if isinstance(cal, np.ndarray):
            return cal
    return getattr(member, f"{split}_probs", None)


def _has_calibrated_probs(member, split: str) -> bool:
    """Whether ``member`` carries a calibrated mirror of its ``split`` probabilities."""
    member = _entry_of(member)
    cal_attr = f"calibrated_{split}_probs"
    cal = getattr(member, cal_attr, None)
    if cal is None:
        inner = getattr(member, "model", None)
        cal = getattr(inner, cal_attr, None) if inner is not None else None
    return isinstance(cal, np.ndarray)


def _select_split_probs(members, split: str, use_calibrated: bool) -> list:
    """Every member's ``split`` probabilities on ONE scale: all calibrated when every member has them, else all raw.

    Choosing member by member averaged isotonic-flattened probabilities from the members whose calibration was kept
    with raw sigmoid probabilities from those whose calibration the policy declined - two scales in one arithmetic or
    geometric mean, which calibrates the blend worse than either all-raw or all-calibrated. The predict-side sibling
    already warns about exactly this mixture.
    """
    if use_calibrated:
        with_probs = [m for m in members if getattr(m, f"{split}_probs", None) is not None or _has_calibrated_probs(m, split)]
        n_cal = sum(1 for m in with_probs if _has_calibrated_probs(m, split))
        if 0 < n_cal < len(with_probs):
            from mlframe.utils.log_throttle import log_throttle

            log_throttle(
                logger, f"ensemble_mixed_calibration_{split}", logging.WARNING,
                "[ensemble] %d of %d members have calibrated %s probabilities; blending on RAW probabilities for all of "
                "them so the mean is taken on one scale.", n_cal, len(with_probs), split,
            )
            use_calibrated = False
    return [_select_member_probs(el, split, use_calibrated) for el in members]


def _process_single_ensemble_method(
    ensemble_method: str,
    level_models_and_predictions: Sequence,
    is_regression: bool,
    ensembling_level: int,
    ensemble_name: str,
    target: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    val_idx: np.ndarray,
    train_target: np.ndarray,
    test_target: np.ndarray,
    val_target: np.ndarray,
    target_label_encoder: object,
    max_mae: float,
    max_std: float,
    max_mae_relative: float,
    max_std_relative: float,
    ensure_prob_limits: bool,
    nbins: int,
    uncertainty_quantile: float,
    normalize_stds_by_mean_preds: bool,
    custom_ice_metric: Callable,
    custom_rice_metric: Callable,
    subgroups: dict,
    n_features: int,
    verbose: bool,
    kwargs: dict,
    flag_degenerate_conf_subset: bool = True,
    degenerate_class_ratio: float = 0.01,
    sample_weight: Optional[np.ndarray] = None,
    rrf_k: int = 60,
    precomputed_weights: Optional[np.ndarray] = None,
    use_ap12_calibrated_probs: bool = True,
) -> tuple:
    """Process a single ensemble method. Returns (method_name, results, conf_results, next_level_pred)."""
    # val_preds / test_preds may be ``None`` when the corresponding split metric computation was disabled at suite level
    # (``ReportingConfig.compute_valset_metrics=False`` / ``compute_testset_metrics=False``); members without preds are skipped.
    # When NO members have preds for a split, that split's ensemble is ``None``.
    # NNLS-weight alignment: when ``precomputed_weights`` is supplied it is length-M aligned to ``level_models_and_predictions``.
    # Each per-split branch filters None members, so a parallel mask slices the weights before the ensemble call.
    _pcw_full = np.asarray(precomputed_weights, dtype=np.float64).reshape(-1) if precomputed_weights is not None else None

    # RRF is rank-based and scale-invariant by construction (per ``rrf_ensemble`` docstring at
    # _ensembling_base.py:493). Calibrating before rank fusion is a no-op on rank order and a small loss on the
    # bottom-of-ladder discrimination because isotonic / Platt compress the tails; force the raw-probs read for
    # RRF regardless of the knob so the historical RRF semantics are preserved bit-for-bit.
    _use_cal = use_ap12_calibrated_probs and ensemble_method != "rrf"

    ens_kw: dict = dict(
        ensemble_method=ensemble_method,
        max_mae=max_mae,
        max_std=max_std,
        max_mae_relative=max_mae_relative,
        max_std_relative=max_std_relative,
        ensure_prob_limits=ensure_prob_limits,
        uncertainty_quantile=uncertainty_quantile,
        normalize_stds_by_mean_preds=normalize_stds_by_mean_preds,
        verbose=verbose,
        sample_weight=sample_weight,
        rrf_k=rrf_k,
    )

    _val_mask, _val_preds = _split_member_predictions(level_models_and_predictions, "val", is_regression, _use_cal)
    val_ensembled_predictions, val_confident_indices = _ensemble_one_split(_val_preds, is_regression, _slice_weights(_pcw_full, _val_mask), ens_kw)

    _test_mask, _test_preds = _split_member_predictions(level_models_and_predictions, "test", is_regression, _use_cal)
    test_ensembled_predictions, test_confident_indices = _ensemble_one_split(_test_preds, is_regression, _slice_weights(_pcw_full, _test_mask), ens_kw)

    train_ensembled_predictions, train_confident_indices = _ensemble_train_split(
        level_models_and_predictions, is_regression, _use_cal, _pcw_full, ens_kw, ensemble_method, ensembling_level
    )

    internal_ensemble_method = f"{ensemble_method} L{ensembling_level}" if ensembling_level > 0 else ensemble_method

    predictive_kwargs = build_predictive_kwargs(
        train_data=train_ensembled_predictions, test_data=test_ensembled_predictions, val_data=val_ensembled_predictions, is_regression=is_regression
    )

    if target is not None:
        target_kwargs = dict(target=target)
    else:
        target_kwargs = dict(train_target=train_target, test_target=test_target, val_target=val_target)

    kwargs_copy, _caller_compute_trainset_metrics, _caller_compute_valset_metrics, _caller_compute_testset_metrics = _prepare_ensemble_kwargs(kwargs)
    common_cfg: dict = dict(
        target_label_encoder=target_label_encoder,
        nbins=nbins,
        custom_ice_metric=custom_ice_metric,
        custom_rice_metric=custom_rice_metric,
        subgroups=subgroups,
        n_features=n_features,
    )

    # Build config objects from flat params
    flat_params = dict(
        df=None,
        drop_columns=[],
        model_name_prefix=f"Ens{internal_ensemble_method.upper()} {ensemble_name}",
        train_idx=train_idx,
        test_idx=test_idx,
        val_idx=val_idx,
        compute_trainset_metrics=(_caller_compute_trainset_metrics and _has_split_predictions(predictive_kwargs, "train")),
        compute_valset_metrics=(_caller_compute_valset_metrics and _has_split_predictions(predictive_kwargs, "val")),
        compute_testset_metrics=(_caller_compute_testset_metrics and _has_split_predictions(predictive_kwargs, "test")),
        **common_cfg,
        **target_kwargs,
        **predictive_kwargs,
        **kwargs_copy,
    )
    next_ens_results = _train_ensemble_from_flat_params(flat_params)

    # Stash the per-member test-split predictions as an (n_rows, n_members) matrix so the suite finalize can render the
    # ensemble prediction-stability (member-disagreement) panel. Test arrays already materialised above; for
    # classification members carry probs (positive-class column), for regression the point preds.
    _stack_member_predictions(_test_preds, next_ens_results)

    conf_results = None
    if uncertainty_quantile:
        conf_results = _run_confident_ensemble(
            target=target,
            is_regression=is_regression,
            internal_ensemble_method=internal_ensemble_method,
            ensemble_name=ensemble_name,
            flag_degenerate_conf_subset=flag_degenerate_conf_subset,
            degenerate_class_ratio=degenerate_class_ratio,
            splits={
                "train": (train_ensembled_predictions, train_confident_indices, train_target, train_idx),
                "test": (test_ensembled_predictions, test_confident_indices, test_target, test_idx),
                "val": (val_ensembled_predictions, val_confident_indices, val_target, val_idx),
            },
            common_cfg=common_cfg,
            kwargs_copy=kwargs_copy,
            caller_compute_flags=(_caller_compute_trainset_metrics, _caller_compute_valset_metrics, _caller_compute_testset_metrics),
        )

    return (internal_ensemble_method, next_ens_results, conf_results)


def _slice_weights(pcw_full: Optional[np.ndarray], mask: list[bool]) -> Optional[np.ndarray]:
    """Slice ``pcw_full`` to the members present in this split; ``None`` when there are no precomputed weights or the mask length doesn't match."""
    if pcw_full is None:
        return None
    if pcw_full.shape[0] != len(mask):
        return None
    return np.asarray(pcw_full[np.asarray(mask, dtype=bool)])


def _has_split_predictions(_kwargs: dict, _split: str) -> bool:
    """True when ``_kwargs`` carries either raw predictions or probabilities for ``_split`` (e.g. "train"/"val"/"test")."""
    return _kwargs.get(f"{_split}_preds") is not None or _kwargs.get(f"{_split}_probs") is not None


def _split_member_predictions(members: Sequence, split: str, is_regression: bool, use_cal: bool) -> tuple[list[bool], list]:
    """Return ``(mask, preds)`` for ``split``: which members carry predictions, and those predictions (None members dropped)."""
    if not is_regression:
        probs_list = _select_split_probs(members, split, use_cal)
        return [p is not None for p in probs_list], [p for p in probs_list if p is not None]
    attr = f"{split}_preds"
    # Level >= 1 members are train_and_evaluate_model tuples: unwrap the entry like the classification path does (35-F2).
    vals = [getattr(_entry_of(el), attr, None) for el in members]
    return [v is not None for v in vals], [v for v in vals if v is not None]


def _ensemble_one_split(preds: list, is_regression: bool, weights: Optional[np.ndarray], ens_kw: dict) -> tuple:
    """Ensemble one split's member predictions; ``(None, None)`` when no member carries predictions for it."""
    # No member carries this split's preds (e.g. compute_valset_metrics=False): skip the ensemble call.
    # ensemble_probabilistic_predictions raises on empty input, so the empty case is guarded here.
    if len(preds) == 0:
        return None, None
    # reshape(shape[0], -1) keeps the ROW axis: (N,)->(N,1) for single-target regression
    # (bit-identical to the old reshape(-1,1)), (N,K)->(N,K) for multi_target_regression.
    # The old reshape(-1,1) flattened (N,K)->(N*K,1), so ensemble_probabilistic_predictions
    # saw N*K "rows" and returned confident_indices up to N*K, which then IndexError'd when
    # indexing the per-row test_idx / *_target / *_ensembled_predictions arrays (size N).
    members = [p.reshape(p.shape[0], -1) for p in preds] if is_regression else preds
    ensembled, _, confident_indices = ensemble_probabilistic_predictions(*members, precomputed_weights=weights, **ens_kw)
    return ensembled, confident_indices


def _oof_or_train(el: object, oof_attr: str, train_attr: str, _idx: int, fallback_used: list[int], _prefer_calibrated: bool = False) -> Any:
    """Return a member's OOF predictions (AP12-calibrated variant first when requested), else its in-sample train predictions.

    The train fallback records ``_idx`` in ``fallback_used`` so the leaked-row fallback can be surfaced in a single WARN.
    """
    el = _entry_of(el)
    # Prefer AP12-calibrated OOF / train probs when the knob is on; transparent fall-through to raw when the
    # stamp is missing (legacy / opt-out callers). OOF is the calibrator's fit source so most members will not
    # carry calibrated_oof_probs -- that's expected; the lookup is a no-op for them.
    if _prefer_calibrated:
        _cal_oof = getattr(el, f"calibrated_{oof_attr}", None)
        if isinstance(_cal_oof, np.ndarray):
            return _cal_oof
    _oof = getattr(el, oof_attr, None)
    if isinstance(_oof, np.ndarray):
        return _oof
    if _prefer_calibrated:
        _cal_train = getattr(el, f"calibrated_{train_attr}", None)
        if isinstance(_cal_train, np.ndarray):
            fallback_used.append(_idx)
            return _cal_train
    _train = getattr(el, train_attr, None)
    if isinstance(_train, np.ndarray):
        fallback_used.append(_idx)
    return _train


def _ensemble_train_split(
    members: Sequence,
    is_regression: bool,
    use_cal: bool,
    pcw_full: Optional[np.ndarray],
    ens_kw: dict,
    ensemble_method: str,
    ensembling_level: int,
) -> tuple:
    """Ensemble the train-split predictions, reading OOF predictions when present and warning on the in-sample fallback."""
    # Level-1 aggregation reads OOF predictions when present (the K-fold cross_val_predict output stamped by the trainer), not in-sample ``train_preds``/``train_probs`` -- the latter are produced by predicting on rows the model already saw during fit and leak that fit's residual structure into a meta-learner. Falling back to ``train_*`` keeps the path alive when OOF was unavailable (e.g. tiny datasets, multi-output paths where ``cross_val_predict`` skipped); a higher-level guard in ``score_ensemble`` raises when ``max_ensembling_level > 1`` AND any member is missing OOF.
    #
    # Existence check uses ``isinstance(..., np.ndarray)`` rather than ``is not None`` because MagicMock-based test doubles auto-fabricate any attribute access (mock.oof_probs returns a MagicMock, never None); falling back on the array-instance check keeps the production path identical while letting test mocks still hit the train_*/branch when they only stamp train_*/val_* arrays.
    #
    # ``_fallback_used`` collects member indices where the OOF attribute was absent and we silently consumed ``train_*``. Surfaced as a single WARN below so operators can audit suites running with cross_val_predict disabled -- pre-fix shape was completely silent and the level-1 "train" branch of every ensemble flavour got evaluated on leaked rows.
    _fallback_used: list[int] = []
    train_predictions = _collect_train_predictions(is_regression, members, _fallback_used, use_cal)

    if _fallback_used:
        logger.warning(
            "ensemble '%s' L%d: OOF preds missing on members %s; silently fell back to in-sample train_* arrays. "
            "Train-branch metrics for this ensemble are computed on LEAKED rows and will look optimistically biased. "
            "Re-train with oof_n_splits>=2 (cross_val_predict) so OOF preds are stamped on every model, or call "
            "score_ensemble(max_ensembling_level=1) accepting the train-fallback explicitly.",
            ensemble_method, ensembling_level, _fallback_used,
        )

    # train branch: ``train_predictions`` preserves the per-member order but may contain ``None`` entries when neither OOF nor
    # train_* was available. Build the alignment mask to slice precomputed_weights consistently with the per-split branches.
    _train_mask = [(p is not None) for p in train_predictions] if train_predictions else []
    if not any(_train_mask):
        return None, None
    ensembled, _, confident_indices = ensemble_probabilistic_predictions(
        *train_predictions,
        precomputed_weights=_slice_weights(pcw_full, _train_mask) if _train_mask and pcw_full is not None and len(_train_mask) == pcw_full.shape[0] else None,
        **ens_kw,
    )
    return ensembled, confident_indices


def _prepare_ensemble_kwargs(kwargs: dict) -> tuple:
    """Copy ``kwargs`` minus the entries ``_build_configs_from_params`` cannot take; returns ``(kwargs_copy, train, val, test metric switches)``."""
    # Pop params not accepted by _build_configs_from_params (they come from common_params in core.py)
    kwargs_copy = kwargs.copy()
    kwargs_copy.pop("trainset_features_stats", None)
    kwargs_copy.pop("train_od_idx", None)
    kwargs_copy.pop("val_od_idx", None)
    # ``common_params`` frequently carries ``drop_columns`` when the user
    # passes ``init_common_params={"drop_columns": [...]}``. The literal
    # ``drop_columns=[]`` in the flat params then collides with the ``**kwargs_copy``
    # splat, raising
    # ``TypeError: dict() got multiple values for keyword argument 'drop_columns'``.
    # Pop the caller's value -- the ensemble scorer intentionally sets
    # ``drop_columns=[]`` to avoid dropping anything its sub-models
    # already trained on (columns already stripped upstream).
    kwargs_copy.pop("drop_columns", None)
    # init_common_params is a prod
    # convention for passing PIPELINE COMPONENTS (not training
    # hyperparams), e.g.:
    #     init_common_params = {
    #         "category_encoder": ce.CatBoostEncoder(),
    #         "scaler": StandardScaler(),
    #         "imputer": SimpleImputer(strategy="mean"),
    #     }
    # Suite threads these into common_params so per-model pre_pipeline
    # builders pick them up. But the ensemble-scoring helper calls
    # ``_build_configs_from_params(**kwargs_copy)`` -- a function with a
    # declared signature that raises TypeError on any kwarg it doesn't
    # know about. Pop pipeline-component kwargs here so the ensemble
    # path doesn't leak them into the config builder. This isn't
    # feature loss: sub-models have already been fitted BEFORE the
    # ensemble scorer runs; we don't re-apply encoder/scaler/imputer
    # inside ensemble scoring.
    for _pipeline_kwarg in ("category_encoder", "scaler", "imputer"):
        kwargs_copy.pop(_pipeline_kwarg, None)

    # typed-config refactor: ``compute_{trainset,valset,testset}_-
    # metrics`` were lifted from trainer-internal to ``ReportingConfig``.
    # core.py now seeds ``common_params_dict`` from ``reporting_config.model_dump()``,
    # which makes those fields part of ``kwargs_copy``. Preserve the caller's
    # switches before popping them to avoid duplicate-key ``dict(...)`` splats;
    # ensemble scoring must respect the same reporting contract as single
    # models.
    _caller_compute_trainset_metrics = bool(kwargs_copy.pop("compute_trainset_metrics", False))
    _caller_compute_valset_metrics = bool(kwargs_copy.pop("compute_valset_metrics", True))
    _caller_compute_testset_metrics = bool(kwargs_copy.pop("compute_testset_metrics", True))
    return kwargs_copy, _caller_compute_trainset_metrics, _caller_compute_valset_metrics, _caller_compute_testset_metrics


def _train_ensemble_from_flat_params(flat_params: dict) -> tuple:
    """Build the config objects from ``flat_params`` and run ``train_and_evaluate_model`` on the ensembled predictions."""
    # E1.1 opt-out: these lazy imports break a circular dep with mlframe.training.
    # The Parallel dispatch uses ``backend="loky"`` (process workers,
    # not threads), so each fork has its own Python interpreter -- no shared
    # import state to race against. Safe to keep lazy here.
    from mlframe.training import train_and_evaluate_model  # joblib-import-race-ok
    from mlframe.training.shared import build_configs_from_params as _build_configs_from_params  # joblib-import-race-ok

    data, control, metrics_cfg, reporting_cfg, naming, confidence, predictions_cfg, output_cfg = _build_configs_from_params(**flat_params)
    result: tuple = train_and_evaluate_model(
        model=None,
        data=data,
        control=control,
        metrics=metrics_cfg,
        reporting=reporting_cfg,
        naming=naming,
        output=output_cfg,
        confidence=confidence,
        predictions=predictions_cfg,
    )
    return result


def _take_confident(arr: Optional[np.ndarray], conf_idx: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """``arr[conf_idx]`` when both are present, else ``None``."""
    return arr[conf_idx] if (arr is not None and conf_idx is not None) else None


def _run_confident_ensemble(
    *,
    target: object,
    is_regression: bool,
    internal_ensemble_method: str,
    ensemble_name: str,
    flag_degenerate_conf_subset: bool,
    degenerate_class_ratio: float,
    splits: dict,
    common_cfg: dict,
    kwargs_copy: dict,
    caller_compute_flags: tuple,
) -> tuple:
    """Train/evaluate the confidence-filtered ensemble; ``splits`` maps split -> (ensembled preds, confident idx, target, idx)."""
    train_ens, train_conf, train_target, train_idx = splits["train"]
    test_ens, test_conf, test_target, test_idx = splits["test"]
    val_ens, val_conf, val_target, val_idx = splits["val"]
    _caller_compute_trainset_metrics, _caller_compute_valset_metrics, _caller_compute_testset_metrics = caller_compute_flags
    if target is not None:
        conf_target_kwargs = dict(target=target)
    else:
        conf_target_kwargs = dict(
            train_target=train_target[train_conf] if (train_target is not None and train_conf is not None) else None,
            test_target=test_target[test_conf] if (test_target is not None and test_conf is not None) else None,
            val_target=val_target[val_conf] if (val_target is not None and val_conf is not None) else None,
        )

    conf_predictive_kwargs = build_predictive_kwargs(
        train_data=_take_confident(train_ens, train_conf),
        test_data=_take_confident(test_ens, test_conf),
        val_data=_take_confident(val_ens, val_conf),
        is_regression=is_regression,
    )

    # Report the confidence-filter coverage right in the model name so
    # log-grep immediately shows that e.g. "Conf Ensemble ... [VAL
    # COV=10%]" is computed on just 10 % of VAL rows -- previously the
    # 99.77 % accuracy number in the Conf Ensemble block was easy to
    # misread as a headline, because coverage only appeared inside the
    # calibration subsection as ``COV=XX%`` (review finding).
    # Prefer VAL coverage as the headline (early-stopping + calibration
    # both key on VAL); fall back to TEST coverage then TRAIN.
    # Evaluate (label, full_preds, conf_idx, target_for_label) for each split
    # in priority order. We need the target slice as well because the
    # degenerate-class-balance check (below) operates on the filtered target,
    # not on the prediction array.
    _cov_src = None
    _conf_target = None
    _conf_target, _cov_src = _confident_coverage_source(val_ens, val_conf, val_target, test_ens, test_conf, test_target, train_ens, train_conf, train_target, _conf_target, _cov_src)

    # Degenerate-class-balance check on the filtered target. A confidence
    # filter that "keeps the rows the ensemble agrees on" tends to keep
    # almost-all-positive (or almost-all-negative) subsets on imbalanced
    # data — one prod log showed 21 negatives vs 81_815 positives in the
    # 10 % VAL slice, and the resulting ``BR=0.026 %`` looked like a
    # headline win until you noticed it was reporting on a degenerate
    # split. Marker is binary-classification only; regression has no
    # class balance to check.
    _degenerate_marker = ""
    _degenerate_marker = _flag_degenerate_confident_subset(flag_degenerate_conf_subset, is_regression, _conf_target, degenerate_class_ratio, _degenerate_marker)

    # Trailing space so the downstream concat ``f"...{ensemble_name}{_cov_tag}"``
    # doesn't slam the next token onto the closing bracket -- the
    # prod log showed ``[VAL COV=10%]notext prod_jobsdetails ...`` (no space
    # before "notext"). Empty tag stays empty (no double-space when off).
    # One coverage number goes into a name that then labels every split's line, so a bare "[COV=10%]" on a
    # TEST row reads as though it were that row's own coverage. It is not: the confident subset is selected
    # per split, and the number here is whichever split came first in the priority order above. Say which.
    _cov_tag = f" {_degenerate_marker}[COV={_cov_src[1]:.0f}% measured on {_cov_src[0]}] " if _cov_src else ""

    # Build config objects from flat params for confidence ensemble
    conf_flat_params = dict(
        df=None,
        drop_columns=[],
        model_name_prefix=f"Conf Ensemble {internal_ensemble_method} {ensemble_name}{_cov_tag}",
        train_idx=train_idx[train_conf] if (train_idx is not None and train_conf is not None) else None,
        test_idx=test_idx[test_conf] if (test_idx is not None and test_conf is not None) else None,
        val_idx=val_idx[val_conf] if (val_idx is not None and val_conf is not None) else None,
        compute_trainset_metrics=(_caller_compute_trainset_metrics and _has_split_predictions(conf_predictive_kwargs, "train")),
        compute_valset_metrics=(_caller_compute_valset_metrics and _has_split_predictions(conf_predictive_kwargs, "val")),
        compute_testset_metrics=(_caller_compute_testset_metrics and _has_split_predictions(conf_predictive_kwargs, "test")),
        **common_cfg,
        **conf_predictive_kwargs,
        **conf_target_kwargs,
        **kwargs_copy,
    )
    return _train_ensemble_from_flat_params(conf_flat_params)


def _collect_train_predictions(is_regression, level_models_and_predictions, _fallback_used, _use_cal):
    """Collect the train-time predictions of the ensemble members."""
    if not is_regression:
        train_predictions = [_oof_or_train(el, "oof_probs", "train_probs", _i, _fallback_used, _prefer_calibrated=_use_cal) for _i, el in enumerate(level_models_and_predictions)]
    else:
        # Probe every member once and take the regression path when ANY member has predictions. Deciding on member 0 alone dropped the
        # whole train-split ensemble when member 0 had neither OOF nor train predictions (audit 18-F10).
        _fallback_used.clear()
        _probed = [_oof_or_train(el, "oof_preds", "train_preds", _i, _fallback_used) for _i, el in enumerate(level_models_and_predictions)]
        if any(el is not None for el in _probed):
            train_predictions = [el.reshape(el.shape[0], -1) if (el is not None) else el for el in _probed]  # preserve row axis for multi-target (see val-branch note)
        else:
            train_predictions = []
    return train_predictions


def _confident_coverage_source(val_ensembled_predictions, val_confident_indices, val_target, test_ensembled_predictions, test_confident_indices, test_target, train_ensembled_predictions, train_confident_indices, train_target, _conf_target, _cov_src):
    """Find the first split with a non-empty confident subset and its coverage."""
    for _label, _full, _conf, _full_target in (
        ("VAL", val_ensembled_predictions, val_confident_indices, val_target),
        ("TEST", test_ensembled_predictions, test_confident_indices, test_target),
        ("TRAIN", train_ensembled_predictions, train_confident_indices, train_target),
    ):
        if _full is not None and _conf is not None and len(_full) > 0:
            _cov_src = (_label, 100.0 * len(_conf) / len(_full))
            if _full_target is not None and len(_full_target) == len(_full):
                _conf_target = _full_target[_conf]
            break
    return _conf_target, _cov_src


def _stack_member_predictions(_test_preds, next_ens_results):
    """Stack the member predictions of the test split."""
    try:
        _cols = []
        for _p in _test_preds:
            if _p is None:
                continue
            _a = np.asarray(_p, dtype=np.float64)
            if _a.ndim == 2 and _a.shape[1] == 2:
                _a = _a[:, 1]
            elif _a.ndim == 2 and _a.shape[1] > 2:
                # Multiclass / multi-target members have no single per-row score: ravel() would give N*K rows. Skip stamping (35-F5).
                logger.info("member test predictions are (N, %d); member_test_preds not stamped.", _a.shape[1])
                return
            _cols.append(_a.ravel())
        if len(_cols) >= 2:
            _w = min(c.shape[0] for c in _cols)
            if any(c.shape[0] != _w for c in _cols):
                logger.warning(
                    "member test predictions have different lengths %s; stacking the first %d rows of each.",
                    sorted({int(c.shape[0]) for c in _cols}), _w,
                )
            # train_and_evaluate_model returns (entry_namespace, train_df, val_df, test_df); stamp the namespace.
            _entry_ns = next_ens_results[0] if isinstance(next_ens_results, tuple) else next_ens_results
            _entry_ns.member_test_preds = np.column_stack([c[:_w] for c in _cols])
    except Exception as e:  # the member test-prediction stacking is skipped, so the ensemble lacks member_test_preds (18-F19)
        logger.warning("member test-prediction stacking failed; member_test_preds not stamped: %s", e, exc_info=True)


def _flag_degenerate_confident_subset(flag_degenerate_conf_subset, is_regression, _conf_target, degenerate_class_ratio, _degenerate_marker):
    """Flag a confident subset whose target has a single class."""
    if flag_degenerate_conf_subset and not is_regression and _conf_target is not None and len(_conf_target) > 0:
        _ct = np.asarray(_conf_target)
        if _ct.ndim == 1:
            # Count positives via boolean comparison so float / bool / int
            # targets all behave the same. Ratio is min/max regardless of
            # which class is the minority.
            # Count the ACTUAL label values, not a hard-wired 1 vs the rest: labels {0, 2} used to read as one-class and every subset was tagged (audit 18-F7).
            # A single label is degenerate; two labels are judged by their ratio; a multiclass subset is not a degenerate binary case and is left alone.
            _classes = np.unique(_ct)
            if _classes.shape[0] == 1:
                _degenerate_marker = "[DEGENERATE] "
            elif _classes.shape[0] == 2:
                _counts = [int((_ct == c).sum()) for c in _classes]
                _hi, _lo = max(_counts), min(_counts)
                if _hi > 0 and (_lo / _hi) < degenerate_class_ratio:
                    _degenerate_marker = "[DEGENERATE] "
    return _degenerate_marker
