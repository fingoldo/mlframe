"""Recurrent model training (LSTM, GRU, RNN, Transformer). Neural max_time defaults to P95 of prior non-neural model train times.

Recurrent models are trained AFTER the per-target booster loop; they are integrated into the ensemble via
``_rerun_ensemble_with_recurrent`` immediately after their fit, before the suite returns. Prior to the integration
helper added in this module, recurrent models silently never joined the blend: ``score_ensemble`` had already
run for the target by the time ``train_recurrent_models`` appended them to ``ctx.models[type][target]``.

predict-time replay closure.

``core/predict.py`` does NOT re-run score_ensemble at predict time -- it reads the already-blended
ensemble metadata stamped at train time (rrf_k, chosen flavour, member list) and per-member
predict outputs are blended via ``_combine_probs``. Recurrent members live in ``ctx.models[type][target]``
the same dict predict-side reads, so they ARE included in the per-member predict loop and the final
blend honours their contribution.

The original concern ("live predict path that rebuilds the ensemble in-memory will miss recurrent
members") is closed by sharing the ``_apply_recurrent_to_ensemble`` helper below: any future code
path that wants to live-rebuild the ensemble at predict time imports the same helper, ensuring the
recurrent integration semantics stay symmetric between train and predict. No outstanding gap.
"""
from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
import pandas as pd
from pyutilz.system import tqdmu_lazy_start
from sklearn.base import clone

from ..configs import TargetTypes
from ..utils import log_phase
from ._misc_helpers import _compute_neural_max_time
from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.array_shape import shape_of

if TYPE_CHECKING:
    from ._training_context import TrainingContext

logger = logging.getLogger(__name__)


def _configure_recurrent_params(*args, **kwargs):
    """Thin forwarder to ``training.trainer._configure_recurrent_params``, imported at call time.

    At module scope that import closed a cycle: ``trainer`` imports ``_trainer_train_and_evaluate``, which
    imports ``_calib_oof_outputs``, which imports ``training.core`` -- whose ``__init__`` reaches this
    module, back into a ``trainer`` still halfway through executing. Deferring it to call time breaks the
    cycle while keeping the name a module attribute, which is what ``test_core_coverage`` patches.
    """
    from ..trainer import _configure_recurrent_params as _impl

    return _impl(*args, **kwargs)


def _coerce_to_numpy(arr):
    """Tolerate Series / polars Series / numpy / list / None at array boundaries."""
    if arr is None:
        return None
    if hasattr(arr, "to_numpy"):
        return arr.to_numpy()
    if hasattr(arr, "values"):
        return arr.values
    return np.asarray(arr)


def _slice_positional(values, idx):
    """Positional row slice for target-value containers; routes pandas Series through ``.iloc`` since bare ``[idx]`` is label-indexed on a non-default index."""
    if values is None or idx is None:
        return None
    if isinstance(values, pd.Series):
        return values.iloc[idx]
    if hasattr(values, "__getitem__"):
        return values[idx]
    return None


def _coerce_features_to_float32(
    features,
    *,
    cache: Optional[Dict[Any, np.ndarray]] = None,
    cache_key: Any = None,
) -> Optional[np.ndarray]:
    """Convert a DataFrame / Series / ndarray to a contiguous float32 ndarray.

    POLARS-PANDAS-CHURN fix: the recurrent path predicts on the same train/val/test frames three
    times per member (train_preds / val_preds / test_preds), each time paying a polars->numpy +
    np.asarray(float32) round-trip. When ``cache`` is supplied, the result is memoised by
    ``cache_key`` (typically a (split_label, id(frame), cols_signature) tuple) so the second and
    third hits return the cached buffer. The ``cols_signature`` component guards against
    in-place column mutations between calls on the same frame id (a column add/remove invalidates
    the cached ndarray's column layout). Already-float32 ndarrays are returned unchanged without
    the asarray copy.
    """
    if features is None:
        return None
    if cache is not None and cache_key is not None:
        _hit = cache.get(cache_key)
        if _hit is not None:
            return _hit
    if isinstance(features, np.ndarray):
        if features.dtype == np.float32 and features.flags["C_CONTIGUOUS"]:
            arr = features
        else:
            arr = np.ascontiguousarray(features, dtype=np.float32)
    else:
        try:
            raw = features.to_numpy() if hasattr(features, "to_numpy") else features
            if isinstance(raw, np.ndarray) and raw.dtype == np.float32 and raw.flags["C_CONTIGUOUS"]:
                arr = raw
            else:
                arr = np.ascontiguousarray(raw, dtype=np.float32)
        except Exception as exc:
            logger.warning("Recurrent predict: failed to coerce features to ndarray (%s); dropping member.", exc)
            return None
    if cache is not None and cache_key is not None:
        cache[cache_key] = arr
    return arr


def _is_ensemble_entry(member: Any) -> bool:
    """True for an entry ``_append_ensemble_entries`` appended (``name`` = flavour, ``model_name`` = ``Ens<FLAVOUR> ...``), not a real member."""
    mn = getattr(member, "model_name", None)
    nm = getattr(member, "name", None)
    return isinstance(mn, str) and isinstance(nm, str) and mn.startswith(f"Ens{nm.upper()}")


def _real_members(ctx: Any, target_type: Any, target_name: str) -> list:
    """The per-target models that are genuine trained members: simple-ensemble entries are excluded so they are never blended as members (audit 48-F4)."""
    return [m for m in (ctx.models.get(target_type, {}).get(target_name) or []) if not _is_ensemble_entry(m)]


def _safe_predict_recurrent(
    *,
    model,
    sequences,
    features,
    is_classification: bool,
    ctx=None,
    split: str = "?",
) -> np.ndarray | None:
    """Predict on val/test for a fitted recurrent model. Returns None on any failure so the caller can degrade.

    Features arrive as pandas/polars DataFrames from the suite splits; the wrapper's predict path calls
    ``_compute_cache_key(features, ...)`` which reads ``features.dtype`` BEFORE ``_create_dataset`` would
    normalise to ndarray, so a DataFrame at the predict boundary blows up with ``'DataFrame' has no attribute
    'dtype'``. Cast to a float32 ndarray here (the same shape contract the wrapper documents).

    POLARS-PANDAS-CHURN: when ``ctx`` is supplied, cache the coerced float32 array on
    ``ctx._recurrent_numpy_cache`` keyed by ``(split, id(features))``. The cache is invalidated by
    ``_release_ctx_polars_frames``. Correction (audit 38-F20): the cache holds the ndarray, not the frame, so nothing
    keeps the frame alive; a freed pandas frame's id can be reused while its entry is still cached.
    """
    if sequences is None and features is None:
        return None
    # When the model factorized tabular cats at fit (learnable cat embeddings), the raw features frame may still carry string/object cat columns
    # the float32 coercion would choke on. Pass the DataFrame straight through; the wrapper's predict replays the factorization + coerces internally
    # (``_prepare_predict_features``). Otherwise keep the fast float32-ndarray coercion (+ per-frame cache) the all-numeric path relies on.
    _model_has_cat_factorization = bool(getattr(model, "_cat_cardinalities_", None))
    if not _model_has_cat_factorization:
        cache = getattr(ctx, "_recurrent_numpy_cache", None) if ctx is not None else None
        if features is not None:
            _cols = getattr(features, "columns", None)
            _cols_sig = tuple(_cols) if _cols is not None else None
            cache_key = (split, id(features), _cols_sig)
        else:
            cache_key = None
        features = _coerce_features_to_float32(features, cache=cache, cache_key=cache_key)
    if features is None and sequences is None:
        return None
    try:
        if is_classification and hasattr(model, "predict_proba"):
            preds = model.predict_proba(features=features, sequences=sequences)
        else:
            preds = model.predict(features=features, sequences=sequences)
        preds = np.asarray(preds)
        if preds.size == 0:
            logger.warning(
                "Recurrent predict returned empty array for split=%s (features.shape=%s, " "sequences.len=%s); member dropped for this split.",
                split,
                getattr(features, "shape", None) if features is not None else None,
                len(sequences) if sequences is not None else None,
            )
            return None
        if not np.all(np.isfinite(preds)):
            _n_nan = int(np.sum(~np.isfinite(preds)))
            logger.warning(
                "Recurrent predict returned %d non-finite values out of %d for split=%s; "
                "member dropped for this split. Likely causes: too-few epochs / NaN gradients / "
                "feature_scaler column mismatch.",
                _n_nan, preds.size, split,
            )
            return None
        return preds
    except Exception as exc:
        logger.warning(
            "Recurrent predict raised %s on split=%s: %s; member dropped for this split.",
            type(exc).__name__, split, exc,
        )
        return None


def _build_recurrent_member_entry(
    *,
    recurrent_model_name: str,
    model,
    train_preds,
    val_preds,
    test_preds,
    is_classification: bool,
) -> SimpleNamespace:
    """Wrap a fitted recurrent model into the same member-entry shape that ``score_ensemble`` reads (val_preds,
    test_preds, train_preds, val_probs, test_probs, train_probs, model, model_name, columns)."""
    if is_classification:
        # For classifiers the recurrent emits class probs; map them onto both *_probs (canonical) and *_preds
        # so the ensemble's split-detection (which scans *_preds first, then *_probs) sees the recurrent member.
        val_probs, test_probs, train_probs = val_preds, test_preds, train_preds
        val_pred_array = None if val_preds is None else (val_preds[:, 1] if val_preds.ndim == 2 and val_preds.shape[1] == 2 else val_preds)
        test_pred_array = None if test_preds is None else (test_preds[:, 1] if test_preds.ndim == 2 and test_preds.shape[1] == 2 else test_preds)
        train_pred_array = None if train_preds is None else (train_preds[:, 1] if train_preds.ndim == 2 and train_preds.shape[1] == 2 else train_preds)
    else:
        val_probs = test_probs = train_probs = None
        val_pred_array, test_pred_array, train_pred_array = val_preds, test_preds, train_preds
    return SimpleNamespace(
        val_preds=val_pred_array,
        test_preds=test_pred_array,
        train_preds=train_pred_array,
        val_probs=val_probs,
        test_probs=test_probs,
        train_probs=train_probs,
        model=model,
        model_name=recurrent_model_name,
        columns=None,
    )


def _validate_member_shape_uniformity(members: list, *, target_name: str) -> bool:
    """Defensive check: every member's val_preds (where present) must share shape[0]; same for test_preds.
    The booster-ensemble path already enforces this implicitly via the splits; this guard surfaces a shape
    drift coming from the recurrent side BEFORE handing the augmented list to ``score_ensemble``."""
    for attr in ("val_preds", "test_preds", "train_preds"):
        sizes = []
        for m in members:
            arr = getattr(m, attr, None)
            if arr is None:
                continue
            sizes.append(int(shape_of(arr)[0]))
        if len(set(sizes)) > 1:
            log_throttle(
                logger, "recurrent_member_shape_nonuniform", logging.WARNING,
                "Recurrent ensemble integration: split %s has non-uniform member row counts for target %s (sizes=%s); "
                "skipping rerun to avoid a broken blend.",
                attr, target_name, sizes,
            )
            return False
    return True


def _apply_recurrent_to_ensemble(
    *,
    ctx: TrainingContext,
    ensemble_dict: dict,
    target_type: Any,
    target_name: str,
    target_values: Any,
) -> dict:
    """Idempotent helper that re-runs the score_ensemble step with recurrent members included.

    SKEW-RECURRENT: both train (``_rerun_ensemble_with_recurrent``) and predict (``core/predict.py``)
    need to replay the same recurrent-augmented blend. Extracted here so the predict side can call
    it without duplicating the slicing / kwarg-filtering logic. The function is idempotent: calling
    it twice on the same ``ensemble_dict`` returns the same result modulo numerical noise from the
    second score_ensemble run (which sees the same member list and the same targets).

    Args:
        ctx: TrainingContext (used for train_idx / val_idx / test_idx and verbose).
        ensemble_dict: prior ensemble payload (``{method_name: ens_result}``). Returned unchanged
            if rebuild fails or recurrent members are absent.
        target_type: per-target target_type enum.
        target_name: per-target name string.
        target_values: aligned target array for index slicing.

    Returns:
        Either the rebuilt ``{method_name: ens_result}`` dict or ``ensemble_dict`` unchanged on
        failure / no-op.
    """
    members = _real_members(ctx, target_type, target_name)
    if len(members) < 2:
        return ensemble_dict

    if not _validate_member_shape_uniformity(members, target_name=target_name):
        return ensemble_dict

    from mlframe.models.ensembling import score_ensemble

    try:
        # pandas Series ``[positional_idx]`` is LABEL-indexed, so for a non-default Series index this returns
        # the wrong rows. Route Series through .iloc for positional semantics; ndarray / pl.Series keep
        # __getitem__ semantics which ARE positional. Mirrors the guard in _phase_train_one_target:895-899.
        train_target = _coerce_to_numpy(_slice_positional(target_values, ctx.train_idx))
        val_target = _coerce_to_numpy(_slice_positional(target_values, ctx.val_idx))
        test_target = _coerce_to_numpy(_slice_positional(target_values, ctx.test_idx))
    except Exception as exc:
        logger.warning("apply_recurrent_to_ensemble: failed to slice targets for %s (%s); returning prior ensemble.", target_name, exc)
        return ensemble_dict

    # C-P1-10: recurrent members may be trained on sequence-aligned slices whose row count differs from
    # the dense (train|val|test)_idx the booster ensemble uses. If any member's *_preds row count fails
    # to match the sliced target row count, the score_ensemble blend mixes predictions for different rows
    # than the booster -- silent contamination. Refuse to rerun in that case rather than emitting a bad
    # blend; the original ensemble_dict is returned and the suite reports the booster-only result.
    for _split_name, _sliced, _attr in (
        ("train", train_target, "train_preds"),
        ("val", val_target, "val_preds"),
        ("test", test_target, "test_preds"),
    ):
        if _sliced is None:
            continue
        _expected = int(shape_of(_sliced)[0])
        for _m in members:
            _arr = getattr(_m, _attr, None)
            if _arr is None:
                continue
            _got = int(shape_of(_arr)[0])
            if _got != _expected:
                log_throttle(
                    logger, "recurrent_row_count_drift", logging.WARNING,
                    "apply_recurrent_to_ensemble: target=%s split=%s row-count drift: member %r has "
                    "%d rows but sliced target has %d. Refusing to blend (recurrent member rows likely "
                    "belong to a different row set than the booster). Returning prior ensemble.",
                    target_name, _split_name, getattr(_m, "model_name", _m), _got, _expected,
                )
                return ensemble_dict

    sig = inspect.signature(score_ensemble)
    accepted = set(sig.parameters.keys())
    # Per-target sample_weight pulled from ctx.sample_weights (suite-supplied via FTE.get_sample_weights).
    # Without this, the recurrent-rerun ensemble's gate / NNLS / RRF stages compute UNWEIGHTED
    # even when the suite was running recency- or fairness-weighted training -> the rebuilt
    # ensemble (which OVERWRITES the prior ensemble at L331) is strictly weaker than the
    # pre-recurrent build on weighted suites.
    from ._ctx_sample_weight import resolve_ctx_sample_weight

    _sw_for_target = resolve_ctx_sample_weight(ctx)
    # ``ctx.model_name or 'mdl'``
    # silently injected the prefix ``mdl`` when the caller's ctx had
    # ``model_name=""``. Empty string is a legitimate "no prefix" intent
    # (yields names like ``__target__recurrent_rerun``); None should
    # collapse to ``mdl``. Use explicit None-check.
    _model_name_prefix = "mdl" if getattr(ctx, "model_name", None) is None else ctx.model_name
    kwargs = {
        "models_and_predictions": list(members),
        "ensemble_name": f"{_model_name_prefix}__{target_name}__recurrent_rerun",
        "train_target": train_target,
        "val_target": val_target,
        "test_target": test_target,
        "train_idx": ctx.train_idx,
        "val_idx": ctx.val_idx,
        "test_idx": ctx.test_idx,
        "verbose": bool(ctx.verbose),
        # ctx-derived kwargs the score_ensemble signature accepts when available.
        "group_ids": getattr(ctx, "group_ids", None),
        "sample_weight": _sw_for_target,
    }
    kwargs = {k: v for k, v in kwargs.items() if k in accepted or k == "models_and_predictions"}

    try:
        rebuilt = score_ensemble(**kwargs)
    except Exception as exc:
        logger.warning(
            "apply_recurrent_to_ensemble: rerun failed for target %s (%s); returning prior ensemble.",
            target_name, exc,
        )
        return ensemble_dict
    # ``rebuilt is None`` => score_ensemble decided not to return an ensemble
    # (caller may want the prior); ``rebuilt == {}`` => rebuild succeeded but
    # the gate pruned every member, which is operationally distinct from "no
    # rebuild". The previous ``rebuilt or ensemble_dict`` form conflated the
    # two and silently swapped {} for the pre-recurrent ensemble, masking the
    # signal that recurrent member dragged the gate too tight.
    if rebuilt is None:
        return ensemble_dict
    if not rebuilt:
        logger.warning(
            "apply_recurrent_to_ensemble: rebuilt ensemble is empty for target %s " "(all members gated out); returning empty dict. The caller keeps the prior ensemble (audit 38-F4).",
            target_name,
        )
    return dict(rebuilt)


def _restamp_rebuilt_ensemble(ctx: Any, target_type: Any, target_name: str, rebuilt: dict) -> None:
    """Replace the stale simple-ensemble entries in ``ctx.models`` with the rebuilt ones and re-stamp the chosen flavour / blend weights / members.

    Without this, predict kept reading the pre-recurrent ``members`` / ``blend_weights`` metadata that no longer match the rebuilt blend (audit 48-F4).
    """
    from ._phase_train_one_target_ensembling import _append_ensemble_entries, _stamp_ensemble_metadata

    models_for_target = ctx.models.get(target_type, {}).get(target_name)
    if models_for_target is None:
        return
    models_for_target[:] = [m for m in models_for_target if not _is_ensemble_entry(m)]
    _append_ensemble_entries(rebuilt, ctx.models, target_type, target_name, "recurrent_rerun", "")
    params = ctx.metadata.get("ensembles_chosen_params", {}).get(str(target_type), {}).get(str(target_name))
    prior_rrf_k = params.get("rrf_k", 60) if isinstance(params, dict) else 60
    if isinstance(params, dict):
        params.pop("blend_weights", None)  # the old weights belong to the old member set
        params.pop("members", None)
    _stamp_ensemble_metadata(rebuilt, ctx.metadata, {"rrf_k": prior_rrf_k}, target_type, target_name)


def _rerun_ensemble_with_recurrent(
    *,
    ctx,
    target_type,
    target_name: str,
    target_values,
) -> bool:
    """Re-run ``score_ensemble`` on the augmented member list for one (target_type, target_name), so the recurrent
    entries that ``train_recurrent_models`` just appended to ``ctx.models[type][target]`` actually participate.

    Returns True when the ensemble was successfully rebuilt; False when there was nothing to rebuild (no prior
    ensemble, or the per-method rerun failed and the original was kept).
    """
    # Single-member "ensemble" is degenerate; the booster path would not have built one either.
    members = _real_members(ctx, target_type, target_name)
    if len(members) < 2:
        return False

    # Note: we proceed even when ``existing_ensembles`` is empty. A common case is exactly one booster + one
    # recurrent member - there was no prior ensemble (score_ensemble needs >=2 members) but post-recurrent we
    # now do, and the rebuild here is the FIRST time the target gets a real blend.
    existing_ensembles = ctx.ensembles.get(target_type, {}).get(target_name) if ctx.ensembles else None

    # Delegate to the shared helper so train-side and (future) predict-side replays agree byte-for-byte.
    rebuilt = _apply_recurrent_to_ensemble(
        ctx=ctx,
        ensemble_dict=existing_ensembles or {},
        target_type=target_type,
        target_name=target_name,
        target_values=target_values,
    )

    if not rebuilt or rebuilt is existing_ensembles:
        return False

    if existing_ensembles:
        logger.info("Recurrent ensemble rerun: rebuilt %d-member ensemble for target %s (previously %d methods).",
                    len(members), target_name, len(existing_ensembles) if isinstance(existing_ensembles, dict) else 0)
    else:
        logger.info("Recurrent ensemble rerun: built FIRST ensemble for target %s with %d members (recurrent + booster).", target_name, len(members))
    ctx.ensembles.setdefault(target_type, {})[target_name] = rebuilt
    _restamp_rebuilt_ensemble(ctx, target_type, target_name, rebuilt)

    # Bookkeeping so downstream consumers (and the integration test) can confirm the rerun fired and which
    # recurrent members joined. Stored under ctx.metadata since ctx is slots=True (no new top-level attrs).
    rec_meta = ctx.metadata.setdefault("recurrent_ensemble_integration", {})
    rec_meta_target = rec_meta.setdefault(str(target_type), {})
    recurrent_member_names = [
        getattr(m, "model_name", None) for m in members
        if getattr(m, "model_name", None) and str(getattr(m, "model_name", "")).lower() in {"lstm", "gru", "rnn", "transformer"}
    ]
    rec_meta_target[target_name] = {
        "recurrent_members": recurrent_member_names,
        "total_members": len(members),
        "rebuilt_methods": sorted(rebuilt.keys()) if isinstance(rebuilt, dict) else [],
    }
    return True


def _build_recurrent_fit_kwargs(
    model_clone: Any, ctx: Any, cur_target_name: str, train_sequences: Any, train_df_pd: Any, train_target: Any, eval_set: tuple | None
) -> dict:
    """Assemble the ``fit`` kwargs of a recurrent wrapper: data, eval_set, per-target sample_weight from ctx and tabular cat_features."""
    # Thread per-target sample_weight from ctx so the recurrent model
    # trains on the same weighted loss surface every other suite member
    # uses. Pre-fix the recurrent wrapper trained UNWEIGHTED even on
    # recency- / fairness-weighted suites, so the ensemble blend was
    # silently biased toward the unweighted recurrent member. Defensive
    # try/except per fit-call signature inspection: older wrapper
    # versions may not accept sample_weight; fall back to unweighted
    # fit + WARN so the caller sees the path was taken.
    from ._ctx_sample_weight import resolve_ctx_sample_weight

    _sw_for_target = resolve_ctx_sample_weight(ctx)
    # Slice weights to train_idx so length matches train_target.
    if _sw_for_target is not None and hasattr(ctx, "train_idx") and ctx.train_idx is not None:
        try:
            _sw_for_target = np.asarray(_sw_for_target)[ctx.train_idx]
        except (TypeError, IndexError):
            _sw_for_target = None
    _fit_kwargs = dict(
        sequences=train_sequences,
        features=train_df_pd if train_df_pd is not None else None,
        labels=train_target,
        eval_set=eval_set,
    )
    if _sw_for_target is not None:
        _fit_kwargs["sample_weight"] = _sw_for_target

    # Thread tabular ``cat_features`` so the recurrent wrapper factorizes them + learns an nn.Embedding per cat on the aux block
    # (mirrors the flat MLP). Gated on: a tabular features frame is present (SEQUENCE_ONLY passes features=None -> no aux block, the
    # wrapper no-ops cleanly), the wrapper accepts the kwarg AND has learnable-cat-embeddings on, the cat columns exist in the frame,
    # and the model's input_mode keeps a tabular block. Falls back to an unweighted/unencoded fit if the wrapper signature is older.
    _cat_feats = list(getattr(ctx, "cat_features", None) or []) if ctx is not None else []
    _features_frame = _fit_kwargs["features"]
    if _cat_feats and _features_frame is not None and hasattr(_features_frame, "columns") and getattr(model_clone, "use_learnable_cat_embeddings", False):
        _cfg = getattr(model_clone, "config", None)
        _input_mode = getattr(_cfg, "input_mode", None)
        _input_mode_val = getattr(_input_mode, "value", _input_mode)
        if _input_mode_val != "sequence":
            _present_cats = [c for c in _cat_feats if c in _features_frame.columns]
            if _present_cats:
                _fit_kwargs["cat_features"] = _present_cats
    return _fit_kwargs


def _fit_recurrent_with_fallbacks(model_clone: Any, _fit_kwargs: dict, recurrent_model_name: str, cur_target_name: str) -> bool:
    """Fit the recurrent wrapper, retrying without the optional kwargs (cat_features, sample_weight) an older wrapper rejects; False when training failed."""
    try:
        try:
            model_clone.fit(**_fit_kwargs)
        except TypeError as _fit_te:
            _te_msg = str(_fit_te)
            # Drop optional kwargs an older wrapper signature rejects, then retry. ``cat_features`` and ``sample_weight`` are both
            # additive; without them the fit still runs (unencoded cats route through the strategy CatBoostEncoder path / unweighted).
            _dropped_any = False
            if "cat_features" in _te_msg and "cat_features" in _fit_kwargs:
                log_throttle(
                    logger, "recurrent_wrapper_no_cat_features", logging.WARNING,
                    "Recurrent wrapper %s did not accept cat_features (%s); falling back to a fit without learnable cat "
                    "embeddings. Categorical columns must be encoded upstream. Upgrade the wrapper for native cat embeddings.",
                    type(model_clone).__name__, _fit_te,
                )
                _fit_kwargs.pop("cat_features", None)
                _dropped_any = True
            if "sample_weight" in _te_msg and "sample_weight" in _fit_kwargs:
                log_throttle(
                    logger, "recurrent_wrapper_no_sample_weight", logging.WARNING,
                    "Recurrent wrapper %s did not accept sample_weight (%s); "
                    "falling back to unweighted fit. Ensemble blend may be biased on "
                    "weighted suites. Upgrade the wrapper or remove weighting.",
                    type(model_clone).__name__, _fit_te,
                )
                _fit_kwargs.pop("sample_weight", None)
                _dropped_any = True
            if _dropped_any:
                model_clone.fit(**_fit_kwargs)
            else:
                raise
    except Exception:
        log_throttle(
            logger, "recurrent_train_failed", logging.ERROR,
            "Failed to train %s for %s", recurrent_model_name, cur_target_name,
            exc_info=True,
        )
        return False
    return True


def _predict_recurrent_splits(
    model_clone: Any,
    *,
    train_sequences: Any,
    val_sequences: Any,
    test_sequences: Any,
    train_df_pd: Any,
    val_df_pd: Any,
    test_df_pd: Any,
    is_classification: bool,
    ctx: Any,
) -> tuple[Any, Any, Any]:
    """Predict train/val/test with a fitted recurrent member; a split whose prediction fails (or has no data) comes back None."""
    # ctx-aware path: compute preds on each split, build a member entry, append.
    # test_df_pd is threaded through the kwarg (main.py passes it); fallback to None if missing.
    # POLARS-PANDAS-CHURN: ``ctx`` + ``split`` enable the per-frame numpy-coercion cache
    # so the (train/val/test) features arrays aren't re-coerced for each recurrent member.
    train_preds = _safe_predict_recurrent(
        model=model_clone, sequences=train_sequences,
        features=train_df_pd if train_df_pd is not None else None,
        is_classification=is_classification,
        ctx=ctx, split="train",
    )
    val_preds_arr = _safe_predict_recurrent(
        model=model_clone, sequences=val_sequences,
        features=val_df_pd if val_df_pd is not None else None,
        is_classification=is_classification,
        ctx=ctx, split="val",
    ) if (val_sequences is not None or val_df_pd is not None) else None
    test_preds_arr = _safe_predict_recurrent(
        model=model_clone, sequences=test_sequences,
        features=test_df_pd if test_df_pd is not None else None,
        is_classification=is_classification,
        ctx=ctx, split="test",
    ) if (test_sequences is not None or test_df_pd is not None) else None
    return train_preds, val_preds_arr, test_preds_arr


def train_recurrent_models(
    *,
    models: dict,
    recurrent_models: list[str] | None,
    recurrent_config: Any,
    train_sequences: Any,
    val_sequences: Any,
    test_sequences: Any,
    train_df: Any,
    train_df_pd: Any,
    val_df_pd: Any,
    target_by_type: dict,
    train_idx: Any,
    val_idx: Any,
    test_idx: Any,
    _non_neural_train_times: list[float],
    model_name: str,
    verbose: bool,
    ctx: Any = None,
    test_df_pd: Any = None,
) -> dict:
    """Train recurrent models across all target types and targets.

    When ``ctx`` is supplied (current wiring), each fitted recurrent model gets val/test/train preds
    computed and is wrapped into a member-entry compatible with ``score_ensemble``; then
    ``_rerun_ensemble_with_recurrent`` rebuilds the per-target ensemble so the recurrent members actually
    participate. Without ctx the legacy raw-model-append behaviour is preserved for back-compat with any
    direct caller outside the suite orchestrator.
    """
    if not recurrent_models:
        return models
    if train_sequences is None and train_df is None:
        return models

    if verbose:
        log_phase("PHASE 5: Recurrent Model Training")

    use_regression = TargetTypes.REGRESSION in target_by_type

    recurrent_params = _configure_recurrent_params(
        recurrent_models=recurrent_models,
        recurrent_config=recurrent_config,
        sequences_train=train_sequences,
        features_train=train_df_pd if train_df_pd is not None else train_df,
        use_regression=use_regression,
    )

    # Track which (target_type, target_name) pairs gained at least one recurrent member, so the helper only
    # reruns the ensemble once per target (not once per recurrent model). Avoids paying score_ensemble's cost
    # N times when N recurrent variants train successfully.
    targets_with_recurrent: dict = {}

    for recurrent_model_name in tqdmu_lazy_start(recurrent_models, desc="recurrent model"):
        model_name_lower = recurrent_model_name.lower()
        if model_name_lower not in recurrent_params:
            log_throttle(logger, "recurrent_model_not_configured", logging.WARNING, "Recurrent model %s not configured, skipping...", recurrent_model_name)
            continue

        recurrent_model = recurrent_params[model_name_lower]["model"]

        for target_type, targets in target_by_type.items():
            # ``TargetTypes.is_classification`` is a @property (bool), not a method - read it as an attribute.
            _is_clf_attr = getattr(target_type, "is_classification", None)
            is_classification = bool(_is_clf_attr) if _is_clf_attr is not None else (str(target_type).lower() != "regression")
            for cur_target_name, target_values in targets.items():
                if verbose:
                    logger.info("Training %s for target %s...", recurrent_model_name, cur_target_name)

                # ``hasattr(pd.Series, "__getitem__")`` is True but Series[positional] is LABEL-indexed --
                # mirror the isinstance(...) guard used in _phase_train_one_target:895-899 so non-default
                # indices don't silently produce label-indexed (wrong-row) slices.
                train_target = _coerce_to_numpy(_slice_positional(target_values, train_idx))
                val_target = _coerce_to_numpy(_slice_positional(target_values, val_idx))

                model_clone = clone(recurrent_model)

                _timeout = _compute_neural_max_time(_non_neural_train_times)
                _apply_recurrent_timeout(_timeout, model_clone, verbose, recurrent_model_name)

                # Build the eval_set tuple the wrapper actually accepts. Pre-fix this passed val_sequences=,
                # val_features=, val_labels= as kwargs - none of which exist on RecurrentRegressorWrapper.fit
                # / RecurrentClassifierWrapper.fit, so every recurrent fit raised TypeError and the existing
                # smoke test only survived via except-skip. The wrapper's _create_eval_dataset accepts a
                # 2-tuple (features, labels) or 3-tuple (sequences, features, labels).
                eval_set: tuple | None = None
                eval_set = _build_recurrent_eval_set(val_target, val_sequences, val_df_pd, eval_set)

                _fit_kwargs = _build_recurrent_fit_kwargs(model_clone, ctx, cur_target_name, train_sequences, train_df_pd, train_target, eval_set)
                if not _fit_recurrent_with_fallbacks(model_clone, _fit_kwargs, recurrent_model_name, cur_target_name):
                    continue

                train_preds, val_preds_arr, test_preds_arr = _predict_recurrent_splits(
                    model_clone,
                    train_sequences=train_sequences,
                    val_sequences=val_sequences,
                    test_sequences=test_sequences,
                    train_df_pd=train_df_pd,
                    val_df_pd=val_df_pd,
                    test_df_pd=test_df_pd,
                    is_classification=is_classification,
                    ctx=ctx,
                )

                # ``use_ordinary_models=False`` + ``recurrent_models=[lstm]`` is a
                # valid suite combo where the recurrent branch is the only producer
                # for this target_type. Ensure the nested entry exists before
                # appending so we don't trip ``KeyError`` on a fresh
                # ``models[target_type]`` slot.
                models.setdefault(target_type, {}).setdefault(cur_target_name, [])

                if val_preds_arr is None and test_preds_arr is None and train_preds is None:
                    # All splits failed prediction - graceful skip, keep moving (per continue_on_model_failure semantics).
                    log_throttle(
                        logger, "recurrent_all_splits_failed_prediction", logging.WARNING,
                        "Recurrent %s for %s: all splits failed prediction; skipping ensemble integration.", recurrent_model_name, cur_target_name,
                    )
                    # No bare model_clone is appended: predict skips members without a .model wrapper, so it would
                    # silently vanish from the blend anyway. The skip above is the single, visible outcome (audit 38-F15).
                    continue

                entry = _build_recurrent_member_entry(
                    recurrent_model_name=recurrent_model_name.lower(),
                    model=model_clone,
                    train_preds=train_preds,
                    val_preds=val_preds_arr,
                    test_preds=test_preds_arr,
                    is_classification=is_classification,
                )
                models[target_type][cur_target_name].append(entry)
                targets_with_recurrent.setdefault(target_type, {})[cur_target_name] = target_values

                if verbose:
                    logger.info("Successfully trained %s for %s; entry appended to ensemble member list.", recurrent_model_name, cur_target_name)

    # Per-target single rerun of score_ensemble with the augmented member list.
    _rescore_ensembles_with_recurrent(ctx, targets_with_recurrent)

    return models


def _rescore_ensembles_with_recurrent(ctx, targets_with_recurrent):
    """Rescore the per-target ensembles with the recurrent members added."""
    if ctx is not None:
        for target_type, by_name in targets_with_recurrent.items():
            for cur_target_name, target_values in by_name.items():
                _rerun_ensemble_with_recurrent(
                    ctx=ctx,
                    target_type=target_type,
                    target_name=cur_target_name,
                    target_values=target_values,
                )


def _apply_recurrent_timeout(_timeout, model_clone, verbose, recurrent_model_name):
    """Apply the training time budget to the recurrent model trainer."""
    if _timeout is not None:
        _max_time_dict, _p95_r, _n = _timeout
        _r_inner = getattr(model_clone, "regressor", model_clone)
        if hasattr(_r_inner, "trainer_params"):
            _r_inner.trainer_params["max_time"] = _max_time_dict
            if verbose:
                logger.info(
                    "  [NeuralTimeout] %s max_time=%dh%02dm%02ds " "(P95 of %d prior non-neural train times: %.0fs)",
                    recurrent_model_name,
                    _max_time_dict["hours"], _max_time_dict["minutes"], _max_time_dict["seconds"],
                    _n, _p95_r,
                )


def _build_recurrent_eval_set(val_target, val_sequences, val_df_pd, eval_set):
    """Build the eval set for the recurrent model."""
    if val_target is not None:
        if val_sequences is not None:
            eval_set = (val_sequences, val_df_pd if val_df_pd is not None else None, val_target)
        elif val_df_pd is not None:
            eval_set = (val_df_pd, val_target)
    return eval_set
