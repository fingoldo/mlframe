"""ICE (Integral Calibration Error) metric for ``mlframe.metrics.core``.

Split out from ``core.py`` to keep that file below the 1k-line monolith
threshold. Behaviour preserved bit-for-bit; every moved symbol is
re-exported from ``core`` so existing
``from mlframe.metrics.core import ICE, compute_probabilistic_multiclass_error``
imports continue to work.

What lives here:
  - ``compute_probabilistic_multiclass_error`` (multi-class fastpath +
    legacy per-class loop)
  - ``ICE`` class (CatBoost ``eval_metric`` adapter with optional
    calibration-plot side effect)
  - ``_install_catboost_sklearn_clone_patch`` and the install call so
    CatBoost+ICE survives ``sklearn.base.clone()``
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence, Tuple, Union, cast

import numpy as np

from .calibration import ICE_UNCOMPUTABLE
import pandas as pd
import polars as pl

from pyutilz.pythonlib import store_params_in_object, get_parent_func_args

# Helpers used inside the metric body live in core.py / sibling modules.
# ``fast_brier_score_loss`` / ``fast_precision`` / CB logits-to-probs all live
# in ``core.py``; we import them lazily inside the function/method bodies
# (rather than at module top) to dodge the ``metrics -> core -> _ice_metric
# -> core`` import cycle that an eager ``from . import core`` would trigger
# (and that ``tests/test_meta/test_no_import_cycles.py`` flags as a hard fail).
from mlframe.metrics.classification.shared import fast_calibration_report, ice_kernel_dispatch as _ice_kernel_dispatch, fast_ice_only

from mlframe.utils.log_throttle import log_throttle
logger = logging.getLogger(__name__)


def _class_indicator_raw(y_true, class_id, labels, multilabel: bool):
    """The indicator of class ``class_id`` in ``y_true`` in the caller's own container: the label-matrix column when multilabel, else ``y_true == labels[class_id]`` (or ``== class_id`` without ``labels``).

    The one definition of "which rows belong to this class" for the three places that build it; each caller converts the result to the dtype it needs (25-F50).
    """
    if multilabel:
        return y_true[:, class_id]
    if labels is not None:
        return y_true == labels[class_id]
    return y_true == class_id


def _every_class_bins_uniform(probs, y_true, labels, multilabel: bool) -> bool:
    """Whether the shared binning resolver picks UNIFORM bins for every class the metric scores.

    The batched ICE kernel only bins uniformly. When the resolver asks for equal-population bins for any class (a rare
    positive class), the caller takes the per-class loop instead, where ``fast_ice_only`` honours the strategy - so the
    metric and the calibration report that prints it stay on one partition.
    """
    from .calibration import resolve_binning_strategy

    for c in range(len(probs)):
        if len(probs) == 2 and c == 0 and not multilabel:
            continue
        yt = _class_indicator_raw(y_true, c, labels, multilabel)
        if isinstance(yt, pl.Series):
            yt = yt.to_numpy()
        if resolve_binning_strategy(np.asarray(yt, dtype=np.int8), "auto") != "uniform":
            return False
    return True


def _nonuniform_weights(sample_weight) -> Optional[np.ndarray]:
    """``sample_weight`` as float64 when it actually weights rows differently; None for no weights or equal weights,
    which leave every ICE component unchanged, so those calls keep the unweighted kernels bit for bit."""
    if sample_weight is None:
        return None
    w = np.ascontiguousarray(np.asarray(sample_weight, dtype=np.float64).reshape(-1))
    if w.size == 0 or np.all(w == w[0]):
        return None
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("sample_weight must be finite and non-negative")
    return w


def _weighted_multiclass_error(probs, y_true, labels, multilabel, w, *, method, nbins, use_weighted_calibration, mae_weight, std_weight,
                               brier_loss_weight, roc_auc_weight, pr_auc_weight, min_roc_auc, roc_auc_penalty, coverage_weight,
                               weight_by_class_npositives, return_per_class) -> float | tuple[float, dict]:
    """ICE under per-row weights: every component weighted (see ``_ice_kernel_weighted``), bins chosen per class like the
    unweighted metric (equal-mass bins for a rare positive class, equal-width otherwise)."""
    from .calibration import resolve_binning_strategy
    from mlframe.metrics.classification.shared import batch_per_class_ice_weighted, bin_index

    if method != "multicrit":
        raise ValueError(f"sample_weight is supported for method='multicrit' only, got {method!r}")
    _class_ids = [c for c in range(len(probs)) if not (len(probs) == 2 and c == 0 and not multilabel)]
    _y_pred_NK, _y_true_NK = _stack_class_columns(probs, y_true, labels, multilabel, _class_ids)
    if w.shape[0] != _y_pred_NK.shape[0]:
        raise ValueError(f"sample_weight has {w.shape[0]} rows, predictions have {_y_pred_NK.shape[0]}")
    _desc_idx_NK = np.ascontiguousarray(np.argsort(-_y_pred_NK, axis=0).astype(np.int64))
    _bin_idx_NK = np.ascontiguousarray(np.column_stack([
        bin_index(_y_true_NK[:, k], _y_pred_NK[:, k], w, nbins, resolve_binning_strategy(_y_true_NK[:, k], "auto"))
        for k in range(_y_pred_NK.shape[1])
    ]))
    ice_per_class = batch_per_class_ice_weighted(
        _y_true_NK, _y_pred_NK, _desc_idx_NK, _bin_idx_NK, w, nbins, bool(use_weighted_calibration), float(mae_weight), float(std_weight),
        float(brier_loss_weight), float(roc_auc_weight), float(pr_auc_weight), float(min_roc_auc), float(roc_auc_penalty), float(coverage_weight),
    )
    return _reduce_per_class(ice_per_class, _class_ids, _y_true_NK, weight_by_class_npositives, return_per_class, sample_weight=w)


def _stack_class_columns(probs, y_true, labels, multilabel: bool, _class_ids):
    """``(y_pred_NK float64, y_true_NK int8)`` for the scored classes, as the batched kernels take them."""
    # Stack y_pred_NK. column_stack on a single-element list still
    # allocates a fresh (N, 1) array; cheaper to ``.reshape(-1, 1)``
    # on the already-contiguous column. Binary classification
    # (the iter#5 hot path) hits this K=1 case on every LGB eval
    # callback, so the saving is real (~5s on 400K-row 200-iter LGB).
    _y_pred_cols = []
    for _c in _class_ids:
        _yp = probs[_c]
        if isinstance(_yp, pl.Series):
            _yp = _yp.to_numpy()
        elif isinstance(_yp, (pd.Series,)):
            # ``.to_numpy()`` materialises nullable Int/Float dtypes as object-free ndarrays; ``.values`` returns an ExtensionArray that
            # silently breaks downstream ``np.ascontiguousarray(_, dtype=np.float64)`` for pandas nullable columns.
            _yp = _yp.to_numpy()
        _y_pred_cols.append(np.ascontiguousarray(_yp, dtype=np.float64))
    if len(_y_pred_cols) == 1:
        _y_pred_NK = _y_pred_cols[0].reshape(-1, 1)
    else:
        _y_pred_NK = np.column_stack(_y_pred_cols)
    # Stack y_true_NK (indicator matrix)
    _y_true_cols = []
    for _c in _class_ids:
        _yt = _class_indicator_raw(y_true, _c, labels, multilabel)
        if isinstance(_yt, pl.Series):
            _yt = _yt.cast(pl.Int8).to_numpy()
        elif isinstance(_yt, (pd.Series,)):
            # ``.to_numpy()`` round-trips pandas nullable BooleanArray to a real bool ndarray; ``.values.astype(np.int8)`` on a nullable
            # boolean returns object-dtype and silently mis-casts None entries to 1 -- the bug the audit caught at metric line 189.
            _yt = _yt.to_numpy().astype(np.int8)
        else:
            _yt = np.ascontiguousarray(_yt, dtype=np.int8)
        _y_true_cols.append(_yt)
    if len(_y_true_cols) == 1:
        _y_true_NK = _y_true_cols[0].reshape(-1, 1)
    else:
        _y_true_NK = np.column_stack(_y_true_cols)
    return _y_pred_NK, _y_true_NK


def _reduce_per_class(
    ice_per_class, _class_ids, _y_true_NK, weight_by_class_npositives: bool, return_per_class: bool, sample_weight: Optional[np.ndarray] = None
) -> float | tuple[float, dict]:
    """Combine per-class ICE into the metric (optionally positive-count weighted) and return it the way the caller asked.

    With ``sample_weight`` the class weight is the summed row weight of its positives, matching the weighted per-class ICE.
    """
    total_error = 0.0
    weights_sum = 0.0
    # Reduce with per-class weights
    _ice_by_class = {}
    for _k, _cid in enumerate(_class_ids):
        _ice_val = float(ice_per_class[_k])
        _ice_by_class[_cid] = _ice_val
        if weight_by_class_npositives:
            weight = float(_y_true_NK[:, _k].sum()) if sample_weight is None else float(sample_weight[_y_true_NK[:, _k] > 0].sum())
        else:
            weight = 1
        total_error += _ice_val * weight
        weights_sum += weight
    if weights_sum > 0:
        total_error /= weights_sum
    else:
        logger.warning("compute_probabilistic_multiclass_error: sum of per-class weights is 0; returning NaN.")
        total_error = float("nan")
    if return_per_class:
        return total_error, _ice_by_class
    return total_error


def compute_probabilistic_multiclass_error(
    y_true: Union[pd.Series, pd.DataFrame, np.ndarray],
    y_score: Union[pd.Series, pd.DataFrame, np.ndarray, Sequence],
    labels: Optional[np.ndarray] = None,
    method: str = "multicrit",
    mae_weight: float = 3,
    std_weight: float = 2,
    roc_auc_weight: float = 1.5,
    pr_auc_weight: float = 0.1,
    brier_loss_weight: float = 0.8,
    min_roc_auc: float = 0.54,
    roc_auc_penalty: float = 0.00,
    coverage_weight: float = 0.0,
    use_weighted_calibration: bool = True,
    weight_by_class_npositives: bool = False,
    nbins: int = 10,
    verbose: bool = False,
    ndigits: int = 4,
    multilabel: bool = False,
    return_per_class: bool = False,
    sample_weight: Optional[np.ndarray] = None,
    **kwargs,  # scorer can pass kwargs like {'needs_proba': True, 'needs_threshold': False}
) -> float | tuple[float, dict]:
    """Given a sequence of per-class probabilities (predicted by some model), and ground truth targets,
    computes weighted sum of per-class errors.
    Supports several error estimation methods: "multicrit", "brier_score", "precision".
    If number of classes is only 2, skips class 0 as it's fully complementary to class 1.

    ``multilabel=True``: y_true is a 2D (n_samples, n_classes) indicator matrix, each column
    treated as an independent binary target. Single-label (``y_true == class_id``) comparison
    is wrong for multilabel data because a sample can carry multiple positives simultaneously.

    ``return_per_class=True``: return ``(total_error, ice_per_class)`` where ``ice_per_class``
    is a dict mapping evaluated class_id -> its ICE. The batched kernel already computes this
    (K,) vector during the full (N, K) call; exposing it lets the report avoid a per-class
    recompute on each 1-D column (bit-identical: same kernel inputs per class). Only the
    "multicrit" non-verbose fastpath populates per-class values; other methods/verbose return
    an empty dict (caller falls back to its own per-class path).

    NOT threaded across classes. Benched against a ``ThreadPoolExecutor.map``
    variant fanning each class to its own thread: ``par/seq`` ratio
    2.65-10.65x SLOWER across (N, K) shapes from (10k, 3) to (1M, 5). Reason:
    per-class work is small (each inner kernel already releases GIL, but
    Python-level fanout overhead dominates) AND the inner kernels
    (fast_brier_score_loss, fast_ice_only) already auto-dispatch to par at
    N>=100k, so threading over classes layers concurrency on top of per-
    kernel concurrency and produces oversubscription. Bench preserved at
    ``src/mlframe/metrics/_benchmarks/bench_multiclass_error_parallel.py``.
    """

    # Bad method slipped past under -O when this was an ``assert``; the elif
    # chain then returned a default value for the wrong metric definition.
    if method not in ("multicrit", "brier_score", "precision"):
        raise ValueError(f"method must be 'multicrit', 'brier_score', or 'precision'; " f"got {method!r}.")

    if isinstance(y_true, (pd.Series, pd.DataFrame)):
        y_true = y_true.to_numpy()
    if isinstance(y_score, (pd.Series, pd.DataFrame)):
        y_score = y_score.to_numpy()
    if labels is not None and hasattr(labels, "to_numpy"):
        labels = labels.to_numpy()

    probs = _probs_from_score(y_score)

    # Auto-detect multilabel from shape: a 2D y_true with width matching probs count is
    # an indicator matrix; caller can also set ``multilabel=True`` explicitly.
    # Object-dtype-of-arrays (``pl.List`` -> pandas roundtrip) presents as 1-D
    # but each cell is a per-row label vector - stack to 2-D so the shape
    # check below activates the multilabel branch correctly. Surfaced 3-way
    # fuzz c0000 / c0008 (cb / multilabel target) - without the stack, the
    # ``y_true == class_id`` fall-through raised ``truth value of array
    # ambiguous`` on the cell-array comparison.
    y_true = _unwrap_object_array_y_true(y_true)
    if not multilabel and isinstance(y_true, np.ndarray) and y_true.ndim == 2 and y_true.shape[1] == len(probs):
        multilabel = True
        logger.debug("compute_probabilistic_multiclass_error: detected multilabel y_true shape, enabling multilabel mode.")

    # Auto-derive a label map for non-0-indexed integer multiclass targets. Without it every per-class indicator is built
    # as ``y_true == column_index``, which silently mismatches when the labels are not exactly 0..K-1 (e.g. [1,2,3] or
    # [10,20,30]): column 0 compares against 0, finds nothing, and the ICE collapses to a no-skill value. Identity for
    # already-0..K-1 targets, so the common path stays bit-identical; only the shifted/non-contiguous case is corrected.
    labels = _infer_multilabel_from_labels(labels, multilabel, probs, y_true)

    _w = _nonuniform_weights(sample_weight)
    if _w is not None:
        return _weighted_multiclass_error(
            probs, y_true, labels, multilabel, _w, method=method, nbins=nbins, use_weighted_calibration=use_weighted_calibration,
            mae_weight=mae_weight, std_weight=std_weight, brier_loss_weight=brier_loss_weight, roc_auc_weight=roc_auc_weight,
            pr_auc_weight=pr_auc_weight, min_roc_auc=min_roc_auc, roc_auc_penalty=roc_auc_penalty, coverage_weight=coverage_weight,
            weight_by_class_npositives=weight_by_class_npositives, return_per_class=return_per_class,
        )

    # Batched-numba fastpath. When the hot path applies (method='multicrit'
    # AND not verbose AND probs convert to a clean (N, K) float64 stack),
    # process all K classes in one numba dispatch via
    # ``_batch_per_class_ice_kernel``. Eliminates the per-class
    # Python->numba transition overhead that dominated the K-class
    # Python loop (cProfile attributed ~60 ms / call avg, of which
    # ~30 ms was Python glue for K=3 classes). Bit-exact equivalent
    # of the legacy fast_ice_only K-loop -- verified in
    # ``src/mlframe/_benchmarks/profiling/bench_compute_multiclass_error.py``.
    if method == "multicrit" and not verbose and _every_class_bins_uniform(probs, y_true, labels, multilabel):
        _fast_result: float | tuple[float, dict[Any, Any]] | None = _try_batched_ice_fastpath(
            probs, y_true, labels, multilabel, nbins, use_weighted_calibration, mae_weight, std_weight, brier_loss_weight, roc_auc_weight, pr_auc_weight,
            min_roc_auc, roc_auc_penalty, coverage_weight, weight_by_class_npositives, return_per_class,
        )
        if _fast_result is not None:
            return _fast_result

    total_error, weights_sum, _n_last = _legacy_per_class_loop(
        probs, y_true, labels, multilabel, method, verbose, nbins, ndigits, use_weighted_calibration, mae_weight, std_weight, brier_loss_weight,
        roc_auc_weight, pr_auc_weight, min_roc_auc, roc_auc_penalty, coverage_weight, weight_by_class_npositives,
    )

    # Guard against div-by-zero when every per-class weight was 0 (e.g.
    # weight_by_class_npositives with all-negative y_true, or empty probs).
    # Previously propagated 0/0 -> NaN silently.
    if weights_sum > 0:
        total_error /= weights_sum
    else:
        logger.warning("compute_probabilistic_multiclass_error: sum of per-class weights is 0; returning NaN.")
        total_error = float("nan")

    if verbose:
        logger.info("method=%s, data size=%s mean_class_error=%s", method, f"{_n_last:_}", f"{total_error:.{ndigits}f}")

    if return_per_class:
        # Legacy/verbose/non-multicrit path does not surface the per-class
        # vector; return empty dict so the caller falls back to its own
        # per-class recompute rather than indexing a missing entry.
        return total_error, {}
    return total_error


def _try_batched_ice_fastpath(probs: Any, y_true: Any, labels: Any, multilabel: bool, nbins: int, use_weighted_calibration: bool, mae_weight: float, std_weight: float, brier_loss_weight: float, roc_auc_weight: float, pr_auc_weight: float, min_roc_auc: float, roc_auc_penalty: float, coverage_weight: float, weight_by_class_npositives: bool, return_per_class: bool) -> Any:
    """Run the batched-numba multicrit fastpath; returns the final result, or None when a shape/dtype mismatch means the caller must use the per-class loop."""
    # Build the set of class_ids to evaluate (binary case skips 0).
    _class_ids = [c for c in range(len(probs)) if not (len(probs) == 2 and c == 0 and not multilabel)]
    try:
        _y_pred_NK, _y_true_NK = _stack_class_columns(probs, y_true, labels, multilabel, _class_ids)
        # Descending per-class score order via numpy's C argsort (vectorised over K); hoisted out of the njit
        # kernel because numba's own argsort is ~3.6x slower. The AUC/PR walk is tie-order invariant, so this is
        # bit-identical.
        _desc_idx_NK = np.ascontiguousarray(np.argsort(-_y_pred_NK, axis=0).astype(np.int64))
        # Single-dispatch batched kernel
        ice_per_class = _ice_kernel_dispatch(
            _y_true_NK, _y_pred_NK, _desc_idx_NK, nbins,
            bool(use_weighted_calibration),
            float(mae_weight), float(std_weight), float(brier_loss_weight),
            float(roc_auc_weight), float(pr_auc_weight),
            float(min_roc_auc), float(roc_auc_penalty),
            float(coverage_weight),
        )
        return _reduce_per_class(ice_per_class, _class_ids, _y_true_NK, weight_by_class_npositives, return_per_class)
    except (ValueError, TypeError) as _exc:
        # Only shape/dtype mismatches fall back to the legacy per-class loop; a genuine numeric/logic bug
        # (any other exception type) must propagate rather than be silently masked. Log at WARNING so the
        # fallback is visible in prod, not buried at DEBUG.
        logger.warning(
            "_batch_per_class_ice_kernel fastpath failed (%s); falling back to per-class loop.",
            _exc,
        )
    return None



def _legacy_per_class_loop(probs: Any, y_true: Any, labels: Any, multilabel: bool, method: str, verbose: bool, nbins: int, ndigits: int, use_weighted_calibration: bool, mae_weight: float, std_weight: float, brier_loss_weight: float, roc_auc_weight: float, pr_auc_weight: float, min_roc_auc: float, roc_auc_penalty: float, coverage_weight: float, weight_by_class_npositives: bool) -> Tuple[float, Any, Optional[int]]:
    """Per-class Python loop (legacy / verbose / non-multicrit path); returns ``(total_error, weights_sum, n_rows_of_last_class)`` before normalisation."""
    total_error = 0.0
    weights_sum = 0

    for class_id in range(len(probs)):

        if len(probs) == 2 and class_id == 0 and not multilabel:
            continue

        # Get prediction and ground truth

        y_pred = probs[class_id]
        correct_class = _class_indicator_raw(y_true, class_id, labels, multilabel)

        if isinstance(correct_class, (pd.Series, np.ndarray)):
            correct_class = correct_class.astype(np.int8)
        elif isinstance(correct_class, pl.Series):
            correct_class = correct_class.cast(pl.Int8).to_numpy()

        # Compute class error. When verbose=False (the fairness fan-out
        # hot path), take the ICE-only / brier-only fastpath and skip the
        # log_loss + precision/recall/f1 + title work that
        # ``fast_calibration_report`` does for its reporting callers.
        # Bit-exact equivalent -- see ``bench_ice_only.py``.

        if method == "multicrit":
            if verbose:
                _brier_loss, _calibration_mae, _calibration_std, _calibration_coverage, _roc_auc, _pr_auc, ice, _ll, *_, metrics_string, _fig = fast_calibration_report(
                    y_true=correct_class, y_pred=y_pred, use_weights=use_weighted_calibration, nbins=nbins,
                    show_plots=False, verbose=False,
                    mae_weight=mae_weight, std_weight=std_weight, brier_loss_weight=brier_loss_weight,
                    roc_auc_weight=roc_auc_weight, pr_auc_weight=pr_auc_weight,
                    min_roc_auc=min_roc_auc, roc_auc_penalty=roc_auc_penalty,
                    coverage_weight=coverage_weight,
                )
                logger.info("\t class_id=%s, %s", class_id, metrics_string)
                class_error = ice
            else:
                class_error = fast_ice_only(
                    y_true=correct_class, y_pred=y_pred, nbins=nbins, use_weights=use_weighted_calibration,
                    mae_weight=mae_weight, std_weight=std_weight, brier_loss_weight=brier_loss_weight,
                    roc_auc_weight=roc_auc_weight, pr_auc_weight=pr_auc_weight,
                    min_roc_auc=min_roc_auc, roc_auc_penalty=roc_auc_penalty,
                    coverage_weight=coverage_weight,
                )
        elif method == "brier_score":
            # Only brier_loss is used -- skip binning/AUC/ICE entirely.
            from .core import fast_brier_score_loss  # lazy: import-cycle avoidance, see module top
            class_error = fast_brier_score_loss(y_true=correct_class, y_prob=y_pred)
            if verbose:
                logger.info("\t class_id=%s, brier_loss=%s", class_id, f"{class_error:.{ndigits}f}")
        elif method == "precision":
            from .core import fast_precision  # lazy: import-cycle avoidance, see module top
            # Reported as 1 - precision so it is an error like every other method (higher is worse) and the aggregate does not move the
            # wrong way (audit 25-F47). The value is the error of the positive predictions, not precision itself.
            class_error = 1.0 - fast_precision(y_true=correct_class, y_pred=(y_pred >= 0.5).astype(np.int8), zero_division=0)

        # Assign weights

        if weight_by_class_npositives:
            weight = correct_class.sum()
        else:
            weight = 1

        total_error += class_error * weight
        weights_sum += weight
    n_last: Optional[int] = None
    if verbose:
        n_last = len(correct_class)
    return total_error, weights_sum, n_last


def _infer_multilabel_from_labels(labels, multilabel, probs, y_true):
    """Detect multilabel input from the shape of y_true and the probabilities."""
    if (
        labels is None
        and not multilabel
        and len(probs) >= 2  # binary too: labels {1,2} with two columns must map column j -> label j (audit 25-F5)
        and isinstance(y_true, np.ndarray)
        and y_true.ndim == 1
        and y_true.dtype.kind in ("i", "u")
        # Cheap min/max pre-gate so the full O(n log n) ``np.unique`` is skipped on the common already-0..K-1 path. When
        # ``min==0 and max==K-1`` the remap branch below provably cannot fire: any sorted-unique that spans [0, K-1] either
        # has size==K (then it equals ``arange(K)`` so the ``!= arange`` test is False) or size<K (then the ``size==K`` test
        # is False). Either way no remap -- skipping ``unique`` is bit-identical. Only out-of-range integer labels need the unique scan.
        and not (y_true.size > 0 and y_true.min() == 0 and y_true.max() == len(probs) - 1)
    ):
        _uniq = np.unique(y_true)
        if _uniq.size == len(probs) and not np.array_equal(_uniq, np.arange(len(probs))):
            labels = _uniq
            logger.warning(
                "compute_probabilistic_multiclass_error: y_true carries %d non-0-indexed integer labels %r but %d proba "
                "columns; auto-mapping column j -> label sorted_unique[j]. Pass labels= explicitly to silence this.",
                _uniq.size, _uniq.tolist(), len(probs),
            )
    return labels


def _probs_from_score(y_score):
    """Convert the score input into a probability array."""
    if isinstance(y_score, Sequence):
        probs = y_score
    else:
        if len(y_score.shape) == 1:
            # ``[1 - y_score, y_score]`` directly: the prior ``vstack(...).T`` then re-sliced both columns out, allocating a
            # transposed (n, 2) copy purely to undo it. Same two 1-D views, no transposed intermediate. (The binary path skips
            # class 0 downstream, but the column is kept so ``len(probs)==2`` and the multilabel/non-binary contracts are unchanged.)
            probs = [1 - y_score, y_score]
        else:
            probs = [y_score[:, i] for i in range(y_score.shape[1])]
    return probs


def _unwrap_object_array_y_true(y_true):
    """Unwrap an object-dtype y_true holding per-row arrays into a regular array."""
    if isinstance(y_true, np.ndarray) and y_true.dtype == object and y_true.ndim == 1 and y_true.shape[0] > 0:
        _first = y_true[0]
        if hasattr(_first, "shape") or (hasattr(_first, "__len__") and not isinstance(_first, (str, bytes))):
            try:
                y_true = np.stack([np.asarray(c) for c in y_true], axis=0)
            except Exception as _e_stack:
                # Silent pass was the prior behaviour: stack failure left
                # y_true as object-of-arrays, then the multilabel auto-detect
                # branch below couldn't pick it up and the metric routed
                # through the wrong code path silently. DEBUG-log (not WARN,
                # the multilabel detection is best-effort) so the trail
                # exists for triage.
                logger.debug(
                    "compute_probabilistic_multiclass_error: y_true stack " "failed (%s); multilabel auto-detect may misroute.",
                    _e_stack,
                )
    return y_true


def _accepts_sample_weight(metric: Callable) -> bool:
    """Whether ``metric`` takes a ``sample_weight`` keyword (explicitly, or via ``**kwargs`` on a mlframe wrapper)."""
    import inspect

    target = metric if inspect.isfunction(metric) or inspect.ismethod(metric) else (cast(Any, metric).__call__ if callable(metric) else metric)
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError) as _exc:
        logger.debug("_accepts_sample_weight fell back to its default after %s", type(_exc).__name__)
        return False
    if "sample_weight" in params:
        return True
    # The wrappers forward **kwargs to an inner metric; they accept the weights when that inner metric does.
    inner = getattr(metric, "metric", None) or getattr(metric, "metric_fn", None)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return bool(has_var_kw and inner is not None and _accepts_sample_weight(inner))


class ICE:
    """Custom probabilistic prediction error metric balancing predictive power with calibration.
    Can regularly create a calibration plot.
    """

    # __init__ params are set on self dynamically via store_params_in_object(); declared here so
    # mypy can type-check the reads in is_max_optimal() / evaluate().
    metric: Callable
    higher_is_better: bool
    calibration_plot_period: int
    max_arr_size: int
    skip_largest_set: bool
    learn_sample_size: int
    subsample_skipped_sets: bool
    plot_file: Optional[str]

    def __init__(
        self,
        metric: Callable,
        higher_is_better: bool,
        calibration_plot_period: int = 0,
        max_arr_size: int = 0,
        skip_largest_set: bool = False,
        plot_file: Optional[str] = None,
        learn_sample_size: int = 50_000,
        subsample_skipped_sets: bool = True,
    ) -> None:

        # save params
        store_params_in_object(obj=self, params=get_parent_func_args(), postfix="")

        self.nruns = 0
        # Row counts this instance has been called with. CatBoost evaluates a custom eval_metric on the LEARN set as well
        # as on the eval set; the learn value is only printed (early stopping and model selection read the eval set), and
        # on a 498k-row learn set one call cost 107.8 ms. ``skip_largest_set`` identifies the learn set as the first size seen
        # (CatBoost deep-copies the metric per fit and scores the learn set before the eval sets on every iteration, so this holds
        # even when an eval set is the larger one) and, once more than one size has appeared (i.e. only when an eval set exists,
        # so a run without one keeps computing its only metric), scores it on a fixed ``learn_sample_size``-row subsample.
        # Returning the skip sentinel there instead drew a flat 1e6 train line in CatBoost's own plot and in the training-curve
        # chart; ``subsample_skipped_sets=False`` restores it.
        # ``max_arr_size`` likewise subsamples any larger set rather than returning the sentinel, which would freeze early stopping
        # when it hit the eval set.
        self._seen_sizes: set = set()
        self._learn_size: Optional[int] = None
        self._sample_idx: dict[tuple[int, int], np.ndarray] = {}
        self._sample_weights_checked: bool = False  # the weight vector is constant per fit; inspect it once

    def is_max_optimal(self):
        """CatBoost custom-metric protocol hook: whether a higher value is better."""
        return self.higher_is_better

    def __getstate__(self) -> dict:
        """Pickle state without the per-size subsample index cache, which is cheap to rebuild."""
        state = self.__dict__.copy()
        state["_sample_idx"] = {}
        return state

    def _subsample_index(self, n_rows: int, sample_n: int) -> np.ndarray:
        """Sorted fixed row subsample for a set of ``n_rows`` rows, seeded by the size so every iteration scores the same rows."""
        cache: dict[tuple[int, int], np.ndarray] = self.__dict__.setdefault("_sample_idx", {})
        key = (n_rows, sample_n)
        idx: Optional[np.ndarray] = cache.get(key)
        if idx is None:
            idx = np.sort(np.random.default_rng(n_rows).choice(n_rows, size=sample_n, replace=False))
            if n_rows < np.iinfo(np.int32).max:
                idx = idx.astype(np.int32)
            cache[key] = idx
        return idx

    def __sklearn_clone__(self):
        """Identity clone for sklearn's ``clone()`` (sklearn >= 1.3).

        ICE has no fit-state worth re-initialising on clone; sharing the
        same instance is harmless. Returning ``self`` here is necessary
        but not sufficient for the CB+ICE clone bind: ``CatBoost``'s
        ``__init__`` always deep-copies ``eval_metric`` internally, so
        the sklearn clone assertion (``new_obj.get_params()[name] is
        param``) still trips. The ``__sklearn_clone__`` patch installed
        below on ``CatBoostClassifier`` / ``CatBoostRegressor`` closes
        that gap by returning a CB instance with explicit identity-shared
        ``eval_metric`` instead of going through the parametric-check
        path.
        """
        return self

    def evaluate(self, approxes, target, weight):
        """CatBoost custom-metric protocol hook: convert raw logits to probabilities, compute the integral calibration error, and periodically log/plot the calibration report."""
        output_weight = 1  # the returned value is already a weighted aggregate; CatBoost must not re-weight it

        n_rows = len(approxes[0])
        # Sentinel for a set this metric deliberately does not score (only with ``subsample_skipped_sets=False``). It must be the
        # WORST value in the metric's own direction, never 0: 0 is the best possible ICE (lower-is-better), so a skipped EVAL set
        # used to score perfectly on every iteration and freeze early stopping at iteration 1. CatBoost rejects a non-finite
        # custom metric value, hence a large finite one.
        _skip_value = -ICE_UNCOMPUTABLE if self.higher_is_better else ICE_UNCOMPUTABLE
        approxes, target, weight, skipped = self._subsample_eval_set(approxes, target, weight, n_rows)
        if skipped:
            return _skip_value, output_weight

        metric_kwargs = self._weight_metric_kwargs(weight)

        # Convert CatBoost logits to probabilities using numba-optimized functions
        from .core import cb_logits_to_probs_binary, cb_logits_to_probs_multiclass  # lazy: import-cycle, see module top
        if len(approxes) == 1:
            # Binary classification
            probs_2d = cb_logits_to_probs_binary(approxes[0])
            probs = probs_2d  # Shape: (n_samples, 2)
            class_id = 1
            y_pred = probs_2d[:, 1]  # For plotting
        else:
            # Multiclass: stack approxes into 2D array (n_classes, n_samples)
            logits_2d = np.vstack(approxes)
            probs_2d = cb_logits_to_probs_multiclass(logits_2d)
            probs = probs_2d  # Shape: (n_samples, n_classes)
            class_id = len(approxes) - 1
            y_pred = probs_2d[:, class_id]  # For plotting

        total_error = self.metric(y_true=target, y_score=probs, **metric_kwargs)

        self.nruns += 1

        # Additional visualization of training process (for the last class_id) is possible.

        if self.calibration_plot_period and (self.calibration_plot_period > 0 and (self.nruns % self.calibration_plot_period == 0)):
            self._log_calibration_report(approxes, target, y_pred, class_id, total_error)

        return total_error, output_weight

    def _log_calibration_report(self, approxes, target, y_pred, class_id, total_error) -> None:
        """Log the calibration report for ``class_id`` and close the figure it returns."""
        y_true = (target == class_id).astype(np.int8)
        # fast_calibration_report shows/saves the plot itself (show_plots defaults True, plot_file
        # opts into a disk copy); ``fig`` here is only the resulting Figure handle. Pre-fix it was
        # silently discarded -- harmless for the show/save side effect (already done internally) but
        # the unclosed Figure object leaked memory every ``calibration_plot_period`` training
        # iterations over a long run. Always close it once logged.
        _, _, _, _, _, _, _, _, *_, metrics_string, fig = fast_calibration_report(
            y_true=y_true,
            y_pred=y_pred,
            title=f"{len(approxes[0]):_} records of class {class_id}, integral error={total_error:.4f}, nruns={self.nruns:_}\r\n",
            use_weights=True,
            verbose=False,
            plot_file=self.plot_file or "",
        )
        logger.info(metrics_string)
        if fig is not None:
            import matplotlib.pyplot as _plt
            _plt.close(fig)

    def _subsample_eval_set(self, approxes, target, weight, n_rows: int):
        """Apply the size-based subsampling policy to one eval set.

        Returns ``(approxes, target, weight, skipped)``; ``skipped`` is True when this set is deliberately left unscored
        (``subsample_skipped_sets=False``).
        """
        sample_n = 0
        if self.max_arr_size and n_rows > self.max_arr_size:
            sample_n = int(self.max_arr_size)
        elif getattr(self, "skip_largest_set", False):
            self._seen_sizes.add(n_rows)
            if getattr(self, "_learn_size", None) is None:
                self._learn_size = n_rows
            if len(self._seen_sizes) > 1 and n_rows == self._learn_size:
                sample_n = int(getattr(self, "learn_sample_size", 50_000) or 0)
                if sample_n <= 0:
                    return approxes, target, weight, True
        if sample_n:
            if not getattr(self, "subsample_skipped_sets", True):
                return approxes, target, weight, True
            if sample_n < n_rows:
                idx = self._subsample_index(n_rows, sample_n)
                approxes = [np.asarray(a)[idx] for a in approxes]
                target = np.asarray(target)[idx]
                if weight is not None:
                    weight = np.asarray(weight)[idx]
        return approxes, target, weight, False

    def _weight_metric_kwargs(self, weight) -> dict:
        """Build the ``sample_weight`` kwarg for the metric call.

        A weighted fit (fairness / inverse-frequency / recency weights) is scored with the same per-row weights, so the
        metric driving early stopping describes the sample the loss minimises. Equal weights change nothing and are
        not passed. A custom ``metric`` that takes no ``sample_weight`` is scored unweighted, said once per fit.
        """
        metric_kwargs = {}
        if weight is not None:
            w = np.asarray(weight, dtype=np.float64)
            if w.size and not np.all(w == w[0]):
                if _accepts_sample_weight(self.metric):
                    metric_kwargs["sample_weight"] = w
                elif not self._sample_weights_checked:
                    self._sample_weights_checked = True
                    logger.warning(
                        "ICE: this fit carries per-row sample weights but the metric %r takes no sample_weight, so the value "
                        "driving early stopping is unweighted.", self.metric,
                    )
        return metric_kwargs

    def get_final_error(self, error, weight):
        """CatBoost custom-metric protocol hook: the per-iteration error IS the final error (no cross-batch aggregation needed)."""
        return error


# -----------------------------------------------------------------------------
# CatBoost compat: ``__sklearn_clone__`` patch for CB+ICE eval_metric clone bug
# -----------------------------------------------------------------------------
# CatBoost's ``__init__`` deep-copies its ``eval_metric`` argument
# internally, then ``get_params(deep=False)`` returns the deep-copied
# instance. ``sklearn.base.clone()``'s parametric path verifies that
# ``new_object.get_params()[name] is param`` for every parameter -- and
# this fails for CB+ICE because ``param`` (post-clone-of-ICE) is the
# original ICE while ``new_object.get_params()['eval_metric']`` is a CB-
# internal deep copy. Identity is destroyed by CB, not by ICE.
#
# Touching ICE.__deepcopy__ to return self DID restore identity for CB's
# internal copy but BROKE pickle: sharing ICE across the pre-pickle
# ``copy.deepcopy(model)`` retains a CatBoost-internal numba JIT
# cyfunction reference (``_cpu_jit_method_wrap.<locals>.new_method``)
# that dill cannot serialize.
#
# The clean fix lives at the CB level: install ``__sklearn_clone__`` on
# ``CatBoostClassifier`` / ``CatBoostRegressor`` that reuses the same
# ``eval_metric`` instance for the cloned estimator, bypassing
# ``_clone_parametrized``'s identity check entirely. ICE retains its
# default deepcopy/pickle behaviour, so save/load is unaffected.
#
# ``custom_metric`` has the SAME identity-check failure mode for a different
# reason: CatBoost's own ``get_params()`` returns a FRESH ``list`` object for
# this param on every single call (verified empirically --
# ``m.get_params()['custom_metric'] is m.get_params()['custom_metric']`` is
# ``False`` even with zero state change between the two calls), so
# ``sklearn.base._clone_parametrized``'s per-param ``is`` check fails
# regardless of value (list vs tuple, populated vs empty) -- upstream
# CatBoost behaviour, no tracking issue filed. ``__sklearn_clone__`` bypasses
# that check entirely (it is consulted by ``sklearn.base.clone()`` BEFORE the
# broken identity-based fallback), so the same strip-then-reattach-after-
# construction trick as ``eval_metric`` fixes it: the cloned estimator gets a
# ``custom_metric`` with the right VALUES (CatBoost will still normalize it to
# its own internal representation), just never round-tripped through the
# broken per-call identity check.
_CB_CLONE_IDENTITY_UNSAFE_PARAMS = ("eval_metric", "custom_metric")


def _install_catboost_sklearn_clone_patch() -> None:
    """Monkeypatch ``__sklearn_clone__`` onto ``CatBoostClassifier``/``CatBoostRegressor`` so ``sklearn.base.clone()`` reuses the caller's ``eval_metric``/``custom_metric`` instead of tripping on CatBoost's internal deep-copy / per-call list re-normalization (see the module comment above for both failure modes)."""
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
    except ImportError as _exc:
        logger.debug("_install_catboost_sklearn_clone_patch fell back to its default after %s", type(_exc).__name__)
        return

    def _cb_sklearn_clone(self):
        """``__sklearn_clone__`` replacement: reuse the SAME eval_metric/custom_metric values to bypass CB's own internal mutation of those two params that breaks sklearn's identity-based clone check."""
        params = self.get_params(deep=False)
        init_params = getattr(self, "_init_params", {})
        unsafe_values = {}
        for name in _CB_CLONE_IDENTITY_UNSAFE_PARAMS:
            value = init_params.get(name)
            if value is None:
                value = params.get(name)
            if value is not None:
                unsafe_values[name] = value
        cls = type(self)
        # Strip the identity-unsafe params from the constructor kwargs so we can attach the
        # original values AFTER construction (CB's __init__ would otherwise deep-copy/renormalize
        # them again, right back into an identity-broken state).
        params_safe = {k: v for k, v in params.items() if k not in unsafe_values}
        new = cls(**params_safe)
        for name, value in unsafe_values.items():
            # Re-attach by direct assignment -- CB stores these in ``_init_params`` and the public param map.
            try:
                new._init_params[name] = value
            except (AttributeError, KeyError):
                pass  # this CatBoost build has no _init_params mapping for the name: the public set_params below still applies
            try:
                new.set_params(**{name: value})
            except Exception as e:  # not fatal, but a rejected set_params means the clone is not identical: say so (audit 25-F48)
                log_throttle(logger, "ice_metric.clone_set_params", logging.WARNING, "CatBoost clone could not re-attach %s=%r via set_params (%s); the clone may not match the original", name, value, e)
        return new

    for cls in (CatBoostClassifier, CatBoostRegressor):
        if not hasattr(cls, "__sklearn_clone__"):
            cls.__sklearn_clone__ = _cb_sklearn_clone


# Patch CatBoost only in processes that load it: importing catboost here cost about 3 s (it pulls IPython and xgboost) for every importer of mlframe.metrics.
from mlframe.utils.post_import_hook import run_after_import as _run_after_import

_run_after_import("catboost", _install_catboost_sklearn_clone_patch)
