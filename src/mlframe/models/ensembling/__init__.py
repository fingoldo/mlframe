"""Ensembling subpackage: probabilistic ensembling, scoring and leaderboards.

The implementation is split across themed submodules:

  - ``base`` (shared helpers, constants, numba probe, StreamingAccumulator /
    Welford, ``combine_probs``, ``rrf_ensemble``, ``build_predictive_kwargs``,
    ``compute_high_correlation_pairs``, ``batch_numaggs``,
    ``enrich_ensemble_preds_with_numaggs``, ``_stacked_corrcoef``,
    ``_per_member_mae_std``).
  - ``quality_gate`` (``compute_member_quality_gate``).
  - ``predict`` (``ensemble_probabilistic_predictions`` + streaming variant).
  - ``process_method`` (``_process_single_ensemble_method``).
  - ``score`` / ``score_gate`` / ``score_flavours`` / ``score_validate``
    (``score_ensemble`` and its gate / flavour / validation helpers).
  - ``member_metrics`` / ``per_member_tuning`` (per-member metrics and the
    auto-tune-on-first-miss kernel sweep).

This ``__init__`` keeps ``EnsembleLeaderboard``,
``_build_votenrank_leaderboard_from_results`` and ``compare_ensembles``
because they reference ``score_ensemble`` (circular if pulled into a
submodule) and they form the small remaining public-facade surface.

Re-exports below preserve every historical
``from mlframe.models.ensembling import X`` import path.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Leaf helpers, constants, classes, numba probe.
from .base import (
    SIMPLE_ENSEMBLING_METHODS,
    RANK_FUSION_METHODS,
    StreamingAccumulator,  # public facade re-export (F401 already blanket-ignored for __init__.py)
    _WelfordAccumulator,
    _stacked_corrcoef,
    _per_member_mae_std,
    _per_member_mae_std_njit,
    _HAS_NUMBA_PER_MEMBER,
    batch_numaggs,  # public facade re-export (F401 already blanket-ignored for __init__.py)
    enrich_ensemble_preds_with_numaggs,
    _rrf_aggregate_probs,
    rrf_ensemble,
    combine_probs,
    build_predictive_kwargs,
    compute_high_correlation_pairs,
)
# Siblings.
from .quality_gate import compute_member_quality_gate
from .predict import (
    ensemble_probabilistic_predictions,
    ensemble_probabilistic_predictions_streaming,
)
from .process_method import _process_single_ensemble_method
from .score import score_ensemble
from .float_aggregation import (
    combine_float_predictions,
    robust_float_ensemble,
)
from .selection import (
    BackwardEliminationResult,
    caruana_greedy_selection,
    CaruanaSelectionResult,
    greedy_backward_ensemble_elimination,
    rank_average_blend,
    stepwise_ensemble_selection,
    StepwiseSelectionResult,
)


class EnsembleLeaderboard:
    """Thin wrapper around ``votenrank.Leaderboard`` that exposes the per-flavour rank table plus a
    ``to_csv`` helper for the suite wrapper to materialise to disk. The wrapper also stores the raw
    metric table so a caller can re-rank with different methods without re-instantiating.

    REG-RRF-DROPPED: regression suites still pass through here; classification-only methods are
    discovered automatically (the source flavour names use the same internal naming convention as
    ``_process_single_ensemble_method``) and rank-fusion entries are excluded when ``is_regression``.

    Args:
        table: per-flavour metric table.
        lb: fitted ``votenrank.Leaderboard`` built from ``table``.
        is_regression: regression/classification flag.
    """

    def __init__(self, table: "pd.DataFrame", lb: Any, is_regression: bool) -> None:
        self.table = table
        self.lb = lb
        self.is_regression = bool(is_regression)

    def rank_all(self, **kwargs):
        """Delegate to the wrapped `votenrank.Leaderboard.rank_all`."""
        return self.lb.rank_all(**kwargs)

    def to_csv(self, path: str, **kwargs) -> None:
        """Write the underlying score table to `path` as UTF-8 CSV."""
        # Persist the underlying score table; the rank-method table can be re-derived from it.
        # Force utf-8 so non-ASCII metric/flavour labels survive on Windows (cp1252 default mojibakes them).
        kwargs.setdefault("encoding", "utf-8")
        self.table.to_csv(path, **kwargs)


def _flatten_leaderboard_metrics(_metrics) -> dict[str, float]:
    """Flatten one flavour's ``{split: {metric: value}}`` mapping to ``{"split.metric": value}`` over finite numeric values, never the test split."""
    _flat: dict[str, float] = {}
    for _split, _split_metrics in (_metrics or {}).items():
        if not isinstance(_split_metrics, dict):
            continue
        # Never the test split: this table is persisted under res["_leaderboard"] and named a ranking of
        # flavours, so a consumer taking its top row would be selecting on test without passing through the
        # split policy _choose_ensemble_flavour enforces.
        if str(_split).lower() == "test":
            continue
        for _k, _v in _split_metrics.items():
            if isinstance(_v, (int, float, np.floating, np.integer)) and np.isfinite(float(_v)):
                _flat[f"{_split}.{_k}"] = float(_v)
    return _flat


def _build_votenrank_leaderboard_from_results(res: dict, *, is_regression: bool) -> Optional["EnsembleLeaderboard"]:
    """Construct an EnsembleLeaderboard from a `score_ensemble` result dict.

    Per-flavour rows are the ensemble flavour name (``"arithm"``, ``"harm"``, ...); columns are
    the metric labels harvested from each result's ``metrics`` mapping (``oof.<split>.<metric>``).
    Regression mode skips RRF / votenrank-incompatible flavours -- the rank-fusion ones have no
    rank semantic for continuous y.
    """
    rows: dict[str, dict[str, float]] = {}
    for _flavour, _result in res.items():
        if _flavour.startswith("_"):
            continue
        if is_regression and _flavour.lower().startswith("rrf"):
            continue
        # Real score_ensemble values are train_and_evaluate_model tuples (entry, train_df, val_df, test_df): unwrap the entry first.
        if isinstance(_result, tuple) and _result:
            _result = _result[0]
        _metrics = getattr(_result, "metrics", None)
        if not _metrics:
            _metrics = _result.get("metrics") if isinstance(_result, dict) else None
        if not _metrics:
            continue
        _flat = _flatten_leaderboard_metrics(_metrics)
        if _flat:
            rows[_flavour] = _flat
    if not rows:
        return None
    table = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    # votenrank ranks every column DESCENDING. The columns mix directions (roc_auc next to brier_loss / ice / RMSE), and
    # the "rank methods are unbiased under a uniform flip" argument only holds for a flip applied to every column, not
    # per column: on each error column the worst flavour was rank 1. Orient every column higher-is-better (negate the
    # lower-is-better ones) for the ranking, and leave out columns whose direction the registry does not know. The
    # displayed ``table`` keeps the original values. The flip is a reflection within the column's own range
    # (max + min - x) rather than a negation: it reverses the order and keeps the spacing, and it keeps a positive
    # column positive, which rules such as the geometric mean ranking require.
    try:
        from mlframe.training.metrics_registry import metric_name_higher_is_better
        from mlframe.votenrank import Leaderboard

        oriented = {}
        for col in table.columns:
            direction = metric_name_higher_is_better(str(col).rsplit(".", 1)[-1])
            if direction is None:
                continue
            oriented[col] = table[col] if direction else (table[col].max() + table[col].min() - table[col])
        if not oriented:
            return None
        lb = Leaderboard(table=pd.DataFrame(oriented, index=table.index))
        return EnsembleLeaderboard(table=table, lb=lb, is_regression=is_regression)
    except Exception as exc:
        logger.warning("ensemble leaderboard build failed: %s", exc)
        return None


def compare_ensembles(
    ensembles: dict,
    sort_metric: str = "oof.1.integral_error",
    show_plot: bool = True,
    figsize: tuple = (15, 3),
) -> pd.DataFrame:
    """Rank the given ensemble flavours by `sort_metric` and optionally plot the comparison."""
    # Default flipped from "val.*" to "oof.*": ``val`` is already burned for early-stopping (the model's last-iter
    # snapshot was chosen because it scored best on val), so re-using val to pick a flavour is selecting twice on
    # the same surface. ``oof`` is the cross_val_predict held-out signal -- never seen at fit, never used for ES.
    # Test-set sort still WARNs via logger (the obvious test-set selection bias is preserved); val.* sort now WARNs
    # via warnings.warn(UserWarning) so the message shows up even when the logger is silenced (debugger / scripts).
    import warnings as _warnings_mod
    if isinstance(sort_metric, str) and sort_metric.startswith("test."):
        logger.warning(
            "[compare_ensembles] sort_metric='%s' uses the TEST split; this re-introduces test-set "
            "selection bias. Prefer an 'oof.*' metric for ensemble selection.",
            sort_metric,
        )
    if isinstance(sort_metric, str) and sort_metric.startswith("val."):
        _warnings_mod.warn(
            f"[compare_ensembles] sort_metric='{sort_metric}' uses the VAL split; val is already burned for early "
            f"stopping, so selecting an ensemble flavour on it double-dips the same surface. Prefer 'oof.*' "
            f"(cross_val_predict held-out signal) for ensemble flavour selection.",
            UserWarning,
            stacklevel=2,
        )
    # Shallow-inner copy: ``copy.deepcopy(ens_perf.metrics)`` materialised every nested object
    # (per-feature importance ndarrays, fairness / robustness sub-dicts) only to drop three top-level
    # keys per split right after. On a 6-flavour x 5-split suite with ``feature_importances``
    # holding (n_features,) float arrays this is 10-100 MB allocated then immediately discarded;
    # multi-target suites multiply that. Per CLAUDE.md "Frames can be 100+ GB" guidance, avoid
    # deepcopy where a one-pass dict-comprehension achieves identical "drop these keys" semantics
    # without mutating the caller's input. Only the OUTER metrics dict + per-split dicts are
    # shallow-cloned; the remaining values (scalars, small lists) are aliased -- safe because no
    # downstream code mutates them.
    _DROP_KEYS = ("feature_importances", "fairness_report", "robustness_report")
    items = []
    for ens_name, ens_perf in ensembles.items():
        perf = {k: ({kk: vv for kk, vv in v.items() if kk not in _DROP_KEYS} if v else v) for k, v in ens_perf.metrics.items()}
        ser = pd.json_normalize(perf).iloc[0, :]
        ser.name = ens_name
        items.append(ser)

    res = pd.DataFrame(items)
    if sort_metric in res:
        res = res.sort_values(sort_metric)

        if show_plot:
            if "test." in sort_metric:
                val_metric = sort_metric.replace("test.", "val.")
                if val_metric in res:
                    blank_metric = sort_metric.replace("test.", "")
                    ax = res.set_index(val_metric).sort_index()[sort_metric].plot(title=f"Ensembles {blank_metric}, val vs test", figsize=figsize)
                    ax.set_ylabel(sort_metric)
    return res
