"""Suite wiring for the error-analysis + drift diagnostic charts.

The chart builders in ``charts.error_analysis`` / ``charts.drift`` are task-agnostic and take explicit data; this module is
the glue that the training suite calls from its per-split / per-target hot path. It selects the right builders for the
data on hand, renders them through the active backend(s), and records every rendered grid in a ``charts`` accounting
dict (``{"saved": [...], "failed": [...]}``) so a run can assert chart presence while keeping the no-crash contract.

RAM safety is the governing constraint: the suite runs on 100GB+ frames. Every entry point pulls column views (never a
whole-frame copy), and the feature-frame-consuming builders (weak-segment tree, error-bias tagging, worst-K) are fed a
bounded row subsample that preserves the largest-error rows so the weak region is never sampled away. The drift /
adversarial builders already cap their own work (per-feature O(n) histograms, 200k/side adversarial fit).

cProfile (n=1.5M, matplotlib backend): split-error path ~2.9s render + ~2.7s weak-segment (tree fit already capped at
50k by the builder); drift path's compute floors live in the builders (adversarial 200k/side LightGBM fit is the lever,
PSI/residual are O(n) bincount/histogram). The bulk of a cold-process drift profile is the one-time import of
``training.evaluation`` (pulled by ``metric_over_time`` -> ``compute_ml_perf_by_time``), which is already loaded inside a
real suite run -- no actionable speedup in this wiring layer; the orchestration itself is O(builders).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Row cap for the feature-frame-consuming error-analysis builders. ``_resolve_feature_matrix`` densifies the pulled
# columns into one float64 matrix, so an unbounded frame would materialise a full dense copy; the tree only needs
# enough rows to RANK split features and the error-bias quantiles converge well below this. Worst-error rows are
# preserved in the subsample so the localisation verdict is unchanged.
DIAG_ROW_CAP: int = 100_000
# Hard ceiling on feature columns handed to the dense-matrix builders; a several-hundred-column frame at the row cap is
# still bounded, but a pathological thousands-of-columns engineered frame would blow the dense matrix up.
DIAG_MAX_FEATURES: int = 200


def _record_skipped(charts: Optional[dict], name: str, reason: str) -> None:
    """Record in ``charts["skipped"]`` (name -> reason) a diagnostic that was enabled but deliberately not rendered.

    Without it a budget-capped or out-of-scope diagnostic appeared in neither ``saved`` nor ``failed``, so a consumer
    reading ``charts`` could not tell a shortened report from a complete one, or from a knob that was simply off.

    Every writer of ``charts["skipped"]`` goes through here, so the key has one shape. It used to have two: the panel
    grid appended names to a LIST while the diagnostics assigned name -> reason into a DICT, and whichever wrote second
    raised ``TypeError: list indices must be integers or slices, not str`` -- which ended a production suite run after
    2 h 33 min, at the report of one of its last models.
    """
    if not isinstance(charts, dict):
        return
    charts.setdefault("skipped", {})[name] = reason


def _record(charts: Optional[dict], name: str, ok: bool) -> None:
    """Append ``name`` to ``charts["saved"]`` or ``charts["failed"]`` depending on ``ok``; no-op when ``charts`` isn't a dict (diagnostics run with tracking disabled)."""
    if not isinstance(charts, dict):
        return
    bucket = charts.setdefault("saved" if ok else "failed", [])
    bucket.append(name)


def _save_spec(spec, plot_outputs: str, base_path: str) -> bool:
    """Render + save a FigureSpec via the DSL backends. Returns True on success, False (logged) on any failure."""
    try:
        from mlframe.reporting.output import parse_plot_output_dsl
        from mlframe.reporting.renderers import render_and_save

        render_and_save(spec, parse_plot_output_dsl(plot_outputs), base_path)
        return True
    except Exception:
        logger.exception("diagnostics_dispatch: rendering %s failed; continuing.", base_path)
        return False


def _png_path(base: str) -> str:
    """``base`` resolved to its .png destination under the active per-format layout."""
    from mlframe.reporting.renderers.save import resolve_output_path

    return resolve_output_path(base, "matplotlib", "png")


def _matplotlib_base(base: str) -> str:
    """``base`` under the active layout WITHOUT an extension, so the shap savers pick the formats the DSL asks for."""
    return os.path.splitext(_png_path(base))[0]


def _wants_matplotlib(plot_outputs: Optional[str]) -> bool:
    """True when the plot-output DSL has a matplotlib clause (the shap panels are matplotlib-native; plotly-only runs skip them)."""
    from mlframe.reporting.output import parse_plot_output_dsl

    try:
        spec = parse_plot_output_dsl(plot_outputs or "")
    except ValueError as exc:
        logger.warning("plot_outputs %r is not a valid plot-output DSL (%s); matplotlib shap panels are skipped", plot_outputs, exc)
        return False
    return any(str(backend).lower() == "matplotlib" for backend, _ in spec.backends)


def _save_figure(fig, plot_outputs: str, base_path: str) -> Optional[bool]:
    """Save a raw matplotlib Figure (builders that emit a Figure, not a FigureSpec) to ``base_path.png`` when png is requested.

    Mirrors the matplotlib renderer's on-disk name so ``build_combined_html_report`` can stitch it.

    Tri-state on purpose: ``True`` saved, ``False`` genuinely FAILED to save, ``None`` png was never requested
    so there was nothing to do. It used to return ``False`` for that last case, and callers fed the result
    straight into ``_record``, so a ``plotly[html]``-only run reported these charts as FAILED -- an alarming
    and wrong signal for a backend that simply does not write PNGs.
    """
    # ``plt.close`` MUST run on every exit (early non-png return, savefig failure, success); otherwise a builder that
    # hands us a Figure on a non-png run -- or whose savefig raises -- leaks it into matplotlib's global registry,
    # which grows unbounded across the per-split/per-target hot path. Hence the close lives in ``finally``.
    deferred = False
    try:
        if "png" not in (plot_outputs or "").lower():
            return None  # not requested, not a failure
        try:
            # Through ``resolve_output_path``, not ``base_path + ".png"``: these builders emit a raw Figure and
            # wrote straight to the flat name, so with the per-format subfolder layout on they landed BESIDE the
            # png/ and html/ directories every render_and_save chart went into -- visible in a production output
            # dir as a handful of loose decile_table / fiplot / shap / report files.
            from mlframe.reporting.async_render_hooks import active_render_queue, submit_figure_save
            from mlframe.reporting.renderers.save import resolve_output_path

            _path = resolve_output_path(base_path, "matplotlib", "png")
            _queue = active_render_queue()
            # Recorded as saved at submit (audit 26-F26, documented choice): the worker owns the figure from here, and a later worker failure is
            # counted in the queue summary, not reconciled into charts['failed'] as combined_html does. Reconciling needs a worker-to-dict update.
            if _queue is not None and submit_figure_save(_queue, fig, _path):
                deferred = True  # the worker owns the figure now and closes it after saving
                return True
            fig.savefig(ensure_parent_dir(_path), bbox_inches="tight")
            return True
        except Exception:
            logger.exception("diagnostics_dispatch: saving figure %s failed; continuing.", base_path)
            return False
    finally:
        if not deferred:
            try:
                import matplotlib.pyplot as plt

                plt.close(fig)
            except Exception as e:  # nosec B110 - optional dependency import guard
                logger.debug("matplotlib figure close-on-error failed: %s", e)


def _column_names(frame: Any) -> Optional[List[str]]:
    """Stringified column names of ``frame`` (pandas/polars), or None if it has no ``.columns`` attribute."""
    cols = getattr(frame, "columns", None)
    if cols is None:
        return None
    return [str(c) for c in list(cols)]


def _row_count(frame: Any) -> int:
    """Row count of ``frame``, format-agnostic: prefers ``.shape[0]``, falls back to ``len()``, else 0."""
    shape = getattr(frame, "shape", None)
    if shape is not None:
        return int(shape[0])
    try:
        return len(frame)
    except TypeError as _exc:
        logger.debug("_row_count fell back to its default after %s", type(_exc).__name__)
        return 0


def _subset_rows(frame: Any, idx: np.ndarray) -> Any:
    """Return a row view of ``frame`` at integer positions ``idx`` (pandas .iloc / polars [idx] / ndarray fancy index)."""
    if frame is None:
        return None
    if hasattr(frame, "iloc"):
        return frame.iloc[idx]
    try:
        return frame[idx]
    except Exception as exc:
        logger.debug("diagnostics_dispatch: fancy-index row subset failed, falling back to np.asarray: %s", exc)
        return np.asarray(frame)[idx]


def _select_feature_columns(frame: Any, feature_names: Optional[Sequence[str]], cap: int):
    """Cap the feature set to ``cap`` columns (column views, no copy). Returns ``(frame_or_view, names)``."""
    names = list(feature_names) if feature_names is not None else _column_names(frame)
    if names is None:
        return frame, None
    if len(names) <= cap:
        return frame, names
    keep = names[:cap]
    # Probe the CAPABILITY (can this object select a list of columns?), not a pandas-only attribute. The
    # previous ``hasattr(frame, "loc")`` gate is False for polars -- which has neither ``.loc`` nor ``.iloc``
    # -- so the cap silently no-opped on every polars frame and the dense-matrix builders downstream
    # received ALL columns, exactly the "thousands-of-columns engineered frame blows the matrix up" case
    # this cap exists to prevent. ndarray is excluded because ``arr[list]`` selects ROWS there, not columns.
    if not isinstance(frame, np.ndarray) and hasattr(frame, "columns"):
        try:
            return frame[keep], keep
        except Exception as exc:
            logger.debug("diagnostics_dispatch: feature-column cap subset failed, keeping full frame: %s", exc)
            return frame, names
    return frame, names


def _bounded_sample_idx(n: int, loss: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices of a <=DIAG_ROW_CAP subsample preserving the largest-|loss| rows (so the weak region survives)."""
    if n <= DIAG_ROW_CAP:
        return np.arange(n, dtype=np.int64)
    from mlframe.reporting.charts import subsample_preserving_extremes

    return subsample_preserving_extremes(
        loss, sample_size=DIAG_ROW_CAP, extreme_values=loss,
        k_extremes=min(DIAG_ROW_CAP // 10, n), rng=seed,
    )


def _prepared_error_inputs(
    df: Any, yt: np.ndarray, yp: np.ndarray, task: str, seed: int, n: int, feature_names: Optional[Sequence[str]],
    cache_key_arrays: Optional[Tuple[Any, Any]] = None,
):
    """``(loss, sample_idx, sub_df, names, dense)`` for the error diagnostics, computed once per (frame, target, seed).

    Both entry points draw the same bounded worst-error-preserving sample from the same per-row error, cap
    the same columns and gather the same rows. ``dense`` is a :class:`DenseFeatureMatrix` over the sub-frame:
    returning the SAME holder to both is what lets the second builder reuse the first one's densify, without a
    global cache keyed on the frame's identity (20-F15).
    """
    from ._diagnostics_prep import shared_error_prep

    def _build():
        """The preparation itself, run only on a cache miss."""
        from mlframe.reporting.charts.shared import per_row_error as _per_row_error
        from mlframe.reporting.charts.error_analysis import DenseFeatureMatrix

        loss = _per_row_error(yt, yp, task=task)
        # Non-finite-error rows score 0 (not -inf): the sampler ranks by |value|, so -inf would become the LARGEST extreme (audit 38-F1).
        loss_finite = np.where(np.isfinite(loss), loss, 0.0)
        sample_idx = _bounded_sample_idx(n, loss_finite, seed=seed)
        # Cap COLUMNS first, then subset rows. Doing it the other way materialised DIAG_ROW_CAP rows x ALL
        # columns before throwing most of them away -- on a 5,000-row cap against a 500-column frame that is
        # a ~25x wider intermediate than the diagnostic ever reads. Column selection is a view/projection,
        # so narrowing first makes the row gather proportional to what is actually used.
        _capped_df, names = _select_feature_columns(df, feature_names, DIAG_MAX_FEATURES)
        _sub = _subset_rows(_capped_df, sample_idx)
        return loss, sample_idx, _sub, names, DenseFeatureMatrix(_sub, names)

    # Key on the arrays the CALLER passed in, not on the sliced views built here: ``np.asarray(...).ravel()[:n]``
    # produces a new object on every call, so an id()-keyed entry could never be hit and the second diagnostic paid
    # the full densify again - the saving this cache documents was never realised.
    _key_yt, _key_yp = cache_key_arrays if cache_key_arrays is not None else (yt, yp)
    return shared_error_prep(df, _key_yt, _key_yp, task, seed, _build, extra=int(n))


def _timestamps_for_diagnostics(timestamps, n, sample_idx):
    """Return the timestamps aligned to the diagnostic rows: the first ``n`` when the frame is small enough to use in full, else the rows at ``sample_idx``."""
    if timestamps is None:
        return None
    if n <= DIAG_ROW_CAP:
        return list(timestamps[:n])
    # Index by the same sample_idx as the subsampled yt/yp/sub_df, so worst-K rows keep their temporal context on large frames.
    return list(np.asarray(timestamps)[sample_idx])


def _render_split_error_diagnostics(
    *,
    df: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
    feature_names: Optional[Sequence[str]] = None,
    feature_importances: Optional[Sequence[float]] = None,
    subgroups: Optional[Dict[str, np.ndarray]] = None,
    timestamps: Optional[np.ndarray] = None,
    worst_k: int = 20,
    seed: int = 0,
) -> Dict[str, Any]:
    """Render the per-split error-analysis diagnostics (weak segments, error bias, worst-K) and account each grid.

    Default-ON when ``df`` + ``plot_outputs`` + ``base_path`` are present. ``task`` is ``"regression"`` or
    ``"classification"``. Returns ``{"worst_k_indices": ndarray, "worst_k_table": DataFrame|None}`` so the caller can
    surface the worst-K table in its metrics dict and (where the scatter supports it) highlight those points.

    Large-n: the feature-frame-consuming builders are fed a bounded, worst-error-preserving row subsample; worst-K is
    computed on the bounded subsample (``sub_df`` / ``yt[sample_idx]``) for n above DIAG_ROW_CAP, so the highlight indices are
    positions in that subsample. The subsample keeps the top-loss rows, so the worst-K set is the same in practice (26-F25).
    """
    out: Dict[str, Any] = {"worst_k_indices": np.empty(0, dtype=np.int64), "worst_k_table": None}
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if df is None or not plot_outputs or not base_path:
        return out

    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    n = min(len(yt), len(yp), _row_count(df))
    if n == 0:
        return out
    yt, yp = yt[:n], yp[:n]

    from mlframe.reporting.charts.error_analysis import (
        error_bias_per_feature,
        segments_bar,
        weak_segment_heatmap,
        worst_k_table,
    )

    # Shared with the slice-finder diagnostic, which a report runs on the same frame, targets and seed
    # immediately afterwards and which prepared all of this a second time -- including the densify inside
    # its builder, 0.29 s on 100k x 200 all-numeric and 2.55 s with twenty object columns.
    try:
        loss, sample_idx, sub_df, names, dense = _prepared_error_inputs(df, yt, yp, task, seed, n, feature_names, cache_key_arrays=(y_true, y_pred))
    except Exception:
        logger.exception("diagnostics_dispatch: error-diagnostic input preparation failed; continuing.")
        _record(charts, "weak_segments", False)
        return out
    ts_arg = _timestamps_for_diagnostics(timestamps, n, sample_idx)
    try:
        wk = worst_k_table(
            _select_feature_columns(df, feature_names, DIAG_MAX_FEATURES)[0] if n <= DIAG_ROW_CAP else sub_df,
            yt if n <= DIAG_ROW_CAP else yt[sample_idx],
            yp if n <= DIAG_ROW_CAP else yp[sample_idx],
            task=task, k=worst_k, feature_names=names, feature_importances=feature_importances,
            timestamps=ts_arg,
        )
        out["worst_k_table"] = wk.table
        # Map subsample-local indices back to original positions when subsampled.
        out["worst_k_indices"] = (wk.indices if n <= DIAG_ROW_CAP else sample_idx[wk.indices]).astype(np.int64)
        # Record the SUCCESS side too. Every other call site here records both outcomes; this one recorded
        # only failure, so worst_k_table could never appear as saved and a run asserting chart presence saw
        # a permanently absent diagnostic that had in fact been produced.
        _record(charts, "worst_k_table", True)
    except Exception:
        logger.exception("diagnostics_dispatch: worst_k_table failed; continuing.")
        _record(charts, "worst_k_table", False)

    yt_s = yt if n <= DIAG_ROW_CAP else yt[sample_idx]
    yp_s = yp if n <= DIAG_ROW_CAP else yp[sample_idx]

    try:
        res = weak_segment_heatmap(sub_df, yt_s, yp_s, task=task, feature_names=names, seed=seed, feature_matrix=dense)
        ok = _save_spec(res.figure, plot_outputs, base_path + "_weak_segments")
        _record(charts, "weak_segments", ok)
        if ok:
            _record_path(charts, base_path + "_weak_segments")
    except Exception:
        logger.exception("diagnostics_dispatch: weak_segment_heatmap failed; continuing.")
        _record(charts, "weak_segments", False)

    try:
        eb_res = error_bias_per_feature(sub_df, yt_s, yp_s, feature_names=names)
        ok = _save_spec(eb_res.figure, plot_outputs, base_path + "_error_bias")
        _record(charts, "error_bias", ok)
        if ok:
            _record_path(charts, base_path + "_error_bias")
    except Exception:
        logger.exception("diagnostics_dispatch: error_bias_per_feature failed; continuing.")
        _record(charts, "error_bias", False)

    # Per-subgroup metric bars: only when the caller supplies subgroup masks (fairness frame). Built from a small
    # per-group error table so a 100GB frame never densifies here.
    if subgroups:
        try:
            import pandas as pd

            rows = []
            for name, mask in subgroups.items():
                m = np.asarray(mask).ravel()[:n].astype(bool)
                if not m.any():
                    continue
                rows.append({"group": str(name), "metric": float(np.nanmean(loss[m])), "count": int(m.sum())})
            if rows:
                global_metric = float(np.nanmean(loss))
                spec = segments_bar(
                    pd.DataFrame(rows), group_col="group", metric_col="metric",
                    global_value=global_metric, metric_name=("|resid|" if task == "regression" else "loss"),
                    higher_is_worse=True,
                )
                ok = _save_spec(spec, plot_outputs, base_path + "_segments")
                _record(charts, "segments", ok)
                if ok:
                    _record_path(charts, base_path + "_segments")
        except Exception:
            logger.exception("diagnostics_dispatch: segments_bar failed; continuing.")
            _record(charts, "segments", False)

    return out


def render_split_error_diagnostics(**kwargs: Any) -> Dict[str, Any]:
    """Render the per-split error diagnostics; accepts the same keyword arguments as ``_render_split_error_diagnostics``.

    The memoised error prep holds the sub-frame and its densified matrix, so it is released when the call returns, whether it rendered or returned early.
    """
    from ._diagnostics_prep import clear_shared_error_prep

    try:
        return _render_split_error_diagnostics(**kwargs)
    finally:
        clear_shared_error_prep()


def _render_psi_panel(test_frame: Any, timestamps: Any, non_calendar: Optional[List[Any]], calendar: list, plot_outputs: str, base_path: str, charts: Any) -> None:
    """PSI heatmap of the test split against the timestamp buckets, with the calendar features noted when excluded."""
    ts = np.asarray(timestamps)
    try:
        spec = _psi_heatmap_cached(test_frame, ts, non_calendar)
        if calendar:
            spec = _with_caption_note(spec, f"Excluded {len(calendar)} calendar feature(s) derived from the timestamp (they differ between time buckets by construction): {', '.join(calendar)}.")
        ok = _save_spec(spec, plot_outputs, base_path + "_psi")
        _record(charts, "psi_heatmap", ok)
        if ok:
            _record_path(charts, base_path + "_psi")
    except Exception:
        logger.exception("diagnostics_dispatch: psi_heatmap failed; continuing.")
        _record(charts, "psi_heatmap", False)


def _render_regression_drift_panels(yt: np.ndarray, yp: np.ndarray, ts: np.ndarray, cusum_drift: bool, plot_outputs: str, base_path: str, charts: Any) -> None:
    """Residual-over-time panel and, when enabled, the CUSUM change-point panel for a regression target."""
    from mlframe.reporting.charts.drift import residual_vs_time

    try:
        spec = residual_vs_time(yt, yp, ts)
        ok = _save_spec(spec, plot_outputs, base_path + "_residual_vs_time")
        _record(charts, "residual_vs_time", ok)
        if ok:
            _record_path(charts, base_path + "_residual_vs_time")
    except Exception:
        logger.exception("diagnostics_dispatch: residual_vs_time failed; continuing.")
        _record(charts, "residual_vs_time", False)
    # CUSUM change-point catches a SUSTAINED residual mean shift that per-bucket residual_vs_time misses.
    if cusum_drift:
        try:
            from mlframe.reporting.charts.drift import cusum_residual_drift

            spec = cusum_residual_drift(yt, yp, ts)
            ok = _save_spec(spec, plot_outputs, base_path + "_cusum_drift")
            _record(charts, "cusum_drift", ok)
            if ok:
                _record_path(charts, base_path + "_cusum_drift")
        except Exception:
            logger.exception("diagnostics_dispatch: cusum_drift failed; continuing.")
            _record(charts, "cusum_drift", False)


def _render_metric_over_time_panel(yt: np.ndarray, yp: np.ndarray, ts: np.ndarray, metric: str, plot_outputs: str, base_path: str, charts: Any) -> None:
    """Metric-over-time panel, with the trend direction taken from the canonical metric-direction table."""
    from mlframe.reporting.charts.drift import metric_over_time

    try:
        # Direction from the canonical metric-direction table, not a 2-item
        # allowlist that mislabeled rmse/mae/mape/log_loss/ice/ece/pinball as
        # higher-is-better and inverted the "over time" trend annotation.
        from mlframe.training.metrics_registry import metric_name_higher_is_better
        _dir = metric_name_higher_is_better(metric)
        if _dir is None:
            # Defaulting an UNKNOWN metric to higher-is-better silently inverts this panel's trend
            # annotation for every custom error metric, which is the common case for a custom name.
            # Warn and pick the safer default: most bespoke metric names in this codebase are losses.
            logger.warning(
                "metric_over_time: optimisation direction for metric=%r is unknown; assuming "
                "lower-is-better. Register it via mlframe.training.metrics_registry.register_metric "
                "to silence this and get the trend annotation right.", metric,
            )
        higher_is_better = False if _dir is None else _dir
        spec = metric_over_time(yt, yp, ts, metric=metric, higher_is_better=higher_is_better)
        ok = _save_spec(spec, plot_outputs, base_path + "_metric_over_time")
        _record(charts, "metric_over_time", ok)
        if ok:
            _record_path(charts, base_path + "_metric_over_time")
    except Exception:
        logger.exception("diagnostics_dispatch: metric_over_time failed; continuing.")
        _record(charts, "metric_over_time", False)


def render_target_drift_diagnostics(
    *,
    train_frame: Any,
    test_frame: Any,
    val_frame: Any = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
    timestamps: Optional[np.ndarray] = None,
    task: str = "regression",
    plot_outputs: str = "",
    base_path: str = "",
    metrics_dict: Optional[dict] = None,
    feature_names: Optional[Sequence[str]] = None,
    metric: str = "roc_auc",
    seed: int = 0,
    calibration_drift: bool = True,
    target_acf: bool = True,
    cusum_drift: bool = True,
    adversarial_validation: bool = True,
) -> None:
    """Render the per-target temporal-drift + adversarial-validation diagnostics, each accounted.

    ``psi_heatmap`` + ``residual_vs_time`` + ``metric_over_time`` fire when ``timestamps`` cover the split (same gate as
    the temporal target audit); ``adversarial_validation`` fires when train + test (or train + val) feature frames are
    available AND ``adversarial_validation`` is True. When timestamps cover the split, ``calibration_drift``
    (classification) + ``target_acf`` also emit default-on (both cheap: O(n) warmed njit / FFT-capped). All builders
    cap their own compute, so 100GB frames stay safe (column-view histograms, 200k/side fit) -- EXCEPT
    ``adversarial_validation``, whose own LightGBM classifier fit cost scales with column count, not just row count
    (unbounded by any cap here); set the flag False for very wide frames where that cost dominates.
    """
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if not plot_outputs or not base_path:
        return

    has_time = timestamps is not None and length_of(timestamps) > 0

    # Calendar encodings of the timestamp (day/weekday/hour sin-cos, ...) differ between time buckets and between an
    # earlier and a later split BY CONSTRUCTION; left in, they dominate both the PSI heatmap and the adversarial ranking.
    _calendar: list = []
    if has_time and test_frame is not None:
        try:
            from mlframe.reporting.charts import calendar_feature_names

            _calendar = calendar_feature_names(test_frame, np.asarray(timestamps)[: _row_count(test_frame)], feature_names)
        except Exception:
            logger.debug("calendar-feature detection failed; drift charts keep every feature.", exc_info=True)
    _all_names: Optional[List[Any]] = list(feature_names) if feature_names is not None else None
    if _calendar:
        if _all_names is None:
            from mlframe.reporting.charts import frame_columns as _frame_columns

            _all_names = [str(n) for n in _frame_columns(test_frame, None)[1]]
        _non_calendar: Optional[List[Any]] = [n for n in _all_names if str(n) not in set(_calendar)]
        logger.info("drift charts: excluding %d calendar feature(s) derived from the timestamp: %s", len(_calendar), ", ".join(_calendar))
    else:
        _non_calendar = _all_names

    if has_time and test_frame is not None:
        _render_psi_panel(test_frame, timestamps, _non_calendar, _calendar, plot_outputs, base_path, charts)

    if has_time and y_true is not None and y_pred is not None:
        ts = np.asarray(timestamps)
        yt = np.asarray(y_true).ravel()
        yp = np.asarray(y_pred).ravel()
        m = min(len(yt), len(yp), len(ts))
        if m > 0:
            if task == "regression":
                _render_regression_drift_panels(yt[:m], yp[:m], ts[:m], cusum_drift, plot_outputs, base_path, charts)
            _render_metric_over_time_panel(yt[:m], yp[:m], ts[:m], metric, plot_outputs, base_path, charts)

            # Calibration drift over time -- classification only (y_pred is the positive-class probability here).
            if calibration_drift and task != "regression":
                render_calibration_drift_diagnostic(
                    y_true=yt[:m], y_score=yp[:m], timestamps=ts[:m],
                    plot_outputs=plot_outputs, base_path=base_path, metrics_dict=metrics_dict,
                )
            # Target serial-dependence ACF/PACF on the time-ordered target.
            if target_acf:
                render_target_acf_diagnostic(
                    y_true=yt[:m], timestamps=ts[:m],
                    plot_outputs=plot_outputs, base_path=base_path, metrics_dict=metrics_dict,
                )

    if adversarial_validation and train_frame is not None and (test_frame is not None or val_frame is not None):
        _render_adversarial_panel(train_frame=train_frame, test_frame=test_frame, val_frame=val_frame, non_calendar=_non_calendar,
                                  calendar=_calendar, plot_outputs=plot_outputs, base_path=base_path, charts=charts, seed=seed)


from ._diagnostics_adversarial import (  # noqa: F401  (re-exported; tests clear the cache through this module)
    _ADVERSARIAL_CACHE,
    _adversarial_cache_key,
    _render_adversarial_panel,
)

_PSI_CACHE: dict = {}
_PSI_CACHE_LOCK = threading.Lock()  # concurrent suites share it; the evict-then-insert must not interleave


def _psi_cache_key(test_frame: Any, timestamps: Any, names: Any) -> Optional[tuple]:
    """Content key for a PSI heatmap: the frame's signature, the timestamp axis and the feature set.

    The timestamps enter via length plus their endpoints rather than a full hash: the axis that reaches this builder
    is a split's own ordered timestamp column, so two calls sharing a frame signature and those three numbers are
    reading the same rows.
    """
    try:
        from mlframe.training import compute_signature
        from mlframe.training.shared import CONTENT_KEY_LEN

        ts = np.asarray(timestamps)
        ts_key = (int(ts.size), str(ts[0]), str(ts[-1])) if ts.size else (0,)
        return (
            compute_signature(test_frame)[:CONTENT_KEY_LEN],
            ts_key,
            tuple(str(n) for n in names) if names is not None else None,
        )
    except Exception as exc:  # an unhashable frame only means "do not cache": the heatmap is recomputed, never wrong
        # fallback: an unhashable frame only skips the memo; the heatmap is recomputed
        logger.debug("PSI cache key unavailable (%s); computing the heatmap uncached", exc)
        return None


def _psi_heatmap_cached(test_frame: Any, ts: np.ndarray, names: Any) -> Any:
    """``psi_heatmap`` memoised on (frame signature, timestamp axis, feature set).

    Quantile PSI reads only the feature frame and the timestamps, never the target, so every target of a run
    recomputed an identical matrix -- 14 of them in one production log, over a feature frame the suite's own
    PipelineCache reported as a single cached entry. Same content key and eviction as the adversarial cache.
    """
    # Imported per call, not at module import: the builder's real home is the patch point tests reach for.
    from mlframe.reporting.charts.drift import psi_heatmap

    key = _psi_cache_key(test_frame, ts, names)
    # The lock guards the cache only; the heatmap is built outside it so targets do not queue behind one another's build (audit 26-F22).
    if key is not None:
        with _PSI_CACHE_LOCK:
            spec = _PSI_CACHE.get(key)
        if spec is not None:
            return spec
    spec = psi_heatmap(test_frame, ts[: _row_count(test_frame)], feature_names=names)
    if key is not None:
        with _PSI_CACHE_LOCK:
            while len(_PSI_CACHE) >= 8:
                # evict-ok: memo; a miss recomputes the value
                _PSI_CACHE.pop(next(iter(_PSI_CACHE)))
            _PSI_CACHE[key] = spec
    return spec


def _with_caption_note(spec: Any, note: str) -> Any:
    """Return ``spec`` with ``note`` appended to its caption (FigureSpec is a frozen dataclass)."""
    import dataclasses

    try:
        cap = getattr(spec, "caption", "") or ""
        return dataclasses.replace(spec, caption=(cap + " " + note).strip())
    except Exception as exc:
        logger.debug("could not append a caption note to %s (%s: %s); the chart keeps its caption.", type(spec).__name__, type(exc).__name__, exc)
        return spec


def _record_path(charts: Optional[dict], path: str) -> None:
    """Append a rendered-artifact base path to the charts accounting so the combined report can stitch it."""
    if isinstance(charts, dict) and path:
        charts.setdefault("paths", []).append(path)


from ._diagnostics_pdp import (  # noqa: F401  (re-exported)
    _interaction_cost_within_budget,
    render_interaction_strength_diagnostic,
    render_pdp_2d_diagnostic,
    render_pdp_ice_diagnostic,
)


def render_slice_finder_diagnostic(
    *,
    df: Any,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str,
    feature_names: Optional[Sequence[str]],
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
    seed: int = 0,
) -> bool:
    """Multi-dim weak-slice search on the precomputed per-row error. Default-ON (no model calls).

    Feeds a bounded, worst-error-preserving row subsample + capped feature set (column views) so a 100GB frame
    never densifies. Surfaces the worst-slice table in ``metrics_dict["weak_slices"]`` alongside the bar figure.
    """
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if df is None or not plot_outputs or not base_path:
        return False
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    n = min(len(yt), len(yp), _row_count(df))
    if n == 0:
        return False
    yt, yp = yt[:n], yp[:n]

    from mlframe.reporting.charts.slice_finder import find_weak_slices

    # Same prepared inputs the split-error diagnostic used, reused rather than rebuilt -- see
    # ``_prepared_error_inputs``.
    try:
        _, idx, sub_df, names, dense = _prepared_error_inputs(df, yt, yp, task, seed, n, feature_names, cache_key_arrays=(y_true, y_pred))
        res = find_weak_slices(
            sub_df, yt[idx], yp[idx], task=task, feature_names=names, seed=seed, feature_matrix=dense,
        )
        ok = _save_spec(res.figure, plot_outputs, base_path + "_weak_slices")
        _record(charts, "weak_slices", ok)
        if ok:
            _record_path(charts, base_path + "_weak_slices")
        if isinstance(metrics_dict, dict):
            metrics_dict["weak_slices"] = res.table
        return ok
    except Exception:
        logger.exception("diagnostics_dispatch: slice_finder failed; continuing.")
        _record(charts, "weak_slices", False)
        return False


def render_decision_curve_diagnostic(
    *,
    y_true: np.ndarray,
    y_score: np.ndarray,
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
    model_label: str = "model",
) -> bool:
    """Binary decision-curve (net-benefit) analysis. Default-ON for binary targets; needs only y_true + score."""
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if not plot_outputs or not base_path:
        return False
    yt = np.asarray(y_true).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    m = min(len(yt), len(ys))
    if m == 0:
        return False
    try:
        from mlframe.reporting.charts.decision_curve import build_decision_curve_spec

        res = build_decision_curve_spec(yt[:m], ys[:m], model_label=model_label)
        ok = _save_spec(res.figure, plot_outputs, base_path + "_decision_curve")
        _record(charts, "decision_curve", ok)
        if ok:
            _record_path(charts, base_path + "_decision_curve")
        if isinstance(metrics_dict, dict):
            metrics_dict["decision_curve_useful"] = bool(getattr(res, "useful", False))
        return ok
    except Exception:
        logger.exception("diagnostics_dispatch: decision_curve failed; continuing.")
        _record(charts, "decision_curve", False)
        return False


def render_calibration_drift_diagnostic(
    *,
    y_true: np.ndarray,
    y_score: np.ndarray,
    timestamps: np.ndarray,
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
    n_windows: int = 10,
    n_bins: int = 10,
) -> bool:
    """Binary calibration drift over equal-population time windows. Default-ON when a split timestamp is present.

    O(n) (one argsort + warmed njit ECE per window); skips cheaply when timestamps are absent or all-equal.
    """
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if not plot_outputs or not base_path or timestamps is None:
        return False
    yt = np.asarray(y_true).ravel()
    ys = np.asarray(y_score, dtype=np.float64).ravel()
    ts = np.asarray(timestamps).ravel()
    m = min(len(yt), len(ys), len(ts))
    if m < n_windows * 2:
        return False
    try:
        from mlframe.reporting.charts.calibration_drift import build_calibration_drift_spec, calibration_drift

        res = calibration_drift(yt[:m], ys[:m], ts[:m], n_windows=n_windows, n_bins=n_bins)
        spec = build_calibration_drift_spec(res)
        ok = _save_spec(spec, plot_outputs, base_path + "_calibration_drift")
        _record(charts, "calibration_drift", ok)
        if ok:
            _record_path(charts, base_path + "_calibration_drift")
        if isinstance(metrics_dict, dict):
            metrics_dict["calibration_drift_trend"] = float(getattr(res, "ece_trend", float("nan")))
        return ok
    except Exception:
        logger.exception("diagnostics_dispatch: calibration_drift failed; continuing.")
        _record(charts, "calibration_drift", False)
        return False


def render_target_acf_diagnostic(
    *,
    y_true: np.ndarray,
    timestamps: np.ndarray,
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
) -> bool:
    """Target ACF/PACF (serial dependence) when the split carries timestamps. Default-ON; the series is tail-capped."""
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if not plot_outputs or not base_path or timestamps is None:
        return False
    yt = np.asarray(y_true).ravel()
    ts = np.asarray(timestamps)
    # Align to the common prefix instead of refusing outright. Every other entry point in this module trims
    # y / timestamps to their shared length; this one alone dropped the diagnostic entirely whenever the
    # caller's timestamp vector was shorter, which is the ordinary shape when a split carries partial
    # temporal coverage. Only a genuinely too-short series (< 8 points, where an ACF says nothing) still skips.
    m = min(yt.size, ts.shape[0])
    if m < 8:
        return False
    yt = yt[:m]
    try:
        from mlframe.reporting.charts.temporal import compose_target_acf_figure

        order = np.argsort(ts[:m], kind="stable")
        spec = compose_target_acf_figure(yt[order], suptitle="Target ACF / PACF")
        ok = _save_spec(spec, plot_outputs, base_path + "_target_acf")
        _record(charts, "target_acf", ok)
        if ok:
            _record_path(charts, base_path + "_target_acf")
        return ok
    except Exception:
        logger.exception("diagnostics_dispatch: target_acf failed; continuing.")
        _record(charts, "target_acf", False)
        return False


def render_shap_diagnostic(
    *,
    model: Any,
    df: Any,
    feature_names: Optional[Sequence[str]],
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
    max_rows: int = 20_000,
    top_k: int = 6,
    allow_kernel: bool = False,
    seed: int = 0,
    plot_dpi: Optional[int] = None,
) -> bool:
    """SHAP beeswarm + top-K dependence. Default-ON for TREE models; non-tree uses the slow KernelExplainer only when
    ``allow_kernel`` is set. Uses shap's matplotlib-savefig path (not render_and_save -- these are figures, not specs).

    Rows are stratified-subsampled to ``max_rows`` inside the builder (high-|score| tail kept) before any SHAP work,
    so cost scales with the explained-row cap, not n (RAM-safe: the carrier frame is row-viewed, never copied).
    """
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if model is None or df is None or not plot_outputs or not base_path:
        return False
    try:
        from mlframe.reporting.charts.shap_panels import is_tree_model, shap_summary_and_dependence
    except Exception:
        logger.debug("diagnostics_dispatch: shap unavailable; skipping shap panels.", exc_info=True)
        return False
    if not is_tree_model(model) and not allow_kernel:
        return False
    if not _wants_matplotlib(plot_outputs):
        return False
    try:
        res = shap_summary_and_dependence(
            model, df, feature_names=list(feature_names) if feature_names else None,
            max_rows=max_rows, top_k=top_k, plot_file=_matplotlib_base(base_path + "_shap"),
            plot_outputs=plot_outputs, allow_kernel=allow_kernel, seed=seed, plot_dpi=plot_dpi,
        )
        ok = bool(res.paths) and res.skipped is None
        _record(charts, "shap_panels", ok)
        for p in res.paths:
            _record_path(charts, os.path.splitext(p)[0])
        return ok
    except Exception:
        logger.exception("diagnostics_dispatch: shap panels failed; continuing.")
        _record(charts, "shap_panels", False)
        return False


def render_shap_interactions_diagnostic(
    *,
    model: Any,
    df: Any,
    feature_names: Optional[Sequence[str]],
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
    max_rows: int = 2_000,
    top_pairs: int = 10,
    seed: int = 0,
) -> bool:
    """Top feature-PAIR SHAP interactions (opt-in). Tree models only -- interaction values are O(F^2) per row, so
    the builder caps rows hard. Best-effort: any failure is logged and never aborts the report."""
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if model is None or df is None or not plot_outputs or not base_path:
        return False
    try:
        from mlframe.reporting.charts.shap_interactions import shap_interaction_summary
        from mlframe.reporting.charts.shap_panels import is_tree_model
    except Exception:
        logger.debug("diagnostics_dispatch: shap unavailable; skipping shap interactions.", exc_info=True)
        return False
    if not is_tree_model(model) or not _wants_matplotlib(plot_outputs):
        return False
    try:
        res = shap_interaction_summary(
            model, df, feature_names=list(feature_names) if feature_names else None,
            max_rows=max_rows, top_pairs=top_pairs, plot_file=_matplotlib_base(base_path + "_shap_interactions"),
            plot_outputs=plot_outputs, seed=seed,
        )
        ok = bool(res.paths) and res.skipped is None
        _record(charts, "shap_interactions", ok)
        for p in res.paths:
            _record_path(charts, os.path.splitext(p)[0])
        return ok
    except Exception:
        logger.exception("diagnostics_dispatch: shap interactions failed; continuing.")
        _record(charts, "shap_interactions", False)
        return False


def render_shap_per_instance_diagnostic(
    *,
    model: Any,
    df: Any,
    y_true: Any,
    y_score: Any,
    feature_names: Optional[Sequence[str]],
    plot_outputs: str,
    base_path: str,
    metrics_dict: Optional[dict] = None,
    k: int = 4,
    max_explain_rows: int = 2_000,
    seed: int = 0,
) -> bool:
    """Per-instance SHAP attribution for the top-K most-confident-wrong predictions (opt-in). Tree models only;
    needs a 1-D ``y_score`` (binary positive-class prob or regression prediction). Best-effort: failures logged, never abort."""
    charts = metrics_dict.setdefault("charts", {"saved": [], "failed": []}) if isinstance(metrics_dict, dict) else None
    if model is None or df is None or y_true is None or y_score is None or not plot_outputs or not base_path:
        return False
    try:
        from mlframe.reporting.charts.shap_panels import is_tree_model
        from mlframe.reporting.charts.shap_per_instance import shap_worst_errors_explanation
    except Exception:
        logger.debug("diagnostics_dispatch: shap unavailable; skipping shap per-instance.", exc_info=True)
        return False
    if not is_tree_model(model) or not _wants_matplotlib(plot_outputs):
        return False
    try:
        res = shap_worst_errors_explanation(
            model, df, y_true, y_score, feature_names=list(feature_names) if feature_names else None,
            k=k, max_explain_rows=max_explain_rows, plot_file=_matplotlib_base(base_path + "_shap_per_instance"),
            plot_outputs=plot_outputs, seed=seed,
        )
        ok = bool(res.paths) and res.skipped is None
        _record(charts, "shap_per_instance", ok)
        for p in res.paths:
            _record_path(charts, os.path.splitext(p)[0])
        return ok
    except Exception:
        logger.exception("diagnostics_dispatch: shap per-instance failed; continuing.")
        _record(charts, "shap_per_instance", False)
        return False


# comparison/decile/model-card/stability/split render helpers carved to _diagnostics_dispatch_extra.py (1k-LOC ceiling).
from ._diagnostics_dispatch_extra import (  # noqa: F401
    _entry_score,
    _flat_scalar_metrics,
    _split_entry_arrays,
    build_combined_html_report,
    render_category_discriminability_diagnostic,
    render_class_structure_diagnostic,
    render_decile_table_diagnostic,
    render_engineered_separability_diagnostic,
    render_model_card_diagnostic,
    render_model_comparison_diagnostic,
    render_model_comparison_from_suite,
    render_prediction_stability_diagnostic,
    render_split_comparison_from_suite,
    render_target_dist_overlay,
)
from mlframe._output_paths import ensure_parent_dir
from mlframe.utils.array_shape import length_of
