"""Assesing quality of a classifier in terms of how often probabilities predicted by it convert into real occurrences."""

from __future__ import annotations

# ****************************************************************************************************************************
# Imports
# ****************************************************************************************************************************

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mlframe.reporting.spec import FigureSpec

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


from numba import njit, prange
import pandas as pd, numpy as np
from matplotlib import pyplot as plt

from mlframe._optional_imports import import_optional

# fast_brier_score_loss is the project's numba Brier, proven sklearn-equivalent by metrics tests;
# use it over sklearn.metrics.brier_score_loss (avoids the sklearn call overhead in the calibration path).
from mlframe.metrics.core import fast_brier_score_loss, fast_r2_score  # sklearn-equivalent, faster

from scipy.stats import ks_1samp, cramervonmises, chisquare, entropy
from mlframe.utils.array_shape import shape_of

# ----------------------------------------------------------------------------------------------------------------------------
# Inits
# ----------------------------------------------------------------------------------------------------------------------------

def uniform_cdf(x: np.ndarray) -> np.ndarray:
    """CDF of uniform distribution [0, 1]."""
    return x

# ----------------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------------


def mutual_information_score(y: np.ndarray, y_preds: np.ndarray) -> float:
    """Estimate the mutual information (in nats) between true outcomes ``y`` and predictions ``y_preds``.

    Thin wrapper over the k-nearest-neighbour MI estimator of ``mlframe.feature_selection.filters._ksg_dispatch`` (sklearn's ``mutual_info_regression``,
    Kraskov/Stoegbauer/Grassberger) with ``n_neighbors=2``. Both inputs are reshaped to column
    vectors; the single scalar MI estimate is returned. Higher is better (more shared information
    between prediction and outcome). This is NOT the Hyvarinen score (a proper scoring rule based on
    the score function of the density) despite the historical misnomer - see the deprecated
    ``hyvarinen_score`` alias below.
    """
    if shape_of(y)[0] <= 2:
        # sklearn's KNN MI estimator requires n_samples > n_neighbors (=2); return NaN on a degenerate tiny
        # input instead of raising a cryptic ValueError from deep inside sklearn.
        return float("nan")
    from mlframe.feature_selection.filters.shared import ksg_mi_columns

    # the repository's own kernels give sklearn's estimate (scaling, Kraskov noise stream, radius); the seed is fixed, so the score is the same on every call
    return float(ksg_mi_columns(np.asarray(y).reshape(-1, 1), np.asarray(y_preds).ravel(), discrete_target=False, n_neighbors=2, random_state=0)[0])


def hyvarinen_score(y: np.ndarray, y_preds: np.ndarray) -> float:
    """Deprecated alias for :func:`mutual_information_score`.

    Historically misnamed: this never computed the Hyvarinen score - it returns a kNN mutual-information
    estimate. Kept as a warning-emitting shim for backward compatibility; use ``mutual_information_score``.
    """
    import warnings

    warnings.warn(
        "hyvarinen_score is a misnomer (it returns a kNN mutual-information estimate, not the "
        "Hyvarinen score) and is deprecated; use mutual_information_score instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return mutual_information_score(y, y_preds)


def crps(y: np.ndarray, y_preds: np.ndarray) -> float:
    """Computes mean Continuous Ranked Probability Score of true binary outcomes versus predicted probabilities."""
    if shape_of(y)[0] == 0:
        return float("nan")  # mean of an empty CRPS array is a silent NaN; surface it explicitly.
    crps_ensemble = import_optional("properscoring", "calibration", "CRPS scoring").crps_ensemble
    return float(crps_ensemble(observations=y, forecasts=y_preds).mean())


# ----------------------------------------------------------------------------------------------------------------------------
# Core functionality
# ----------------------------------------------------------------------------------------------------------------------------

# Everything here except BR is computed on the ~nbins BINNED reliability-curve points, not on the observations, and is
# named "_curve" so it is not read as the per-sample metric of the same name: fed two length-20 pocket vectors, CRPS
# degenerates to the mean absolute reliability-curve gap - roughly an order of magnitude below a per-sample CRPS on
# the same data - and R2 becomes the fit of the curve to the diagonal.
METRICS_TO_SHOW = {
    #
    "R2_curve": fast_r2_score,
    # "EV": explained_variance_score,
    #
    # "MSE": mean_squared_error,
    # "MSLE":mean_squared_log_error,
    # "MAE": mean_absolute_error,
    # "MAPE": mean_absolute_percentage_error,
    # "MEAE": median_absolute_error,
    "BR": fast_brier_score_loss,
    # "MI": mutual_information_score,
    "CRPS_curve": crps,
    #
    # "MPL": mean_pinball_loss,
    # "SEP": get_separation_percent,
    # "BL": get_betting_loss,
}


def _competing_prob_pos(competing_vars: list, plot_idx: int, X: "pd.DataFrame | np.ndarray | None") -> tuple | None:
    """Resolve one competing-probs group to its positive-class probabilities and legend label; ``None`` when the group is empty."""
    if len(competing_vars[plot_idx]) > 0:
        var_name = competing_vars[plot_idx]
        if X is None:
            raise ValueError("make_custom_calibration_plot: competing_probs given but X is None")
        prob_pos = X[var_name]
    else:
        named_vars = [var for var in competing_vars if len(var) > 0]
        if not named_vars:
            return None
        if X is None:
            raise ValueError("make_custom_calibration_plot: competing_probs given but X is None")
        prob_pos = 1.0 - X[named_vars].sum(axis=1)
        var_name = named_vars[0]  # any of them

    if type(prob_pos) is not np.ndarray:
        prob_pos = prob_pos.values
    return prob_pos, "_".join(var_name.split("_")[1:])


def make_custom_calibration_plot(
    y: np.ndarray,
    probs: np.ndarray,
    nclasses: int,
    classes: list | None = None,
    nbins: int = 100,
    competing_probs: list | None = None,
    X: "pd.DataFrame | np.ndarray | None" = None,
    display_labels: dict | None = None,
    figsize: tuple = (15, 5),
    skip_plotting: bool = False,
) -> tuple:
    """Custom implementation of calibration plot"""
    if classes is None:
        classes = []
    if competing_probs is None:
        competing_probs = []
    if display_labels is None:
        display_labels = {}

    metrics = {}
    if not classes:
        classes = list(range(nclasses))
    else:
        nclasses = len(classes)

    fig: Any
    ax_probs: Any
    if skip_plotting:
        fig, ax_probs = None, None
    else:
        fig, ax_probs = plt.subplots(
            ncols=nclasses,
            nrows=1,
            sharex=False,
            sharey=False,
            figsize=figsize,
        )

    # Non-integer class labels (strings, arbitrary objects) can't index into probs[:, pos_label]
    # or ax_probs[pos_label]. Enumerate classes and use the positional index for indexing;
    # keep the original class value for label/title/metric keys.
    for plot_idx, pos_label in enumerate(classes):

        title = f"Calibration plot for {display_labels.get(pos_label,'class '+str(pos_label))}:"

        if isinstance(probs, np.ndarray):
            prob_pos = probs[:, plot_idx]
        else:
            prob_pos = probs.iloc[:, plot_idx].values

        if isinstance(y, np.ndarray):
            y_true = (y == pos_label).astype(np.int8)
        elif isinstance(y, (pd.DataFrame, pd.Series)):
            y_true = (y.values == pos_label).astype(np.int8)
        else:
            raise TypeError("Unexpected y type: %s", type(y))

        class_performance_metrics = show_classifier_calibration(
            y_true,
            prob_pos,
            legend_label="Model Probs",
            ax=None if skip_plotting else (ax_probs if nclasses == 1 else ax_probs[plot_idx]),
            title=title,
            append=False,
            nbins=nbins,
            skip_plotting=skip_plotting,
        )
        metrics[pos_label] = class_performance_metrics

        # Same axis, competing probs, if any

        for competing_vars in competing_probs:
            resolved = _competing_prob_pos(competing_vars, plot_idx, X)
            if resolved is None:
                continue  # an all-empty competing-probs group has nothing to plot -> skip (was IndexError)
            prob_pos, legend_label = resolved
            show_classifier_calibration(
                y_true,
                prob_pos,
                legend_label=legend_label,
                ax=None if skip_plotting else (ax_probs if nclasses == 1 else ax_probs[plot_idx]),
                title=title,
                append=True,
                nbins=nbins,
                skip_plotting=skip_plotting,
            )
    if skip_plotting and fig is not None:
        plt.close(fig)
    return fig, metrics


# cache=True + nogil=True + fastmath=False: caches compiled code across interpreter runs
# (cuts repeat-session warm-up) and releases the GIL for threaded callers. Signature
# intentionally left unspecified because callers pass both int and float dtypes for y_true.
@njit(cache=True, nogil=True, fastmath=False)
def bin_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    indices: np.ndarray,
    nbins: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-mass reliability binning: split rows (ordered by ``indices``) into ``nbins`` equal-population pockets.

    Numba kernel. ``indices`` should sort ``y_pred`` ascending; each pocket's mean predicted probability and
    mean observed outcome (both NaN-aware) form one point of the reliability curve. Returns
    ``(pockets_predicted, pockets_true, data)`` where ``data`` has one row per bin with columns
    ``[avg_pred, sum_true, count, avg_true]``.
    """
    pockets_predicted, pockets_true = np.zeros(nbins, dtype=np.float64), np.zeros(nbins, dtype=np.float64)
    data = np.zeros((nbins, 4), dtype=np.float64)
    s = len(y_pred)
    lo = 0
    bin_size = s // nbins
    for i in range(nbins):
        if i == nbins - 1:
            r = s
        else:
            r = lo + bin_size
        # nanmean so a NaN in y_pred/y_true within a bin doesn't poison the (avg_x, avg_y) pair -> propagates
        # into ECE/MCE numbers reported on the calibration chart. Operator may spot the NaN bin but the
        # numeric metrics would be silently wrong.
        # bench-attempt-rejected (2026-07): fusing these two np.nanmean passes into a single scalar
        # nan-aware loop over indices[lo:r] was bit-identical but SLOWER at typical n: the vectorized
        # y_pred[indices[lo:r]] gather feeds np.nanmean a contiguous SIMD-friendly buffer, whereas the
        # fused loop does two random-access gathers per element (poor cache locality). n=1e6/nbins=20
        # 15.3ms->27.7ms (0.55x), n=1e5/nbins=20+10%NaN 0.58ms->1.27ms (0.46x). Only wins when nbins
        # is large vs n (per-call nanmean overhead dominates), which is not the ECE common case.
        avg_x = np.nanmean(y_pred[indices[lo:r]])
        avg_y = np.nanmean(y_true[indices[lo:r]])
        pockets_predicted[i] = avg_x
        pockets_true[i] = avg_y
        data[i, :] = np.array([avg_x, avg_y * (r - lo), r - lo, avg_y], dtype=np.float64)
        lo = r
    return pockets_predicted, pockets_true, data


def estimate_calibration_quality_binned(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    nbins: int = 20,
    indices: np.ndarray | None = None,
    metrics_to_show: "dict[str, Any] | None" = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Bin predictions into equal-mass pockets and score calibration-curve fidelity.

    Argsorts ``y_pred`` (unless ``indices`` given), calls ``bin_predictions`` to build the reliability
    curve, then evaluates ``metrics_to_show`` (Brier on raw samples; the rest on the binned pockets).
    ``nbins`` is capped to the sample count. Returns
    ``(pockets_predicted, pockets_true, data, metrics_dict)``.

    Note: the equal-mass binning here is NOT comparable to the equal-width or data-adaptive ECE schemes
    elsewhere in the codebase; compare ECE only within one scheme.
    """
    # ECE binning scheme here is EQUAL-MASS (equal-count): predictions are argsorted and split into
    # ``nbins`` equal-population pockets (see ``bin_predictions``). This is NOT comparable to the
    # equal-width-[0,1] ECE in ``calibration/policy._ece_score`` nor the data-adaptive
    # [min,max]-span ECE in ``metrics/calibration/_calibration_metrics.compute_ece_and_brier_decomposition``:
    # the three schemes partition the score axis differently, so their ECE numbers differ on the same
    # (y_true, y_pred) and must not be cross-compared - compare only within one scheme.
    _metrics_to_show: "dict[str, Any]" = METRICS_TO_SHOW if metrics_to_show is None else metrics_to_show
    if indices is None:
        # Rows without a finite prediction (or label) carry no reliability information: argsort would park NaN predictions in the top pocket and mix
        # their labels into the highest-probability bin, so drop them before binning (bins are then equal-mass over the finite rows).
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        finite = np.isfinite(y_pred) & np.isfinite(y_true)
        if not finite.all():
            y_pred, y_true = y_pred[finite], y_true[finite]
        indices = np.argsort(y_pred)
    # With n_samples < nbins the equal-mass bin_size = s // nbins is 0, so every non-final pocket is an empty
    # slice and np.nanmean fills the (avg_x, avg_y) pairs with NaN -> silently NaN-laden ECE/CRPS. Cap nbins
    # to the sample count so each pocket holds at least one row.
    n_samples = len(y_pred)
    if n_samples == 0:
        raise ValueError("estimate_calibration_quality_binned: empty y_pred")
    nbins = min(nbins, n_samples)
    if nbins < 1:
        raise ValueError(f"estimate_calibration_quality_binned: nbins must be >= 1 after clamping to n_samples={n_samples}, got {nbins}")
    pockets_predicted, pockets_true, data = bin_predictions(y_true=y_true, y_pred=y_pred, indices=indices, nbins=nbins)
    # r2 = np.corrcoef(pockets_predicted, pockets_true)[0, 1] ** 2

    return (
        pockets_predicted,
        pockets_true,
        data,
        {
            # Brier is a per-sample proper scoring rule — compute on raw (y_true, y_pred).
            # All other metrics evaluate calibration curve fidelity — compute on binned pockets.
            fname: (f(y_true, y_pred) if f is fast_brier_score_loss else f(pockets_true, pockets_predicted))
            for fname, f in _metrics_to_show.items()
        },
    )


def _plot_calibration_interval(ax: Any, x: Any, y: Any, performances: dict, legend_label: str | None, connected: bool, alpha: float, marker_size: int, metrics_digits: int) -> None:
    """Draw one interval's predicted-vs-observed points, labelled with its rounded metrics."""
    metrics_formatted = " ".join([f"{metric_name}: {round(metric_value,metrics_digits)}" for metric_name, metric_value in performances.items()])

    if legend_label:
        metrics_formatted = legend_label + ": " + metrics_formatted

    if connected:
        ax.plot(x, y, alpha=alpha, label=metrics_formatted, markersize=marker_size, marker="o")
    else:
        ax.scatter(x, y, alpha=alpha, label=metrics_formatted, s=marker_size)


def _finish_calibration_axes(ax: Any, title: str, nbins: int, n_points: int, x_min: float, x_max: float, append: bool, is_profit: bool) -> None:
    """Add the legend, and on the first plot the perfect-calibration diagonal, labels and profit zero lines."""
    # y_min, y_max = np.min(y), np.max(y)
    ax.legend(loc="lower right")
    if not append:
        # Set general params for the first time
        ax.plot([x_min, x_max], [x_min, x_max], "g--", label="Perfect")
        try:
            ax.set_xlabel("Expected")
            ax.set_ylabel("Real")
            ax.set_title("%s, %d bins, %d points" % (title, nbins, n_points))
        except (RuntimeError, ValueError, AttributeError):
            pass

        if is_profit:
            ax.axhline(0.0, color="g", linestyle="--")
            ax.axvline(0.0, color="g", linestyle="--")


def show_classifier_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    indices: np.ndarray | None = None,
    nbins: int = 20,
    alpha: float = 0.40,
    show_table: bool = False,
    nintervals: int = 1,
    ax: Any = None,
    marker_size: int = 15,
    metrics_digits: int = 4,
    connected: bool = True,
    legend_label: str | None = None,
    append: bool = False,
    metrics_to_show: "dict[str, Any] | None" = None,
    skip_plotting: bool = False,
) -> dict | list | pd.DataFrame | None:
    """Plot a reliability (calibration) curve for one class and return its calibration metrics.

    Splits the data into ``nintervals`` sequential chunks, bins each via ``estimate_calibration_quality_binned``,
    and (unless ``skip_plotting``) draws predicted-vs-observed points against the perfect-calibration diagonal on
    ``ax``. Returns the metrics dict for a single interval, a list of dicts for multiple intervals, the per-bin
    table as a DataFrame when ``show_table=True``, or ``None`` if binning fails.
    """
    if nintervals < 1:
        raise ValueError(f"show_classifier_calibration: nintervals must be >= 1, got {nintervals}")
    if metrics_to_show is None:
        metrics_to_show = METRICS_TO_SHOW

    s = len(y_true)
    step = s // nintervals
    lo = 0

    if ax is None:
        ax = plt

    # Collect per-interval performances (previous code only returned the last interval).
    # Initialised before the loop so the show_table / empty-all_performances return branches
    # below never read an unbound name when nintervals == 0 (the loop body never runs).
    all_performances: list = []
    data: np.ndarray = np.empty((0, 4))
    performances: dict = {}
    all_x: list = []
    all_y: list = []
    full_ranking = np.asarray(indices) if indices is not None and nintervals > 1 else None
    for i in range(nintervals):
        if i == nintervals - 1:
            r = s
        else:
            r = lo + step

        # ``indices`` ranks the FULL arrays. Each slice is binned on its own rows, so the ranking is cut down to the positions inside [lo, r) and shifted
        # to slice-local ones, keeping the order. The full-length ranking was passed unchanged, so the njit kernel (no bounds check) read past the slice
        # or binned the wrong rows (audit 22-F12).
        slice_indices = indices
        if full_ranking is not None:
            slice_indices = full_ranking[(full_ranking >= lo) & (full_ranking < r)] - lo
        try:
            x, y, data, performances = estimate_calibration_quality_binned(
                y_true[lo:r], y_pred[lo:r], nbins=nbins, indices=slice_indices, metrics_to_show=metrics_to_show
            )
        except (ValueError, ZeroDivisionError, IndexError):
            # Expected data-shape / empty-interval failures from binning: log and abort this call, returning None.
            # Narrowed from a bare ``except Exception`` so genuinely unexpected errors (bugs, KeyboardInterrupt,
            # programming errors) propagate instead of being silently swallowed into a None return.
            log_throttle(logger, "calibration_quality_binned_failed", logging.ERROR, "estimate_calibration_quality_binned failed for slice [%d:%d]", lo, r, exc_info=True)
            return None
        all_performances.append(performances)

        if not skip_plotting:
            _plot_calibration_interval(ax, x, y, performances, legend_label, connected, alpha, marker_size, metrics_digits)
            all_x.append(np.asarray(x))
            all_y.append(np.asarray(y))
        lo = r
    # Derived from title only; needed by the show_table branch too, so it must be bound even when
    # skip_plotting short-circuits the plotting block below.
    is_profit = "profit" in title.lower()
    if not skip_plotting:
        # Span the diagonal reference line across ALL plotted intervals, not just the last one --
        # per-interval x/y ranges can differ, so using only the last interval's min/max would draw a
        # diagonal that visually mis-spans the earlier intervals' points.
        x_min = min(float(np.min(a)) for a in all_x)
        x_max = max(float(np.max(a)) for a in all_x)
        _finish_calibration_axes(ax, title, nbins, len(y_true), x_min, x_max, append, is_profit)
    if show_table:
        if is_profit:
            return pd.DataFrame(data, columns=["Predicted ROI", "TotalWinnings", "NBets", "Real ROI"])
        else:
            return pd.DataFrame(data, columns=["Prob", "Won", "Predicted", "Freq"])
    else:
        # Return all intervals when more than one was requested; preserve previous
        # single-dict contract for nintervals == 1.
        if nintervals == 1:
            return all_performances[0] if all_performances else performances
        return all_performances


# ---------------------------------------------------------------------------------------------------------------
# Probability Integral Transform (PIT)
# ---------------------------------------------------------------------------------------------------------------
#
# BINARY PIT CAVEAT (applies to every GoF statistic below - KS / Cramer-von Mises / Anderson-Darling /
# chi-square / ECI / MSD / WPD):
# The PIT construction ``pit = where(y==1, p, 1-p)`` yields a genuinely continuous Uniform(0,1) only for a
# continuous forecast of a continuous outcome. For a BINARY outcome the PIT is a TWO-ATOM MIXTURE (mass at p
# and at 1-p per row), NOT a continuous Uniform(0,1) even when the model is perfectly calibrated. All the
# distribution-vs-uniform GoF tests below therefore SYSTEMATICALLY REJECT well-calibrated binary models (the
# empirical CDF is a step function that cannot match the continuous uniform CDF), so their p-values are not
# interpretable for binary calibration. For binary models prefer a reliability-diagram / ECE-style metric
# (see ``estimate_calibration_quality_binned`` here and ``calibration/policy._ece_score``); treat these PIT
# statistics as relative-ranking diagnostics only, never as absolute calibration hypothesis tests.


def build_pit_diagram_spec(
    pit_values: np.ndarray,
    *,
    title_prefix: str = "",
    bins: int = 20,
    figsize: tuple = (15, 5),
) -> "FigureSpec":
    """Build the single-source PIT-diagram FigureSpec (density histogram + KS-vs-uniform title).

    Same PIT histogram the binary ``PIT`` panel renders; kept here so ``plot_pit_diagram``
    routes through the renderer pipeline instead of a standalone pyplot figure.
    """
    from mlframe.reporting.spec import FigureSpec, HistogramPanelSpec

    pit_values = np.clip(np.asarray(pit_values, dtype=np.float64), 0.0, 1.0)
    summary = pit_gof_summary(pit_values) if len(pit_values) else None
    ks_stat = summary["ks"] if summary is not None else float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    heights, _ = np.histogram(pit_values, bins=edges, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    title = (title_prefix + " " if title_prefix else "") + f"PIT Diagram (KS-vs-uniform={ks_stat:.4f})"
    stats_line = ""
    if summary is not None:
        stats_line = (
            f" Statistics: CvM={summary['cvm']:.4f}, AD={summary['anderson_darling']:.4f}, chi2={summary['chi_square']:.4f}, "
            f"ECI={summary['eci']:.4f}, MSD={summary['msd']:.4f}, WPD={summary['wpd']:.4f} (relative diagnostics, see module caveat)."
        )
    panel = HistogramPanelSpec(
        values=heights,
        bin_centers=centers,
        bin_width=float(edges[1] - edges[0]),
        title=title,
        xlabel="PIT value",
        ylabel="Density",
        density=False,
    )
    return FigureSpec(
        suptitle="",
        panels=((panel,),),
        figsize=figsize,
        caption=(
            "How to read: the PIT value of a row is the predicted probability it assigned to what actually "
            "happened, so a well-calibrated model spreads them UNIFORMLY -- a flat histogram. A hump in the middle "
            "means the model is under-confident, mass piled at both ends means over-confident, and a tilt means a "
            "systematic bias toward one class. The KS statistic in the title is the largest gap from uniform." + stats_line
        ),
    )


def plot_pit_diagram(
    predicted_probs: np.ndarray | None = None,
    true_labels: np.ndarray | None = None,
    pit_values: np.ndarray | None = None,
    title_prefix: str = "",
    bins: int = 20,
    figsize: tuple = (15, 5),
    plot_file: str = "",
    plot_outputs: str = "",
) -> None:
    """
    Plots a Probability Integral Transform (PIT) diagram for binary predictions.

    Args:
        predicted_probs: Predicted probabilities for the positive class.
        true_labels: Binary true labels (0 or 1).
        pit_values: Precomputed PIT values, used directly instead of deriving them
            from ``predicted_probs``/``true_labels`` when supplied.
        title_prefix: Optional prefix prepended to the figure TITLE (the how-to-read caption is fixed).
        bins: Number of bins for the histogram.
        figsize: Figure size passed through to the underlying FigureSpec.
        plot_file: when set, save the figure here (``.png`` appended if no extension).
        plot_outputs: optional plot-output DSL (e.g. ``"matplotlib[png] + plotly[html]"``);
            overrides ``plot_file``'s single-format inference when supplied.

    Routes through the spec pipeline (``build_pit_diagram_spec`` + the renderer) so the PIT
    histogram shares the single binary-PIT implementation rather than a standalone pyplot
    figure. The renderer closes its figure afterwards and shows only on an interactive backend.
    """
    if pit_values is None:
        predicted_probs = np.asarray(predicted_probs)
        true_labels = np.asarray(true_labels)
        pit_values = np.where(true_labels == 1, predicted_probs, 1 - predicted_probs)

    from mlframe.reporting.output import parse_plot_output_dsl
    from mlframe.reporting.renderers import render_and_save

    spec = build_pit_diagram_spec(pit_values, title_prefix=title_prefix, bins=bins, figsize=figsize)

    if plot_outputs:
        outputs = parse_plot_output_dsl(plot_outputs)
        base = os.path.splitext(plot_file)[0] if plot_file else "pit_diagram"
    elif plot_file:
        root, ext = os.path.splitext(plot_file)
        _ext_fmt = ext.lstrip(".").lower()
        fmt = _ext_fmt if _ext_fmt != "" else "png"
        outputs = parse_plot_output_dsl(f"matplotlib[{fmt}]")
        base = root if root != "" else "pit_diagram"
    else:
        # No on-disk target: render via matplotlib and show only when interactive (no-op on Agg).
        outputs = parse_plot_output_dsl("matplotlib[png]")
        base = ""

    if base:
        render_and_save(spec, outputs, base)
    else:
        from mlframe.reporting.renderers import get_renderer
        from mlframe.metrics.calibration.shared import close_unless_interactive as _close_unless_interactive, show_plots_unless_agg as _show_plots_unless_agg
        renderer = get_renderer("matplotlib")
        fig = renderer.render(spec)
        was_shown = _show_plots_unless_agg()
        _close_unless_interactive(fig, was_shown=was_shown)


def kolmogorov_smirnov_statistic(pit_values: np.ndarray) -> float:
    """Calculate the KS statistic for PIT values."""

    statistic, _ = ks_1samp(pit_values, uniform_cdf, alternative="two-sided")
    return float(statistic)


def pit_gof_summary(pit_values: np.ndarray) -> dict[str, float]:
    """Compute every PIT-vs-uniform diagnostic in this module for one set of PIT values.

    Keys: ``ks``, ``cvm``, ``anderson_darling``, ``chi_square``, ``eci``, ``msd``, ``wpd``. Each value is the
    corresponding statistic function's output on the same clipped ``[0, 1]`` input. The statistics are relative
    ranking diagnostics for continuous PIT values; see the binary-PIT caveat above before reading them as tests.
    Requires a non-empty input (the individual statistics return NaN or raise on an empty array).
    """
    pit = np.clip(np.asarray(pit_values, dtype=np.float64), 0.0, 1.0)
    return {
        "ks": kolmogorov_smirnov_statistic(pit),
        "cvm": cramer_von_mises_statistic(pit),
        "anderson_darling": anderson_darling_statistic(pit),
        "chi_square": chi_square_statistic(pit),
        "eci": entropy_calibration_index(pit),
        "msd": mean_squared_deviation(pit),
        "wpd": weighted_pit_deviation(pit),
    }


def cramer_von_mises_statistic(pit_values: np.ndarray) -> float:
    """Calculate the Cramér-von Mises statistic for PIT values."""
    result = cramervonmises(pit_values, uniform_cdf)
    return float(result.statistic)


@njit(cache=True, nogil=True, fastmath=True)
def _anderson_darling_kernel(sorted_pit: np.ndarray, n: int) -> float:
    """Fused single-pass A-D accumulation over the already-sorted PIT array.

    Replaces the numpy path's ``arange`` + reversed-copy + two full ``log`` arrays + ``clip`` array
    with one in-register loop: each element is clipped to [eps, 1-eps], log'd, paired with its
    order-symmetric partner, and weighted by ``(2k-1)`` in a single accumulator.
    """
    eps = 1e-12
    acc = 0.0
    for k in range(n):
        a = sorted_pit[k]
        if a < eps:
            a = eps
        elif a > 1.0 - eps:
            a = 1.0 - eps
        b = sorted_pit[n - 1 - k]
        if b < eps:
            b = eps
        elif b > 1.0 - eps:
            b = 1.0 - eps
        acc += (2 * (k + 1) - 1) * (np.log(a) + np.log(1.0 - b))
    return -n - (1.0 / n) * acc


@njit(cache=True, nogil=True, fastmath=True, parallel=True)
def _anderson_darling_kernel_parallel(sorted_pit: np.ndarray, n: int) -> float:
    """``prange`` twin of ``_anderson_darling_kernel`` for large n. The body is a pure ``+=`` accumulation over independent indices, which numba parallelises as a
    reduction (race-free, unlike the ``if x>m:m=x`` running-max form). Output diverges from the serial kernel only by FP reduction-order (~1e-7 relative on a
    goodness-of-fit statistic), never selection-altering. Wins ~5.6x on the kernel at n=10M; gated above ``_AD_PARALLEL_THRESHOLD`` so small inputs keep the
    serial kernel below the prange thread-launch floor."""
    eps = 1e-12
    acc = 0.0
    for k in prange(n):
        a = sorted_pit[k]
        if a < eps:
            a = eps
        elif a > 1.0 - eps:
            a = 1.0 - eps
        b = sorted_pit[n - 1 - k]
        if b < eps:
            b = eps
        elif b > 1.0 - eps:
            b = 1.0 - eps
        acc += (2 * (k + 1) - 1) * (np.log(a) + np.log(1.0 - b))
    return -n - (1.0 / n) * acc


_AD_PARALLEL_THRESHOLD = 200_000


def anderson_darling_statistic(pit_values: np.ndarray) -> float:
    """
    Calculate the Anderson-Darling statistic for a uniform distribution.
    Args:
        pit_values: Array of PIT values.

    Returns:
        Anderson-Darling statistic.
    """
    n = len(pit_values)
    # (1/n) on empty pit_values divides by zero.
    if n == 0:
        return float("nan")
    sorted_pit = np.sort(np.asarray(pit_values, dtype=np.float64))
    if n >= _AD_PARALLEL_THRESHOLD:
        return float(_anderson_darling_kernel_parallel(sorted_pit, n))
    return float(_anderson_darling_kernel(sorted_pit, n))


def chi_square_statistic(pit_values: np.ndarray, bins: int = 10) -> float:
    """Calculate the Chi-Square statistic for PIT values (raw statistic only).

    Returns ONLY the raw Pearson chi-square statistic ``sum (O_i - E_i)^2 / E_i`` over the ``bins``
    equal-width PIT bins against the uniform expectation ``E_i = n / bins``. The associated p-value from
    ``scipy.stats.chisquare`` is deliberately discarded: it assumes ``dof = bins - 1``, but the expected
    counts here are FIXED (uniform, no parameters estimated from the data), and - see the binary-PIT caveat
    above - a binary PIT is a two-atom mixture, not a continuous uniform, so the chi-square reference
    distribution does not hold. Compare the raw statistic across models/bins as a relative diagnostic; do
    NOT read it as a calibration hypothesis test. (If a p-value is ever needed, recompute it explicitly with
    the correct dof rather than trusting the default here.)
    """
    # Empty pit_values gives all-zero observed AND expected counts, and chisquare then returns silent NaN
    # (0/0); mirror the n==0 guard in anderson_darling_statistic and surface NaN explicitly.
    if len(pit_values) == 0:
        return float("nan")
    observed, _bin_edges = np.histogram(pit_values, bins=bins, range=(0, 1))
    # Expected counts follow the total that was actually binned: np.histogram drops NaN, so len(pit_values) overstated it (audit 22-F13).
    expected = np.ones_like(observed) * observed.sum() / bins
    chi2_stat, _ = chisquare(f_obs=observed, f_exp=expected)
    return float(chi2_stat)


def entropy_calibration_index(pit_values: np.ndarray, bins: int = 10, miller_madow: bool = True) -> float:
    """Calculate the Entropy-Based Calibration Index (ECI).

    ECI = log(bins) - H(binned PIT). A perfectly-calibrated model has a uniform PIT distribution, true entropy log(bins), and true ECI exactly 0.

    The plug-in entropy estimator H_hat = -sum p_i log p_i is negatively biased at finite n (~ -(K-1)/(2N)), which inflates ECI above 0 and spuriously reports miscalibration even on a calibrated model. ``miller_madow=True`` (default) applies the Miller-Madow correction H_mm = H_hat + (K_obs - 1)/(2N) using the count of NON-EMPTY bins K_obs, which REDUCES (but does not exactly cancel) that leading bias term: the exact -(K-1)/(2N) bias uses the full support size K=bins, so the MM term only fully cancels it when every bin is occupied (K_obs == bins); with empty bins (K_obs < bins) it under-corrects. It is nonetheless a strict improvement over the raw plug-in in practice. Bench `_benchmarks/bench_eci_miller_madow.py`: at n=500, MM is closer to the true 0 in 14/14 cells (bins=10/20 x 7 seeds), mean |ECI| 0.0132 -> 0.0015 (measured through this function itself, clamp included). Pass ``miller_madow=False`` for the legacy plug-in estimate.

    Uses raw counts normalized to a probability distribution (feeding ``density=True`` to ``scipy.stats.entropy`` gives wrong entropy whenever bin width != 1).
    """
    counts, _ = np.histogram(pit_values, bins=bins, range=(0, 1), density=False)
    total = counts.sum()
    if total == 0:
        return float("nan")  # no usable PIT values; 0.0 would read as perfect calibration
    probs = counts / total
    uniform_entropy = np.log(bins)
    observed_entropy = entropy(probs)
    if miller_madow:
        k_obs = int(np.count_nonzero(counts))
        observed_entropy = observed_entropy + (k_obs - 1) / (2.0 * total)
    eci = uniform_entropy - observed_entropy
    # The Miller-Madow correction can push observed_entropy above log(bins) on a
    # genuinely-calibrated (near-uniform) input, driving eci negative below its
    # perfect-calibration floor of 0, which is meaningless for a "calibration index".
    # Clamp at 0 (mirrors how _drift.py clamps MM-corrected KL/JS divergences).
    return float(max(eci, 0.0))


def mean_squared_deviation(pit_values: np.ndarray) -> float:
    """Calculate the Mean Squared Deviation (MSD) from the uniform mean (0.5)."""
    msd = np.mean((pit_values - 0.5) ** 2)
    return float(msd)


def weighted_pit_deviation(pit_values: np.ndarray) -> float:
    """Calculate the Weighted PIT Deviation (WPD)."""
    # Use a larger eps (1e-6) to prevent extreme weights on near-boundary PIT values from
    # dominating the mean. 1e-10 produced weights up to ~1e10 which wrecked numerical stability.
    weights = 1.0 / np.clip(pit_values * (1.0 - pit_values), 1e-6, None)
    wpd = np.mean(weights * (pit_values - 0.5) ** 2)
    return float(wpd)
