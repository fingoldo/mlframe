"""Quantile-regression quality-visualisation panels.

Each panel builder takes ``(y_true, preds_NK, alphas)`` and returns
one ``PanelSpec``. Inputs are 1-D ``y`` of length N + 2-D ``preds``
of shape ``(N, K)`` where ``K = len(alphas)``.

Token catalogue (6 standard panels):
- ``RELIABILITY``  -- empirical coverage vs nominal alpha (diagonal
                        = perfect calibration). The most important
                        single calibration view.
- ``COVERAGE``  -- empirical vs nominal INTERVAL coverage per
                        symmetric quantile pair, with a 95% Wilson CI
                        band and the identity diagonal; mean interval
                        width per level folded into the legend.
- ``PINBALL_BY_ALPHA`` - mean pinball loss per alpha (line plot vs
                        alphas; reveals which tail the model is bad at)
- ``INTERVAL_BAND``  -- per-row q_lo / q_median / q_hi over sample
                        index sorted by median (filled band view of
                        the prediction interval). Caps at 1000 points
                        for plot readability.
- ``WIDTH_DIST``  -- histogram of interval widths (q_hi - q_lo);
                        sharpness diagnostic.
- ``PIT_HIST``  -- histogram of probability-integral-transform
                        values; uniform = well-calibrated.
                        Skipped with a placeholder when K < 3 (PIT
                        requires K >= 3 alphas to interpolate).

Reliability extension (R-6):
- ``QUANTILE_RELIABILITY`` -- per tau, the isotonic-recalibrated observed
                        coverage E[1(y<=q_pred)|q_pred] vs the nominal tau
                        (CORP-style reliability for quantiles). Calibrated
                        models track the horizontal tau line; a curve that
                        sits above/below tau is over/under-predicting at
                        that level.
- ``PINBALL_DECOMP`` -- CORP additive decomposition of pinball loss per tau
                        (miscalibration - discrimination + uncertainty) when
                        ``model-diagnostics`` is importable; otherwise plain
                        mean pinball per tau as a bar (the line-plot variant
                        is ``PINBALL_BY_ALPHA``).
- ``QUANTILE_CROSSING`` -- per adjacent (tau_lo<tau_hi) pair, the fraction of
                        rows where q_tau_lo > q_tau_hi (a monotonicity
                        violation). Independent quantile heads cross silently;
                        any non-zero bar is a correctness problem.

Probabilistic-forecast communication plot:
- ``FAN_CHART``  -- y over time/index with nested shaded quantile bands
                        (darkest at the median, fading outward), the standard
                        way to read a probabilistic forecast: the median path
                        plus how the predictive interval widens with the
                        horizon. Envelope-downsampled per time bucket (per-bucket
                        per-quantile aggregate) so a 1e6-row forecast never plots
                        n raw points.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Sequence, cast

import numpy as np

from ._captions import caption_for_tokens

from mlframe.reporting.charts._layout import (
    figsize_for_grid, pack_panels, parse_panel_template,
)
from mlframe.reporting.spec import (
    AnnotationPanelSpec, BarPanelSpec, FigureSpec, HistogramPanelSpec,
    LinePanelSpec, PanelSpec,
)
from mlframe.utils.array_shape import shape_of

logger = logging.getLogger(__name__)


def _finite_rows(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Boolean mask of rows where ``y`` and every column of ``P`` are finite."""
    if y.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    return np.asarray(np.isfinite(y) & np.all(np.isfinite(P), axis=1))


def _model_diagnostics_decompose():
    """Return ``model_diagnostics.scoring.(decompose, PinballLoss)`` or ``None``.

    DEPEND path for the CORP pinball decomposition; the import is gated so a
    host without the wheel (or a future 3.x break) falls back to plain pinball.
    """
    try:
        from model_diagnostics.scoring import PinballLoss, decompose
        return decompose, PinballLoss
    except Exception as exc:  # fallback: model_diagnostics not installed, plain pinball loss is used
        logger.debug("_model_diagnostics_decompose: model-diagnostics unavailable, using plain pinball: %s", exc)
        return None


# ----------------------------------------------------------------------------
# Per-token panel builders
# ----------------------------------------------------------------------------


def _no_rows_annotation(what: str, n_in: int) -> AnnotationPanelSpec:
    """Annotation for a panel left with no usable row, naming how many were supplied and what disqualified them."""
    return AnnotationPanelSpec(
        text=(
            f"{what} unavailable: none of the {n_in:,} supplied rows has a finite y_true and a finite prediction at "
            "every alpha, so there is nothing to measure. A zero here would read as a measured zero."
        ),
        title=what,
    )


def _reliability_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Empirical coverage vs nominal alpha.

    For each alpha_k, the empirical coverage is the fraction of rows
    where y <= q_k (the cumulative coverage at that quantile level).
    Perfect calibration draws on the diagonal (y = x).
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    P = np.asarray(preds_NK, dtype=np.float64)
    if P.shape[0] == 0 or not np.any(_finite_rows(np.asarray(y_true, dtype=np.float64).ravel(), P)):
        return _no_rows_annotation("Empirical vs nominal coverage", int(P.shape[0]))
    row_ok = _finite_rows(y, P)
    y, P = y[row_ok], P[row_ok]
    a_arr = np.asarray(alphas, dtype=np.float64)
    K = a_arr.shape[0]
    emp = np.zeros(K)
    for k in range(K):
        emp[k] = float(np.mean(y <= P[:, k])) if y.size else float("nan")
    diag = a_arr.copy()
    dev = emp - a_arr
    w = int(np.nanargmax(np.abs(dev))) if np.any(np.isfinite(dev)) else 0
    return LinePanelSpec(
        x=a_arr,
        y=tuple([diag, emp]),
        series_labels=("perfect", "empirical"),
        # The axis labels already say the curve is empirical vs nominal coverage, so the title spends its width on
        # the statistics instead: repeating the axes pushed it to three wrapped lines.
        title=f"Reliability: worst gap {dev[w]:+.3f} at alpha={a_arr[w]:g} (empirical {emp[w]:.3f})",
        xlabel="Nominal alpha",
        ylabel="Empirical P(y <= q_alpha)",
        line_styles=(":", "-"),
        colors=("green", "steelblue"),
    )


def _pinball_by_alpha_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Pinball loss per alpha as a line plot. Lower = better."""
    from mlframe.metrics.quantile import pinball_loss_per_alpha
    P = np.asarray(preds_NK, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    if P.shape[0] == 0 or not np.any(_finite_rows(yt, P)):
        return _no_rows_annotation("Pinball loss by alpha", int(P.shape[0]))
    # Drop non-finite rows first, as the sibling panels do: one NaN prediction made the whole per-alpha mean NaN (audit 20-F17).
    _keep = _finite_rows(yt, P)
    losses_dict = pinball_loss_per_alpha(yt[_keep], P[_keep], alphas)
    a_arr = np.asarray(alphas, dtype=np.float64)
    # Index losses by column position: pinball_loss_per_alpha keys by float(alpha), so a
    # float-key lookup is fragile to representation drift; the dict is ordered by alpha column.
    losses = np.array(list(losses_dict.values()), dtype=np.float64)
    return LinePanelSpec(
        x=a_arr,
        y=losses,
        title=f"Pinball loss by alpha (mean={losses.mean():.4f})",
        xlabel="Alpha",
        ylabel="Pinball loss (lower is better)",
        line_styles=("-",),
        colors=("crimson",),
    )


def _interval_band_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Per-row prediction band: median line + filled lo..hi band, y_true as markers.

    Sorts the plotted rows by predicted median so the band reads left-to-right in
    score-rank order. On large datasets a RANDOM subsample of ``cap`` rows is taken
    (uniform, fixed seed) -- this is a representative draw, not the first-``cap`` rows.
    y_true is drawn as markers (not a connected line; an order-statistic line through
    randomly-sampled points is meaningless) so the operator sees how often the actual
    value leaves the band.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    P = np.asarray(preds_NK, dtype=np.float64)
    if P.shape[0] == 0 or not np.any(_finite_rows(np.asarray(y_true, dtype=np.float64).ravel(), P)):
        return _no_rows_annotation("Prediction intervals", int(P.shape[0]))
    a_arr = list(alphas)
    K = len(a_arr)

    # Pick lo/median/hi columns. Lo = first alpha; hi = last; median = closest to 0.5.
    lo_col = 0
    hi_col = K - 1
    median_col = min(range(K), key=lambda j: abs(a_arr[j] - 0.5))

    finite_idx = np.flatnonzero(_finite_rows(y, P))
    n = len(finite_idx)
    cap = 1000
    if n > cap:
        rng = np.random.default_rng(0)
        idx = finite_idx[rng.choice(n, size=cap, replace=False)]
    else:
        idx = finite_idx
    P_sub = P[idx]
    y_sub = y[idx]
    order = np.argsort(P_sub[:, median_col])
    P_sorted = P_sub[order]
    y_sorted = y_sub[order]
    x_axis = np.arange(P_sorted.shape[0], dtype=np.float64)

    return LinePanelSpec(
        x=x_axis,
        y=tuple([
            P_sorted[:, median_col],
            y_sorted,
        ]),
        series_labels=tuple([
            f"q_alpha={a_arr[median_col]:g} (median)",
            "y_true",
        ]),
        title=f"Prediction interval (random n={len(x_axis)}, sorted by median)",
        xlabel="Sample (sorted by predicted median)",
        ylabel="y / quantile",
        line_styles=("-", "markers"),
        colors=("darkblue", "darkorange"),
        band=(P_sorted[:, lo_col], P_sorted[:, hi_col]),
        band_color="steelblue",
        band_label=f"[q_{a_arr[lo_col]:g}, q_{a_arr[hi_col]:g}]",
    )


def _width_dist_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Histogram of interval widths (q_hi - q_lo).

    Uses the column-wise span (max - min across all alpha columns) for the width;
    that's the widest interval the model is committing to, and stays non-negative under crossing. Concentrated
    histogram = uniform sharpness; right-skewed = some inputs cause
    the model to widen drastically.
    """
    from mlframe.reporting.charts._sampling import prebin_histogram

    P = np.asarray(preds_NK, dtype=np.float64)
    if P.shape[0] == 0 or not np.any(_finite_rows(np.asarray(y_true, dtype=np.float64).ravel(), P)):
        return _no_rows_annotation("Interval width distribution", int(P.shape[0]))
    # Use the column-wise span (max - min across all alpha columns) rather than last-minus-first: under quantile
    # crossing the alphas are not monotone, so P[:, -1] - P[:, 0] can go negative and report nonsense widths.
    if P.ndim != 2 or P.shape[1] < 2:
        # With one level there is no interval: the "width" is a column minus itself, and the panel drew a spike at
        # zero that reads as a perfectly sharp model.
        return AnnotationPanelSpec(
            text=("Interval width undefined: an interval needs at least two quantile levels, and only " f"{P.shape[1] if P.ndim == 2 else 1} was supplied."),
            title="Interval width distribution",
        )
    widths = np.nanmax(P, axis=1) - np.nanmin(P, axis=1)
    # Degenerate: all rows have the same width (e.g. linear quantile
    # regressor that just adds a constant offset per alpha). numpy
    # raises ``Too many bins for data range`` when bins>=2 and
    # max==min. Clamp bins to a safe value -- numpy still emits a 1-bin
    # histogram which renders as a single bar (faithful representation).
    bins = int(min(30, max(1, np.ceil(np.log2(max(widths.size, 1)) + 1))))
    if widths.size and float(np.nanmax(widths)) == float(np.nanmin(widths)):
        bins = 1
    a_hi = f"{float(alphas[-1]):g}"
    a_lo = f"{float(alphas[0]):g}"
    mean_w = float(np.nanmean(widths)) if widths.size and np.isfinite(widths).any() else 0.0
    max_w = float(np.nanmax(widths)) if widths.size and np.isfinite(widths).any() else 0.0
    heights, centers, width = prebin_histogram(widths, bins, True)
    return HistogramPanelSpec(
        values=cast(np.ndarray, heights) if centers is not None else widths,
        bins=bins,
        bin_centers=centers,
        bin_width=width,
        # The xlabel carries the definition (max - min across the alpha columns), so the title keeps the numbers.
        title=f"Interval width q_{a_lo}..q_{a_hi} ({P.shape[1]} alphas): mean={mean_w:.3f}, max={max_w:.3f}",
        xlabel=f"max - min across the alpha columns (q_{a_lo}..q_{a_hi})",
        ylabel="Density",
        density=True,
    )


def _symmetric_interval_pairs(alphas) -> List[tuple]:
    """Symmetric (lo_col, hi_col, nominal_coverage) triples from an ascending alpha grid.

    Pairs alpha_j with alpha_{K-1-j} so the interval straddles the median; nominal coverage
    is alpha_hi - alpha_lo. The exact-median column (if K is odd) is skipped (zero-width).
    """
    a = np.asarray(alphas, dtype=np.float64)
    K = a.shape[0]
    pairs: List[tuple] = []
    for j in range(K // 2):
        lo, hi = j, K - 1 - j
        if hi <= lo:
            continue
        pairs.append((lo, hi, float(a[hi] - a[lo])))
    return pairs


def _wilson_ci(p_hat: float, n: int, z: float = 1.959963984540054):
    """Wilson score interval for a binomial proportion (95% by default, z=1.96).

    Robust at the extremes (coverage near 0 or 1) where the Wald interval leaves [0, 1].
    """
    if n <= 0:
        return p_hat, p_hat
    denom = 1.0 + z * z / n
    center = (p_hat + z * z / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def _coverage_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Empirical vs nominal interval coverage per symmetric quantile pair (R-5).

    For each nominal level (alpha_hi - alpha_lo) the empirical coverage is the fraction of
    rows inside [q_lo, q_hi]; a 95% Wilson band shows sampling uncertainty and the identity
    diagonal marks perfect calibration. A well-calibrated model lands on the diagonal; an
    overconfident (too-narrow) model sits BELOW it. Mean interval width per level rides on a
    secondary y-axis (a different unit than the [0,1] coverage), so sharpness reads directly.

    Perf: ~0.125s @2M / 9 alphas (cProfile); cost is the per-pair full-n boolean coverage
    reduction (already vectorised numpy) -- no actionable speedup at the panel scale.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    P = np.asarray(preds_NK, dtype=np.float64)
    row_ok = _finite_rows(y, P)
    y, P = y[row_ok], P[row_ok]
    n = y.shape[0]
    if n == 0:
        return _no_rows_annotation("Interval coverage", int(shape_of(preds_NK)[0]))
    pairs = _symmetric_interval_pairs(alphas)
    if not pairs:
        return AnnotationPanelSpec(
            text="Coverage skipped: needs >= 2 alphas straddling the median",
            title="Interval coverage (empirical vs nominal)",
        )
    nominal = np.array([p[2] for p in pairs], dtype=np.float64)
    empirical = np.empty(len(pairs), dtype=np.float64)
    ci_lo = np.empty(len(pairs), dtype=np.float64)
    ci_hi = np.empty(len(pairs), dtype=np.float64)
    widths = np.empty(len(pairs), dtype=np.float64)
    for i, (lo, hi, _nom) in enumerate(pairs):
        q_lo = P[:, lo]
        q_hi = P[:, hi]
        inside = (y >= q_lo) & (y <= q_hi)
        cov = float(inside.mean()) if n else 0.0
        empirical[i] = cov
        lo_ci, hi_ci = _wilson_ci(cov, n)
        ci_lo[i] = lo_ci
        ci_hi[i] = hi_ci
        widths[i] = float(np.mean(q_hi - q_lo))
    order = np.argsort(nominal)
    nominal = nominal[order]
    empirical = empirical[order]
    ci_lo = ci_lo[order]
    ci_hi = ci_hi[order]
    widths = widths[order]
    diag = nominal.copy()
    inside_ci = (nominal >= ci_lo) & (nominal <= ci_hi)
    dev = empirical - nominal
    w = int(np.argmax(np.abs(dev)))
    direction = "over-covers (intervals too wide)" if dev[w] > 0 else "under-covers (intervals too narrow)"
    verdict = (
        f"every nominal level sits inside its 95% CI (n={n:,})"
        if bool(np.all(inside_ci))
        else f"{int((~inside_ci).sum())} of {inside_ci.size} levels miss their 95% CI; worst at nominal "
        f"{nominal[w]:.2f}, empirical {empirical[w]:.3f} -- {direction}"
    )
    return LinePanelSpec(
        x=nominal,
        y=tuple([diag, empirical, widths]),
        series_labels=("perfect", "empirical", "mean interval width"),
        title=f"Interval coverage (empirical vs nominal): {verdict}",
        xlabel="Nominal coverage (alpha_hi - alpha_lo)",
        ylabel="Empirical coverage",
        line_styles=(":", "lines+markers", "lines+markers"),
        colors=("green", "steelblue", "darkorange"),
        band=(ci_lo, ci_hi),
        band_color="steelblue",
        band_label="95% Wilson CI",
        secondary_y=(False, False, True),
        secondary_ylabel="Mean interval width",
    )


def _pit_hist_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """PIT histogram. Uniform => calibrated.

    Requires K >= 3 alphas for interpolation; with K < 3 we emit an honest annotation
    placeholder rather than a fake [0.0] histogram (which read as a degenerate calibrated PIT).
    """
    from mlframe.metrics.quantile import pit_values
    from mlframe.reporting.charts._sampling import prebin_histogram

    if len(alphas) < 3:
        return AnnotationPanelSpec(
            text="PIT skipped: requires K >= 3 alphas to interpolate",
            title="PIT histogram",
        )
    pit = pit_values(y_true, preds_NK, alphas)
    pit = pit[np.isfinite(pit)]
    if pit.size == 0:
        return _no_rows_annotation("PIT histogram", int(shape_of(preds_NK)[0]))
    mean = float(pit.mean())
    from mlframe.calibration.quality import kolmogorov_smirnov_statistic
    ks = float(kolmogorov_smirnov_statistic(pit))
    heights, centers, width = prebin_histogram(pit, 20, True)
    return HistogramPanelSpec(
        values=cast(np.ndarray, heights) if centers is not None else pit,
        bins=20,
        bin_centers=centers,
        bin_width=width,
        title=(f"PIT histogram (uniform = calibrated; mean={mean:.3f}, KS-vs-uniform={ks:.4f} over {pit.size:,} rows)"),
        xlabel="PIT value",
        ylabel="Density",
        density=True,
    )


# ----------------------------------------------------------------------------
# Reliability extension (R-6)
# ----------------------------------------------------------------------------

# Cap on rows fed to the per-tau isotonic fit: O(n log n) sort dominates, and a
# 100k uniform subsample reproduces the recalibrated curve within plotting noise
# while keeping the panel sub-second at n>=1e6 (see _benchmarks/profile harness).
_ISOTONIC_FIT_CAP = 100_000
_RELIABILITY_GRID = 25

# The model-diagnostics CORP decompose is far heavier per row than the bare isotonic fit
# (~6 s/tau at 100k vs ~0.13 s for the reliability curve), so it gets a tighter cap. A 10k
# uniform draw reproduces the miscalibration / discrimination / uncertainty terms within ~1%
# of the full-n decomposition (verified vs n=5e5) while staying sub-second per tau.
_CORP_FIT_CAP = 10_000


def _isotonic_recalibrated_coverage(q_pred, indicator, grid):
    """Isotonic E[indicator | q_pred] evaluated on ``grid`` (clipped out-of-range).

    ``indicator`` is the 0/1 event ``y <= q_pred``; the isotonic fit gives the
    monotone-in-q_pred recalibrated coverage. For a calibrated tau-quantile this
    is ~tau across the whole predicted range.
    """
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(q_pred, indicator)
    return iso.predict(grid)


def _quantile_reliability_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Isotonic-recalibrated observed coverage vs predicted quantile, per tau (R-6).

    For each tau_k the recalibrated curve E[1(y<=q_k)|q_k] should sit on the
    horizontal tau_k line; sustained deviation is miscalibration at that level.
    Predictions that are constant within a tau (degenerate single-valued q_k)
    give a single point -- still plotted, just uninformative about shape.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    P = np.asarray(preds_NK, dtype=np.float64)
    if P.shape[0] == 0 or not np.any(_finite_rows(np.asarray(y_true, dtype=np.float64).ravel(), P)):
        return _no_rows_annotation("Quantile reliability", int(P.shape[0]))
    a_arr = np.asarray(alphas, dtype=np.float64)
    K = a_arr.shape[0]

    # Isotonic + np.quantile both need >=1 finite (y, q) row; empty or all-NaN inputs index OOB / raise in sklearn.
    row_ok = _finite_rows(y, P)
    if int(row_ok.sum()) < 2:
        return AnnotationPanelSpec(
            text="Quantile reliability skipped: needs >= 2 finite (y, q) rows",
            title="Quantile reliability (isotonic-recalibrated coverage vs tau)",
        )
    y = y[row_ok]
    P = P[row_ok]
    n = y.shape[0]

    if n > _ISOTONIC_FIT_CAP:
        rng = np.random.default_rng(0)
        sub = rng.choice(n, size=_ISOTONIC_FIT_CAP, replace=False)
        y = y[sub]
        P = P[sub]

    from mlframe.reporting.colors import line_color, line_style

    quantile_grid = np.linspace(0.02, 0.98, _RELIABILITY_GRID)
    curves: List[np.ndarray] = []
    nominal: List[np.ndarray] = []
    labels: List[str] = []
    styles: List[str] = []
    colors: List[str] = []
    for k in range(K):
        q_k = P[:, k]
        indicator = (y <= q_k).astype(np.float64)
        grid = np.quantile(q_k, quantile_grid)
        recall = _isotonic_recalibrated_coverage(q_k, indicator, grid)
        curves.append(recall)
        nominal.append(np.full(_RELIABILITY_GRID, float(a_arr[k])))
        labels.append(f"tau={a_arr[k]:g} (obs)")
        # Dash varies with the palette wrap so tau 0 and tau 10 stay separable once the colour repeats.
        styles.append("lines+markers" if line_style(k) == "-" else line_style(k))
        colors.append(line_color(k))
    # The per-tau nominal lines are reference levels sharing each obs curve's color; labelling all K floods the
    # legend (~2K entries cover the plot at K>=7). Label one as the dotted-reference key and blank the rest.
    for k in range(K):
        labels.append("nominal tau (dotted)" if k == 0 else "")
        styles.append(":")
        colors.append(line_color(k))
    x_axis = np.linspace(0.0, 1.0, _RELIABILITY_GRID)
    return LinePanelSpec(
        x=x_axis,
        y=tuple(curves + nominal),
        series_labels=tuple(labels),
        title="Quantile reliability (isotonic-recalibrated coverage vs tau)",
        xlabel="Predicted-quantile rank (low -> high)",
        ylabel="Recalibrated P(y <= q_tau)",
        line_styles=tuple(styles),
        colors=tuple(colors),
        legend_outside=True,
    )


def _pinball_decomp_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """CORP pinball-loss decomposition per tau, or plain mean pinball if unavailable (R-6).

    With ``model-diagnostics`` present this draws the additive
    ``miscalibration - discrimination + uncertainty`` bars per tau (a high
    miscalibration share is the actionable signal). Without it, falls back to a
    single mean-pinball bar per tau (complementing the line-plot PINBALL_BY_ALPHA).
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    P = np.asarray(preds_NK, dtype=np.float64)
    if P.shape[0] == 0 or not np.any(_finite_rows(np.asarray(y_true, dtype=np.float64).ravel(), P)):
        return _no_rows_annotation("Pinball loss decomposition", int(P.shape[0]))
    a_arr = np.asarray(alphas, dtype=np.float64)
    K = a_arr.shape[0]
    cats = tuple(f"{a_arr[k]:g}" for k in range(K))

    # Both the plain pinball and the CORP isotonic fit need finite (y, q) rows; non-finite raises in sklearn / NaN-poisons.
    row_ok = _finite_rows(y, P)
    y = y[row_ok]
    P = P[row_ok]
    n = y.shape[0]

    def _plain_pinball_bar() -> PanelSpec:
        """Bar chart of raw per-tau pinball loss, used as the fallback when the CORP isotonic decomposition can't run (no finite rows)."""
        if n == 0:
            return AnnotationPanelSpec(
                text="Pinball decomposition skipped: no finite (y, q) rows",
                title="Pinball by tau",
            )
        from mlframe.metrics.quantile import pinball_loss
        losses = np.array([pinball_loss(y, P[:, k], float(a_arr[k])) for k in range(K)], dtype=np.float64)
        return BarPanelSpec(
            categories=cats,
            values=losses,
            title=f"Mean pinball by tau (mean={losses.mean():.4f})",
            xlabel="tau",
            ylabel="Pinball loss (lower is better)",
            colors=("crimson",),
        )

    md = _model_diagnostics_decompose()
    # CORP decompose is an isotonic recalibration fit needing >=2 rows; on degenerate input it raises (out-of-range
    # recalibration) -- fall back to the plain pinball bar rather than crash the whole figure.
    if md is None or n < 2:
        return _plain_pinball_bar()

    decompose, PinballLoss = md
    # The CORP decompose is an isotonic recalibration fit with a heavy constant (~6 s/tau at 100k);
    # uncapped it costs ~243 s at n=1e6. Subsample to _CORP_FIT_CAP -- the decomposition is a
    # diagnostic estimate, faithful within ~1% on a uniform draw, and this keeps it sub-second/tau.
    if n > _CORP_FIT_CAP:
        rng = np.random.default_rng(0)
        sub = rng.choice(n, size=_CORP_FIT_CAP, replace=False)
        y = y[sub]
        P = P[sub]
    miscal = np.empty(K, dtype=np.float64)
    discr = np.empty(K, dtype=np.float64)
    uncert = np.empty(K, dtype=np.float64)
    try:
        for k in range(K):
            df = decompose(y, P[:, k], scoring_function=PinballLoss(level=float(a_arr[k])))
            miscal[k] = float(df["miscalibration"][0])
            discr[k] = float(df["discrimination"][0])
            uncert[k] = float(df["uncertainty"][0])
    except (ValueError, IndexError) as _exc:
        # Degenerate predictions push isotonic recalibration outside the scoring range; plain pinball still informs.
        logger.warning("_pinball_decomp_panel fell back to its default after %s", type(_exc).__name__)
        return _plain_pinball_bar()
    return BarPanelSpec(
        categories=cats,
        values=(miscal, discr, uncert),
        series_labels=("miscalibration", "discrimination", "uncertainty"),
        title="Pinball CORP decomposition by tau (score = miscal - discr + uncert)",
        xlabel="tau",
        ylabel="Loss component",
        colors=("crimson", "seagreen", "slategray"),
    )


def _quantile_crossing_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Adjacent-pair quantile-crossing violation rate (R-6).

    For each adjacent pair (tau_j < tau_{j+1}) the bar is the fraction of rows
    where q_{tau_j} > q_{tau_{j+1}} -- a monotonicity violation that independent
    quantile heads produce silently. The title surfaces the single worst pair's
    raw row count so a tiny-but-nonzero rate is not lost to rounding.
    """
    P = np.asarray(preds_NK, dtype=np.float64)
    a_arr = np.asarray(alphas, dtype=np.float64)
    K = a_arr.shape[0]
    if K < 2:
        return AnnotationPanelSpec(
            text="Quantile crossing skipped: needs >= 2 alphas",
            title="Quantile crossing (adjacent-pair violation rate)",
        )
    row_ok = np.all(np.isfinite(P), axis=1) if P.shape[0] else np.zeros(0, dtype=bool)
    n_dropped = int(P.shape[0] - int(row_ok.sum()))
    P = P[row_ok]
    n = P.shape[0]
    if n == 0:
        # Rate 0.0 over zero rows rendered as "0 rows, 0.000%" -- a clean bill of health issued from no data,
        # which is the single most misleading thing this panel can say. It exists to report crossings; with
        # nothing left to check it must say so.
        return AnnotationPanelSpec(
            text=(
                "Quantile crossing not checked: none of the "
                f"{n_dropped:,} supplied rows has a finite prediction at every tau, so there is no row on "
                "which adjacent quantiles could be compared."
            ),
            title="Quantile crossing (adjacent-pair violation rate)",
        )
    cats: List[str] = []
    rates = np.empty(K - 1, dtype=np.float64)
    counts = np.empty(K - 1, dtype=np.int64)
    for j in range(K - 1):
        viol = P[:, j] > P[:, j + 1]
        c = int(viol.sum())
        counts[j] = c
        rates[j] = (c / n) if n else 0.0
        cats.append(f"{a_arr[j]:g}>{a_arr[j + 1]:g}")
    worst = int(np.argmax(counts))
    dropped_note = f"; {n_dropped:,} rows dropped as non-finite" if n_dropped else ""
    title = f"Quantile crossing rate (worst {cats[worst]}: {counts[worst]:,} of {n:,} rows, " f"{rates[worst]:.3%}{dropped_note})"
    return BarPanelSpec(
        categories=tuple(cats),
        values=rates,
        title=title,
        xlabel="Adjacent tau pair",
        ylabel="Fraction of rows with q_lo > q_hi",
        colors=("indianred",),
        xtick_rotation=30.0,
    )


# ----------------------------------------------------------------------------
# Fan chart (probabilistic-forecast communication plot)
# ----------------------------------------------------------------------------

# Number of time buckets the x-axis is collapsed to before plotting. A fan chart communicates the
# SHAPE of the widening interval, not per-sample detail; 400 buckets reads as a smooth fan while
# bounding the plotted vertices regardless of n (a 1e6-row forecast collapses to <=400 per band edge).
_FAN_TIME_BUCKETS: int = 400


def _fan_chart_panel(y_true, preds_NK, alphas) -> PanelSpec:
    """Nested shaded quantile bands over time/index -- the probabilistic-forecast communication plot.

    The x-axis (sample index, taken as the forecast horizon) is collapsed into ``_FAN_TIME_BUCKETS``
    equal-population buckets; within each bucket every quantile column is averaged, so the fan is built
    from at most ``buckets`` vertices per band edge -- never the raw n points. Symmetric alpha pairs are
    drawn as nested bands (widest/lightest = outermost interval, narrowing and darkening toward the
    median line) so the operator reads the predictive interval widening with the horizon at a glance.
    """
    P = np.asarray(preds_NK, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64).ravel()
    a_arr = np.asarray(alphas, dtype=np.float64)
    K = a_arr.shape[0]
    # Non-finite rows are dropped first (as in every sibling panel): one NaN would make its whole bucket mean NaN (audit 38-F4).
    keep = _finite_rows(y, P) if P.ndim == 2 and y.shape[0] == P.shape[0] else np.ones(P.shape[0], dtype=bool)
    n_dropped = int(keep.size - keep.sum())
    pos = np.flatnonzero(keep).astype(np.float64)
    P, y = P[keep], y[keep]
    n = P.shape[0]
    if K < 2 or n < 2:
        return AnnotationPanelSpec(
            text="Fan chart skipped: needs >= 2 alphas and >= 2 rows",
            title="Fan chart (nested predictive-interval bands)",
        )

    median_col = int(min(range(K), key=lambda j: abs(a_arr[j] - 0.5)))
    n_buckets = min(_FAN_TIME_BUCKETS, n)
    # Equal-population buckets over the index: bincount-based per-bucket mean (one O(n) pass per column),
    # never a per-row python loop. ``which`` assigns each row to its horizon bucket.
    which = np.minimum((np.arange(n) * n_buckets) // n, n_buckets - 1).astype(np.int64)
    counts = np.bincount(which, minlength=n_buckets).astype(np.float64)
    counts_safe = np.where(counts > 0, counts, 1.0)
    x_axis = np.bincount(which, weights=pos, minlength=n_buckets) / counts_safe

    q_bucketed = np.empty((n_buckets, K), dtype=np.float64)
    for k in range(K):
        q_bucketed[:, k] = np.bincount(which, weights=P[:, k], minlength=n_buckets) / counts_safe
    y_bucketed = np.bincount(which, weights=y, minlength=n_buckets) / counts_safe

    # LinePanelSpec carries a single ``band`` (lower, upper); nested bands need one band per symmetric pair. The
    # OUTERMOST pair becomes the spec band (the widest envelope, so the shaded region is the full predictive
    # range), and the inner quantile edges overlay as faint lines so the nesting reads -- darkest at the median,
    # lightening outward.
    pairs = _symmetric_interval_pairs(alphas)
    median_path = q_bucketed[:, median_col]
    series: List[np.ndarray] = [median_path, y_bucketed]
    labels: List[str] = [f"median (tau={a_arr[median_col]:g})", "y_true (bucket mean)"]
    styles: List[str] = ["-", "markers"]
    series_colors: List[str] = ["darkblue", "black"]
    # `_symmetric_interval_pairs` returns widest-first, so pairs[0] is the OUTERMOST envelope and pairs[-1] the
    # narrowest. The filled band must be the outermost one -- taking pairs[-1] made the shaded region the NARROWEST
    # interval while the outermost edges were relegated to faint dotted lines, the exact inverse of the comment
    # above, and the band label then advertised "50%" for an alpha grid spanning 90%. A reader sizing risk off the
    # shaded envelope was reading an interval far tighter than the model actually predicts.
    inner = pairs[1:] if len(pairs) >= 2 else []
    for depth, (lo, hi, _nom) in enumerate(inner):
        # Darker gray for pairs nearer the median communicates the band nesting on backends that draw only the
        # single outermost filled band. `inner` runs outward-in, so nearer the median is a LARGER depth. Hex
        # grayscale so both backends accept it (plotly rejects matplotlib's bare "0.25" fractional-gray string).
        level = round(min(0.7, 0.25 + 0.12 * (len(inner) - 1 - depth)) * 255)
        gray = f"#{level:02x}{level:02x}{level:02x}"
        for c_idx in (lo, hi):
            series.append(q_bucketed[:, c_idx])
            labels.append(f"tau={a_arr[c_idx]:g}")
            styles.append(":")
            series_colors.append(gray)

    lo_col, hi_col, nom = pairs[0]
    return LinePanelSpec(
        x=x_axis,
        y=tuple(series),
        series_labels=tuple(labels),
        title=f"Fan chart (nested predictive intervals; {n_buckets} horizon buckets / {n:,} rows"
        + (f"; {n_dropped:,} non-finite rows dropped" if n_dropped else "")
        + ")",
        xlabel="Forecast horizon (sample index)",
        ylabel="y / quantile",
        line_styles=tuple(styles),
        colors=tuple(series_colors),
        band=(q_bucketed[:, lo_col], q_bucketed[:, hi_col]),
        band_color="steelblue",
        band_label=f"[q_{a_arr[lo_col]:g}, q_{a_arr[hi_col]:g}] ({nom:.0%})",
        x_is_time=False,
    )


# ----------------------------------------------------------------------------
# Token registry + composer
# ----------------------------------------------------------------------------


_TOKEN_BUILDERS: Dict[str, Callable] = {
    "RELIABILITY": _reliability_panel,
    "COVERAGE": _coverage_panel,
    "PINBALL_BY_ALPHA": _pinball_by_alpha_panel,
    "INTERVAL_BAND": _interval_band_panel,
    "WIDTH_DIST": _width_dist_panel,
    "PIT_HIST": _pit_hist_panel,
    "QUANTILE_RELIABILITY": _quantile_reliability_panel,
    "PINBALL_DECOMP": _pinball_decomp_panel,
    "QUANTILE_CROSSING": _quantile_crossing_panel,
    "FAN_CHART": _fan_chart_panel,
}

ALLOWED_QUANTILE_PANEL_TOKENS = frozenset(_TOKEN_BUILDERS)

# One sentence per token, joined for the tokens ACTUALLY rendered (see ``_captions.caption_for_tokens``). The
# figure-level caption used to describe the DEFAULT template, so a caller asking for a narrower mix read about
# panels that were not on their figure.
_TOKEN_CAPTIONS: Dict[str, str] = {
    "COVERAGE": ("The coverage panel checks the promise a quantile makes: the share of outcomes at or below the predicted q-th quantile should be q."),
    "FAN_CHART": ("The fan chart stacks the predicted quantiles over the observations, so widening bands mark where the model itself is uncertain."),
    "INTERVAL_BAND": (
        "The interval band shows one central prediction interval against the realised values; points outside it are the misses its nominal level allows."
    ),
    "PINBALL_BY_ALPHA": ("Pinball loss per alpha is the proper scoring rule for a quantile, so it, not coverage alone, is what ranks two quantile models."),
    "PINBALL_DECOMP": (
        "The pinball decomposition splits the loss into miscalibration, discrimination and uncertainty (CORP), which separates a fixable calibration error from a ranking weakness."
    ),
    "PIT_HIST": ("The PIT histogram is flat when the whole predicted distribution is calibrated, not just one quantile of it."),
    "QUANTILE_CROSSING": (
        "Quantile crossing is a structural defect: a higher quantile predicted below a lower one is not a distribution, and no amount of accuracy elsewhere excuses it."
    ),
    "QUANTILE_RELIABILITY": ("Quantile reliability plots nominal against empirical coverage; the diagonal is the promise and distance from it is the breach."),
    "RELIABILITY": ("The reliability curve maps predicted level to observed frequency; the diagonal is perfect."),
    "WIDTH_DIST": ("The interval-width distribution is the cost side of coverage: an interval wide enough to always contain the truth tells a reader nothing."),
}


DEFAULT_QUANTILE_PANELS: str = (
    "RELIABILITY COVERAGE PINBALL_BY_ALPHA INTERVAL_BAND WIDTH_DIST PIT_HIST " "QUANTILE_RELIABILITY PINBALL_DECOMP QUANTILE_CROSSING"
)


def compose_quantile_figure(
    y_true: Any,
    preds_NK: np.ndarray,
    alphas: Sequence[float],
    *,
    panels_template: str = DEFAULT_QUANTILE_PANELS,
    suptitle: str = "",
    max_cols: int = 2,
    cell_width: float = 7.5,
    cell_height: float = 4.8,
) -> FigureSpec:
    """Build a quantile-regression quality FigureSpec from a panel template.

    Inputs:
    - ``y_true``: 1-D ndarray of length N
    - ``preds_NK``: 2-D ndarray of shape (N, K) where K = len(alphas)
    - ``alphas``: ascending tuple of K floats in (0, 1)
    """
    y = np.asarray(y_true)
    P = np.asarray(preds_NK)
    if P.ndim != 2:
        raise ValueError(f"compose_quantile_figure requires 2-D preds_NK; " f"got shape {P.shape}")
    if P.shape[0] != y.shape[0]:
        raise ValueError(f"preds_NK.shape[0]={P.shape[0]} != len(y_true)={y.shape[0]}")
    if P.shape[1] != len(alphas):
        raise ValueError(f"preds_NK.shape[1]={P.shape[1]} != len(alphas)={len(alphas)}")
    a_arr = np.asarray(alphas, dtype=np.float64)
    if not np.all(np.isfinite(a_arr)) or (a_arr.size and (a_arr[0] <= 0.0 or a_arr[-1] >= 1.0)):
        raise ValueError(f"alphas must be finite and strictly inside (0, 1); got {list(alphas)}")
    if a_arr.size > 1 and not np.all(np.diff(a_arr) > 0.0):
        # Every interval-pairing, band and coverage helper below reads the grid positionally as ascending.
        # An unsorted grid does not fail there; it produces inverted bands and negative nominal coverages.
        raise ValueError(f"alphas must be strictly increasing; got {list(alphas)}")

    tokens = parse_panel_template(panels_template)
    unknown = [t for t in tokens if t not in _TOKEN_BUILDERS]
    if unknown:
        from mlframe.reporting.catalog import unknown_panel_tokens_message
        raise ValueError(unknown_panel_tokens_message("quantile_regression", "quantile", unknown))
    panels: List[PanelSpec] = [_TOKEN_BUILDERS[tok](y, P, alphas) for tok in tokens]
    grid = pack_panels(panels, max_cols=max_cols)
    n_rows = len(grid)
    n_cols = max_cols if grid else 0
    return FigureSpec(
        suptitle=suptitle,
        panels=grid,
        figsize=figsize_for_grid(
            n_rows, n_cols, cell_width=cell_width, cell_height=cell_height,
        ),
        caption=caption_for_tokens(
            "How to read: a quantile model makes a promise about frequency, so these panels check the promise and the cost of keeping it together.",
            tokens,
            _TOKEN_CAPTIONS,
        ),
    )


__all__ = [
    "ALLOWED_QUANTILE_PANEL_TOKENS",
    "DEFAULT_QUANTILE_PANELS",
    "compose_quantile_figure",
]
