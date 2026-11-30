"""Classification + calibration reports + ICE batch kernel for ``mlframe.metrics.core``.

Split out from ``core.py`` to keep that file below the 1k-line monolith
threshold. Behaviour preserved bit-for-bit; every moved symbol is
re-exported from ``core`` so existing
``from mlframe.metrics.core import format_classification_report`` (and
the other moved names) imports continue to work.

What lives here:
  - ``format_classification_report``
  - ``_compute_pr_recall_f1_metrics_seq`` / ``_par`` / ``compute_pr_recall_f1_metrics``
  - ``fast_calibration_report`` (heavy calibration / ICE report)
  - ``_batch_per_class_ice_kernel`` (njit kernel)
  - ``fast_ice_only``
  - ``predictions_time_instability``
"""
from __future__ import annotations

import logging
from typing import Any, NamedTuple, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
import numba

from .._numba_params import NUMBA_NJIT_PARAMS, _PARALLEL_REDUCTION_THRESHOLD
from mlframe.metrics.calibration import ICE_UNCOMPUTABLE
from mlframe.metrics.calibration.shared import DEFAULT_TITLE_METRICS_TOKENS, calibration_binning, render_title_metric_token, show_calibration_plot
from .._auc_per_group import (
    fast_aucs_per_group_optimized,
    compute_mean_aucs_per_group,
    group_sizes_of,
)
from mlframe.metrics.calibration.shared import (
    calibration_metrics_from_freqs,
    compute_brier_decomposition_debiased,
    compute_ece_and_brier_decomposition,
    compute_ece_brier_full_and_debiased,
    compute_ece_debiased,
    integral_calibration_error_from_metrics,
)
from .._log_loss_and_separation import fast_log_loss
# ``fast_brier_score_loss`` and ``fast_classification_report`` still live in
# core.py; we import lazily inside the function bodies to dodge the
# core <-> _classification_report import cycle that the eager form would
# trigger (core imports from this module to re-export, so a top-level
# ``from .core import ...`` here would deadlock during module init).

logger = logging.getLogger(__name__)


def format_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    nclasses: int = 2,
    digits: int = 4,
    target_names: Optional[Sequence] = None,
    zero_division: int = 0,
) -> str:
    """Drop-in replacement for ``sklearn.metrics.classification_report``.

    Computes precision / recall / f1 / support per class plus accuracy /
    macro-avg / weighted-avg via the @njit ``fast_classification_report``
    kernel and formats the result as the same fixed-width text block
    sklearn produces. Used by ``evaluation.py`` instead of sklearn's
    Python-side ``precision_recall_fscore_support`` + multilabel
    confusion-matrix machinery, which dominated 90 ms of every
    ``report_probabilistic_model_perf`` warm call (cProfile of fuzz
    combo c0014: 4 calls * 22ms each, 55 % of the warm 164ms suite cost
    after the GPU-probe cache landed).

    The numerics match sklearn's ``classification_report`` for the
    common single-label classification path; weighted/macro avg
    formulas mirror sklearn's exactly. The helper drops support for
    sklearn's multilabel-indicator input (use sklearn directly for that)
    and ``output_dict=True`` (use ``fast_classification_report`` for the
    raw arrays).

    MACRO-AVG CAVEAT (matches sklearn): this function calls ``fast_classification_report`` with its
    default ``macro_over_present=True`` -- macro avg is the UNWEIGHTED mean of the per-class
    precision / recall / f1 over only the classes actually PRESENT (support > 0) in ``y_true``. A
    class with zero support in this split does NOT contribute a ``zero_division`` value and does
    NOT deflate the macro mean -- this is what matches sklearn's ``classification_report``.
    (weighted avg is support-weighted, so absent classes get weight 0 either way and never move it.)
    """
    from ..core import fast_classification_report  # lazy: see import-cycle note at module top
    _hits, _misses, accuracy, _balanced_accuracy, supports, precisions, recalls, f1s, macro_averages, weighted_averages = (
        fast_classification_report(y_true, y_pred, nclasses=nclasses, zero_division=zero_division)
    )
    if target_names is None:
        target_names = [str(i) for i in range(nclasses)]

    n_total = int(supports.sum())
    label_width = max(len("weighted avg"), max((len(str(t)) for t in target_names), default=1))
    head = " " * (label_width + 2)
    head += f"{'precision':>{digits + 5}} {'recall':>{digits + 5}} {'f1-score':>{digits + 5}} {'support':>{digits + 6}}"
    lines = [head, ""]
    for i, name in enumerate(target_names):
        lines.append(
            f"{name!s:>{label_width}}  "
            f"{precisions[i]:>{digits + 5}.{digits}f} "
            f"{recalls[i]:>{digits + 5}.{digits}f} "
            f"{f1s[i]:>{digits + 5}.{digits}f} "
            f"{int(supports[i]):>{digits + 6}}"
        )
    lines.append("")
    lines.append(
        f"{'accuracy':>{label_width}}  " f"{'':>{digits + 5}} " f"{'':>{digits + 5}} " f"{accuracy:>{digits + 5}.{digits}f} " f"{n_total:>{digits + 6}}"
    )
    lines.append(
        f"{'macro avg':>{label_width}}  "
        f"{macro_averages[0]:>{digits + 5}.{digits}f} "
        f"{macro_averages[1]:>{digits + 5}.{digits}f} "
        f"{macro_averages[2]:>{digits + 5}.{digits}f} "
        f"{n_total:>{digits + 6}}"
    )
    lines.append(
        f"{'weighted avg':>{label_width}}  "
        f"{weighted_averages[0]:>{digits + 5}.{digits}f} "
        f"{weighted_averages[1]:>{digits + 5}.{digits}f} "
        f"{weighted_averages[2]:>{digits + 5}.{digits}f} "
        f"{n_total:>{digits + 6}}"
    )
    return "\n".join(lines) + "\n"


@numba.njit(**NUMBA_NJIT_PARAMS)
def _compute_pr_recall_f1_metrics_seq(y_true, y_pred):
    """Per-class TP/FP/FN scatter-accumulation for precision/recall/F1, serial (non-parallel) variant."""
    TP = 0
    FP = 0
    FN = 0

    # Calculate TP, FP, FN
    for i in range(len(y_true)):
        if y_true[i] == 1 and y_pred[i] == 1:
            TP += 1
        elif y_true[i] == 0 and y_pred[i] == 1:
            FP += 1
        elif y_true[i] == 1 and y_pred[i] == 0:
            FN += 1

    # Precision
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0

    # Recall
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    # F1 Score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


@numba.njit(**NUMBA_NJIT_PARAMS, parallel=True)
def _compute_pr_recall_f1_metrics_par(y_true, y_pred):
    """Parallel TP/FP/FN counters (numba auto-detects ``+=`` reductions).
    ~6× faster than seq at N=10M. Public wrapper auto-selects."""
    n = len(y_true)
    TP = 0
    FP = 0
    FN = 0
    for i in numba.prange(n):
        if y_true[i] == 1 and y_pred[i] == 1:
            TP += 1
        elif y_true[i] == 0 and y_pred[i] == 1:
            FP += 1
        elif y_true[i] == 1 and y_pred[i] == 0:
            FN += 1

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_pr_recall_f1_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[Any, Any, Any]:
    """Precision/Recall/F1 from binary predictions, auto seq/par.

    Sequential below N=100k (avoids thread spawn overhead); parallel
    above (~6× speedup at N=10M).
    """
    if len(y_true) >= _PARALLEL_REDUCTION_THRESHOLD:
        return cast(tuple[Any, Any, Any], _compute_pr_recall_f1_metrics_par(y_true, y_pred))
    return cast(tuple[Any, Any, Any], _compute_pr_recall_f1_metrics_seq(y_true, y_pred))


class CalibrationReport(NamedTuple):
    """Return type of :func:`fast_calibration_report`.

    A ``typing.NamedTuple`` so it is fully back-compatible with the historical flat 17-element positional tuple: it still
    unpacks positionally (``brier_loss, cal_mae, ... = fast_calibration_report(...)``) and indexes (``result[0]``), while
    also exposing every element as a named attribute (``result.brier_loss``). Field ORDER is load-bearing and MUST NOT
    change -- external callers rely on positional unpacking and indexing.
    """

    brier_loss: float
    calibration_mae: float
    calibration_std: float
    calibration_coverage: float
    ece: float
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    roc_auc: float
    pr_auc: float
    ice: float
    ll: Optional[float]
    precision: float
    recall: float
    f1: float
    metrics_string: str
    fig: Any


def _report_log_loss(y_true, y_pred) -> float:
    """Log loss with ONE eps for every model in a report, whatever dtype it emitted.

    ``fast_log_loss``'s default eps follows ``y_pred``'s dtype, so a confidently wrong row cost 15.9 for a model
    emitting float32 probabilities and 36.0 for a float64 one, and a report comparing the two ranked them partly on
    dtype. The per-group AUC beside it is row-weighted for the same reason of comparability (see
    ``compute_mean_aucs_per_group``): tiny groups scoring 1.0 by luck must not inflate it.
    """
    return fast_log_loss(y_true, np.asarray(y_pred, dtype=np.float64), eps=float(np.finfo(np.float64).eps))


def _title_token_extras(
    yt_int: np.ndarray, y_pred: np.ndarray, counts: tuple, brier_loss: float, ks_fused: Optional[float], auc_desc_order: Any
) -> tuple[float, float, float]:
    """``(KS, MCC, BSS)`` for the title tokens; each stays NaN when a degenerate input makes it undefined, so the render survives.

    KS is one argsort+scan: it was folded into the desc-order AUC walk (``fast_numba_aucs_with_ks``), so ``ks_fused`` is reused when present and a
    standalone ``ks_statistic`` runs only on the precomputed-AUC path (no fused KS there, and ``auc_desc_order`` is None too). MCC derives from the
    shared confusion counts.
    """
    from ._classification_extras import brier_skill_score_from_brier, ks_statistic, matthews_corrcoef_from_counts

    ks_val = mcc_val = bss_val = float("nan")
    try:
        ks_val = ks_fused if ks_fused is not None else ks_statistic(yt_int, y_pred, desc_order=auc_desc_order)
        mcc_val = matthews_corrcoef_from_counts(*counts)
        bss_val = brier_skill_score_from_brier(brier_loss, yt_int)
    except (ValueError, TypeError, FloatingPointError) as _ext_err:
        logger.warning("title-token extras (KS/MCC/BSS) skipped; those report values are NaN: %s", _ext_err)  # not DEBUG: a silent NaN in the title (audit 17-F15)
    return ks_val, mcc_val, bss_val


def _tuned_threshold_prf(tuned_threshold: Optional[float], title_metrics_tokens: Any, yt_int: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Precision / recall / F1 at the tuned threshold for the ``PRF_TUNED`` title token, NaN when the token is absent or the threshold is unusable."""
    if tuned_threshold is None or not np.isfinite(tuned_threshold) or "PRF_TUNED" not in title_metrics_tokens:
        return (np.nan, np.nan, np.nan)
    from ._classification_extras import _confusion_counts_binary_dispatch, precision_recall_f1_from_counts

    tp, fp, _tn, fn = _confusion_counts_binary_dispatch(yt_int, y_pred >= tuned_threshold)
    return precision_recall_f1_from_counts(tp, fp, fn)


def _degenerate_calibration_report() -> "CalibrationReport":
    """Empty / all-non-finite input: degenerate metrics, no crash.

    roc_auc is PINNED at 0.5 here (the no-skill / coin-flip AUC) and precision/recall/f1 at 0.0.
    On a rare-event target whose split happens to be single-class (no positives, or no negatives)
    the ranking AUC is genuinely undefined; the 0.5 pin is a neutral placeholder, NOT a measured
    score -- treat a 0.5 from this path as "AUC not computable on this split", not as a real
    random-ranking result. The same holds for every other number here: Brier, calibration MAE / std, ECE, reliability and
    log-loss of 1.0 are worst-case placeholders, not measurements. They are kept numeric because report consumers (plots,
    threshold search, string builders) expect finite floats; the empty ``metrics_string`` is what marks the report as degenerate.
    """
    return CalibrationReport(
        1.0, 1.0, 1.0, 0.0,            # brier, cal_mae, cal_std, cal_cov
        1.0, 1.0, 0.0, 0.0,            # ece, rel, res, unc
        0.5, 0.0, ICE_UNCOMPUTABLE, 1.0, 0.0, 0.0, 0.0,  # roc, pr, ice (17-F9), ll, precision, recall, f1
        "", None,                      # metrics_string, fig
    )


def _drop_nonfinite_probs(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Drop non-finite scores (and their labels) before binning; returns ``(y_true, y_pred)``, or None when every probability was non-finite."""
    # NaN / inf pre-mask. The preds path is NaN-guarded upstream (argmax_classes_safe)
    # but the probs path is not, and floor(nan) under numba (boundscheck off) yields an
    # undefined index -> out-of-bounds write in the binning kernel (silent corruption).
    # Drop non-finite scores here (cheap vectorized check, house "fastmath + Python NaN-gate"
    # pattern) so the whole report runs on finite data; log the dropped count once.
    _y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    _finite_mask = np.isfinite(_y_pred_arr)
    if not _finite_mask.all():
        _n_dropped = int((~_finite_mask).sum())
        logger.warning(
            "fast_calibration_report: dropped %d/%d non-finite probabilities before binning.",
            _n_dropped, len(_y_pred_arr),
        )
        y_pred = _y_pred_arr[_finite_mask]
        y_true = np.asarray(y_true)[_finite_mask]
        if len(y_true) == 0:
            logger.warning("fast_calibration_report: all probabilities were non-finite; skipping calibration.")
            return None
    return y_true, y_pred


def _ece_brier_decomposition(y_true: np.ndarray, y_pred: np.ndarray, nbins: int, ece_debiased: bool, brier_debiased: bool) -> Tuple[float, float, float, float]:
    """ECE plus Brier reliability/resolution/uncertainty, bias-corrected per the two flags; returns ``(ece, reliability, resolution, uncertainty)``."""
    # Always compute ECE + Brier decomposition. The ECE here re-bins on the FIXED [0, 1] equal-width grid (the kernel re-bins internally so it
    # can capture per-bin pred_means, which fast_calibration_binning doesn't expose). CMAEW uses the data-span grid, so this ECE and CMAEW
    # partition the data differently; the two are not on the same bin grid (audit 17-F11, corrected comment). Cost is one short pass.
    #
    # Headline ECE/Brier default to the bias-corrected estimators (ece_debiased / brier_debiased): the plug-in
    # binned ECE/REL positively overstate miscalibration by the per-bin Bernoulli sampling noise (a perfectly
    # calibrated model reports a spurious positive value growing with nbins). compute_ece_debiased /
    # compute_brier_decomposition_debiased subtract that noise floor (Kumar et al. NeurIPS 2019; Broecker 2009);
    # bench_ece_debiased / bench_brier_decomp_debiased show they more than halve the bias-vs-truth on calibrated
    # scenarios. brier debiasing subtracts Var(acc_b) from BOTH REL and RES, so REL-RES, UNC and BinnedBrier are
    # all preserved exactly (Murphy identity still holds). Set ece_debiased / brier_debiased False for the legacy
    # plug-in values.
    #
    # When both debiased flags are on (the default), the plug-in decomposition + both debiased estimators share
    # the IDENTICAL counts/pred_sum/true_sum binning histogram -- so compute_ece_brier_full_and_debiased bins ONCE
    # and emits every reduction (bit-identical to three separate kernels by construction; ~2.7-3x faster, see
    # bench_fused_ece_brier_calibration). The split-kernel path stays for the opt-out combinations.
    if ece_debiased and brier_debiased:
        (
            _ece_plugin, _rel_plugin, _res_plugin, brier_uncertainty, _brier_binned_plugin,
            ece, brier_reliability, brier_resolution, _brier_binned,
        ) = compute_ece_brier_full_and_debiased(y_true=y_true, y_pred=y_pred, nbins=nbins)
    else:
        ece, brier_reliability, brier_resolution, brier_uncertainty, _brier_binned = compute_ece_and_brier_decomposition(
            y_true=y_true, y_pred=y_pred, nbins=nbins,
        )
        if ece_debiased:
            ece = compute_ece_debiased(y_true=y_true, y_pred=y_pred, nbins=nbins)
        if brier_debiased:
            brier_reliability, brier_resolution, brier_uncertainty, _brier_binned = compute_brier_decomposition_debiased(
                y_true=y_true, y_pred=y_pred, nbins=nbins,
            )
    return ece, brier_reliability, brier_resolution, brier_uncertainty


def _render_title_fragments(title_metrics_tokens: Sequence[str], ndigits: int, ice: float, brier_loss: float, ece: float, brier_reliability: float, brier_resolution: float, brier_uncertainty: float, calibration_mae: float, calibration_std: float, use_weights: bool, calibration_coverage: float, nbins: int, ll: Optional[float], max_hits: int, min_hits: int, roc_auc: float, mean_group_roc_auc: Optional[float], pr_auc: float, mean_group_pr_auc: Optional[float], precision: float, recall: float, f1: float, ks_val: Any, mcc_val: Any, bss_val: Any, binary_threshold: float, tuned_threshold: Optional[float], tuned_prf: Any) -> str:
    """Render each requested title token and join the non-empty fragments into the single metrics string."""
    fragments = []
    for token in title_metrics_tokens:
        rendered = render_title_metric_token(
            token,
            ndigits=ndigits,
            ice=ice,
            brier_loss=brier_loss,
            ece=ece,
            brier_reliability=brier_reliability,
            brier_resolution=brier_resolution,
            brier_uncertainty=brier_uncertainty,
            calibration_mae=calibration_mae,
            calibration_std=calibration_std,
            use_weights=use_weights,
            calibration_coverage=calibration_coverage,
            nbins=nbins,
            ll=ll,
            max_hits=int(max_hits),
            min_hits=int(min_hits),
            roc_auc=roc_auc,
            mean_group_roc_auc=mean_group_roc_auc,
            pr_auc=pr_auc,
            mean_group_pr_auc=mean_group_pr_auc,
            precision=precision,
            recall=recall,
            f1=f1,
            ks=ks_val, mcc=mcc_val, bss=bss_val,
            binary_threshold=binary_threshold,
            tuned_threshold=tuned_threshold, tuned_precision=tuned_prf[0], tuned_recall=tuned_prf[1], tuned_f1=tuned_prf[2],
        )
        if rendered:
            fragments.append(rendered)

    # One string, no hard break. The break that used to be forced after ``LL=`` predates the renderers
    # measuring text: it split the headline at a fixed point regardless of how wide the figure was, so a wide
    # figure got two short ragged lines instead of one full-width one. The renderers now wrap to the real
    # canvas width, which is the only place that knows where the line actually has to end.
    return ", ".join(fragments)


def _render_calibration_plot(freqs_predicted: np.ndarray, freqs_true: np.ndarray, hits: np.ndarray, metrics_string: str, title: str, show_plots: bool, plot_file: str, plot_outputs: Optional[str], base_path: Optional[str], figsize: tuple, backend: str, show_prob_histogram: bool, prob_histogram_yscale: str, show_inline_population_labels: bool, reliability_show_ci: bool, reliability_smoothed: bool, y_pred: np.ndarray, y_true: np.ndarray, dpi: Optional[int]) -> Any:
    """Build the calibration figure (or None when nothing consumes a plot)."""
    fig = None

    _dsl_render = bool(plot_outputs and base_path)
    if plot_file or show_plots or _dsl_render:

        plot_title = metrics_string

        if title:
            plot_title = title.strip() + "\n" + plot_title

        fig = show_calibration_plot(
            freqs_predicted=freqs_predicted,
            freqs_true=freqs_true,
            hits=hits,
            plot_title=plot_title,
            show_plots=show_plots,
            plot_file=plot_file,
            plot_outputs=plot_outputs,
            base_path=base_path,
            figsize=figsize,
            backend=backend,
            show_prob_histogram=show_prob_histogram,
            prob_histogram_yscale=prob_histogram_yscale,
            show_inline_population_labels=show_inline_population_labels,
            show_wilson_ci=reliability_show_ci,
            reliability_smoothed=reliability_smoothed,
            raw_probs=y_pred,
            raw_labels=y_true,
            dpi=dpi,
        )
    return fig


def fast_calibration_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    nbins: int = 10,
    ece_debiased: bool = True,
    brier_debiased: bool = True,
    show_plots: bool = True,
    #
    title_metrics_tokens: Sequence[str] = DEFAULT_TITLE_METRICS_TOKENS,
    show_prob_histogram: bool = True,
    prob_histogram_yscale: str = "auto",
    show_inline_population_labels: bool = True,
    binning_strategy: str = "auto",
    reliability_show_ci: bool = True,
    reliability_smoothed: bool = False,
    #
    plot_file: str = "",
    plot_outputs: Optional[str] = None,
    base_path: Optional[str] = None,
    figsize: tuple = (15, 6),
    ndigits: int = 3,
    backend: str = "matplotlib",
    title: str = "",
    use_weights: bool = True,
    verbose: bool = False,
    group_ids: Optional[np.ndarray] = None,
    binary_threshold: float = 0.5,
    tuned_threshold: Optional[float] = None,
    _precomputed_aucs: Optional[Tuple[float, float]] = None,
    dpi: Optional[int] = None,
    **ice_kwargs,
) -> "CalibrationReport":
    """Bins predictions, then computes regresison-like error metrics between desired and real binned probs.
    Input arrays y_true and y_pred are 1d.

    ``_precomputed_aucs`` is an internal escape hatch for callers that
    have already batch-computed (roc_auc, pr_auc) on GPU across multiple
    classes (see ``compute_batch_aucs``). When supplied AND
    ``group_ids is None``, the per-call ``fast_aucs_per_group_optimized``
    is skipped and the precomputed values are used. Reserved for use by
    the multiclass dispatcher in ``report_probabilistic_model_perf`` --
    other callers should let this default to None.

    Title composition is controlled by ``title_metrics_tokens`` (an ordered tuple
    of token names). ECE and Brier decomposition (REL/RES/UNC) are always
    computed and returned regardless of which tokens render. The 9 historical
    ``show_*_in_title`` booleans were collapsed into this one parameter so
    callers get explicit control over both metric selection AND order.
    Validation lives in ReportingConfig (training/configs.py); see the
    ``TITLE_METRIC_TOKENS`` frozenset for the complete grammar.

    ``reliability_show_ci`` (default on) renders the per-bin Wilson CI band on the
    reliability diagram; set False to suppress it (the toggle reaches the chart via
    ``show_calibration_plot`` -> ``build_calibration_spec(show_wilson_ci=...)``).

    ``reliability_smoothed`` (default OFF) overlays a binning-free smoothed isotonic reliability curve. The raw per-row
    ``(y_pred, y_true)`` arrays this function already holds (post finite-mask) are forwarded as views to
    ``show_calibration_plot`` -> ``build_calibration_spec(raw_probs=, raw_labels=)``; the smoother subsamples internally
    so no extra full-n copy is made. The overlay rides the DSL render path only; the legacy inline path is unaffected.
    """

    from ..core import fast_brier_score_loss  # lazy: import-cycle, see module top

    if backend not in ("plotly", "matplotlib"):
        raise ValueError(f"backend must be 'plotly' or 'matplotlib'; got {backend!r}.")

    if len(y_true) == 0:
        return _degenerate_calibration_report()

    if group_ids is not None:
        # 34-F2: group_ids must follow the same finite-probability mask as y_true / y_pred, else the per-group AUC kernel sees mismatched lengths.
        _keep = np.isfinite(np.asarray(y_pred, dtype=np.float64))
        _gids = np.asarray(group_ids)
        if not _keep.all() and len(_gids) == len(_keep):
            group_ids = _gids[_keep]
    _filtered = _drop_nonfinite_probs(y_true, y_pred)
    if _filtered is None:
        return _degenerate_calibration_report()
    y_true, y_pred = _filtered

    brier_loss = fast_brier_score_loss(y_true=y_true, y_prob=y_pred)

    freqs_predicted, freqs_true, hits = calibration_binning(
        y_true=y_true, y_pred=y_pred, nbins=nbins, strategy=binning_strategy,
    )
    if verbose:
        logger.debug("freqs_predicted=%s", freqs_predicted)
        logger.debug("freqs_true=%s", freqs_true)
    min_hits, max_hits = (np.min(hits), np.max(hits)) if len(hits) > 0 else (0, 0)
    calibration_mae, calibration_std, calibration_coverage = calibration_metrics_from_freqs(
        freqs_predicted=freqs_predicted, freqs_true=freqs_true, hits=hits, nbins=nbins, use_weights=use_weights
    )

    ece, brier_reliability, brier_resolution, brier_uncertainty = _ece_brier_decomposition(y_true, y_pred, nbins, ece_debiased, brier_debiased)

    _auc_desc_order = None
    _ks_fused = None
    if _precomputed_aucs is not None and group_ids is None:
        roc_auc, pr_auc = _precomputed_aucs
        group_aucs = {}
    else:
        roc_auc, pr_auc, group_aucs, _auc_desc_order, _ks_fused = fast_aucs_per_group_optimized(
            y_true=y_true, y_score=y_pred, group_ids=group_ids, return_order=True, return_ks=True
        )
    mean_group_roc_auc, mean_group_pr_auc = compute_mean_aucs_per_group(group_aucs, group_sizes=group_sizes_of(group_ids)) if group_aucs else (None, None)

    ice = integral_calibration_error_from_metrics(
        calibration_mae=calibration_mae,
        calibration_std=calibration_std,
        calibration_coverage=calibration_coverage,
        brier_loss=brier_loss,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        **ice_kwargs,
    )

    # Use fast numba version (returns nan for single-class data)
    ll: Optional[float] = _report_log_loss(y_true, y_pred)
    if ll is not None and np.isnan(ll):
        ll = None

    _y_pred_thr = y_pred >= binary_threshold

    # Single binary confusion-counts pass over (y_true, _y_pred_thr) feeds BOTH the precision/recall/f1 family and MCC -- previously two independent
    # full-n scans over the identical arrays. P/R/F1/MCC are pure closed forms on the same (TP, FP, TN, FN), so deriving them is bit-identical.
    from ._classification_extras import _confusion_counts_binary_dispatch, precision_recall_f1_from_counts

    _yt_int = np.asarray(y_true).astype(np.int64, copy=False)
    _tp, _fp, _tn, _fn = _confusion_counts_binary_dispatch(_yt_int, _y_pred_thr)
    precision, recall, f1 = precision_recall_f1_from_counts(_tp, _fp, _fn)
    ks_val, mcc_val, bss_val = _title_token_extras(_yt_int, y_pred, (_tp, _fp, _tn, _fn), brier_loss, _ks_fused, _auc_desc_order)
    tuned_prf = _tuned_threshold_prf(tuned_threshold, title_metrics_tokens, _yt_int, y_pred)

    metrics_string = _render_title_fragments(title_metrics_tokens, ndigits, ice, brier_loss, ece, brier_reliability, brier_resolution, brier_uncertainty, calibration_mae, calibration_std, use_weights, calibration_coverage, nbins, ll, int(max_hits), int(min_hits), roc_auc, mean_group_roc_auc, pr_auc, mean_group_pr_auc, precision, recall, f1, ks_val, mcc_val, bss_val, binary_threshold, tuned_threshold, tuned_prf)

    fig = _render_calibration_plot(freqs_predicted, freqs_true, hits, metrics_string, title, show_plots, plot_file, plot_outputs, base_path, figsize, backend, show_prob_histogram, prob_histogram_yscale, show_inline_population_labels, reliability_show_ci, reliability_smoothed, y_pred, y_true, dpi)

    return CalibrationReport(
        brier_loss, calibration_mae, calibration_std, calibration_coverage,
        ece, brier_reliability, brier_resolution, brier_uncertainty,
        roc_auc, pr_auc, ice, ll, precision, recall, f1,
        metrics_string, fig,
    )


# Batched per-class ICE njit kernel + its serial/parallel dispatch: carved into ._ice_kernel (this
# file was nearing the 1k-LOC monolith threshold, CLAUDE.md's "Monolith split via re-export"). Every
# moved name is re-exported here so existing `from ._classification_report import
# _batch_per_class_ice_kernel` (and its siblings) call sites are unaffected.
from ._ice_kernel import (  # noqa: F401 -- re-exported for existing call sites, not used directly here
    _batch_per_class_ice_kernel,
    _batch_per_class_ice_kernel_serial,
    _ice_kernel_dispatch,
    _ice_kernel_fallback_choice,
    _ICE_KERNEL_PARALLELISM_SPEC,
    _make_ice_kernel_inputs,
    _run_ice_kernel_sweep,
)


def fast_ice_only(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    nbins: int = 10,
    use_weights: bool = True,
    binning_strategy: str = "auto",
    **ice_kwargs,
) -> float:
    """Compute only the ICE scalar from y_true/y_pred, skipping the
    log_loss / precision-recall-f1 / title / plotting work that
    ``fast_calibration_report`` does for its reporting callers.

    Equivalent to ``fast_calibration_report(...).ice`` on the same ``binning_strategy``; used by the fairness fan-out hot
    path -- verified 1.1-1.7x faster per call (bench_ice_only.py, 2026-04-19).

    ``binning_strategy`` defaults to ``"auto"``, the report's own default, because it used to be pinned to ``"uniform"``
    while the report resolved ``"auto"`` to quantile bins below a 10% base rate: the same predictions then scored -0.294
    here and -0.313 in the report that called this "bit-exact", and two folds either side of 10% prevalence were scored
    on different partitions. Pass ``"uniform"`` explicitly for the cheapest path when the caller does not need to match
    a report.
    """
    from ..core import fast_brier_score_loss  # lazy: import-cycle, see module top
    if len(y_true) == 0:
        return ICE_UNCOMPUTABLE  # worst-case sentinel, not 1.0: a real model's ICE can exceed 1.0 (17-F9)
    brier_loss = fast_brier_score_loss(y_true=y_true, y_prob=y_pred)
    freqs_predicted, freqs_true, hits = calibration_binning(y_true=y_true, y_pred=y_pred, nbins=nbins, strategy=binning_strategy)
    cal_mae, cal_std, cal_cov = calibration_metrics_from_freqs(
        freqs_predicted=freqs_predicted, freqs_true=freqs_true, hits=hits, nbins=nbins, use_weights=use_weights,
    )
    roc_auc, pr_auc, _ = fast_aucs_per_group_optimized(y_true=y_true, y_score=y_pred, group_ids=None)
    return float(integral_calibration_error_from_metrics(
        calibration_mae=cal_mae, calibration_std=cal_std, calibration_coverage=cal_cov,
        brier_loss=brier_loss, roc_auc=roc_auc, pr_auc=pr_auc, **ice_kwargs,
    ))


def predictions_time_instability(preds: pd.Series) -> float:
    """Computes how stable are true values or predictions over time.
    It's hard to use predictions that change upside down from point to point.
    For binary classification instability ranges from 0 to 1, for regression from 0 to any value depending on the target stats.
    """
    return float(np.abs(np.diff(preds)).mean())
