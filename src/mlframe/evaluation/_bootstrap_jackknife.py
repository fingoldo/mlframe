"""Jackknife estimators + the BCa/percentile CI reducer for ``bootstrap.py``.

Split out from ``bootstrap.py`` to keep that file below the 1k-line monolith threshold (the five
jackknife/CI helpers below run to ~240 lines together, including their algorithmic-derivation
docstrings). Behaviour preserved bit-for-bit; every name is re-exported from ``bootstrap`` so existing
imports (``from mlframe.evaluation.bootstrap import ...``) continue to work.

Contents: ``_ci_from_samples`` (percentile / BCa reduction of a bootstrap distribution) and the four
leave-one-out jackknife estimators that feed its BCa acceleration term -- the generic O(n * max_n) gather
form (``_jackknife_metric`` / ``_jackknife_metric_idx``) plus the O(n) / O(n log n) closed-form fast paths
for mean-decomposable metrics (``_jackknife_mean_metric``) and ROC-AUC (``_jackknife_auc``).
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

# iter417: bind math.isfinite for the per-iter scalar check (see bootstrap.py's own copy of this
# rationale). np.isfinite on a single Python float pays the full numpy dispatcher (~1.0us / call); the
# C-implemented math.isfinite is 7.5x faster (0.13us / call).
import math
from mlframe.utils.log_throttle import log_throttle

_isfinite = math.isfinite


def _apply_degraded_rule(samples: np.ndarray, n_failed: int, n_bootstrap: int, lo: float, hi: float) -> tuple[float, float, bool]:
    """Widen ``(lo, hi)`` to the full surviving range when more than a quarter of the resamples failed; returns ``(lo, hi, degraded)``.

    Shared by ``bootstrap_metrics`` and the fused binary bundle so both apply one rule (audit 03-F14): too few surviving resamples make a
    percentile/BCa band over them misleadingly narrow.
    """
    degraded = n_failed > n_bootstrap // 4
    if degraded:
        return float(np.min(samples)), float(np.max(samples)), True
    return lo, hi, False


def _ci_from_samples(
    samples: np.ndarray,
    point: float,
    alpha: float,
    method: str,
    jackknife: Optional[np.ndarray] = None,
    n_total: Optional[int] = None,
) -> tuple[float, float]:
    """Reduce a bootstrap distribution to a (lo, hi) CI by percentile or BCa.

    ``method="percentile"`` is the plain Efron percentile interval (symmetric, fast). ``method="bca"`` is the
    bias-corrected and accelerated interval (Efron 1987): it shifts the percentile cut-points to correct for
    (a) median bias of the bootstrap distribution relative to the point estimate (``z0``) and (b) skew of the
    sampling distribution (``acceleration`` from the jackknife). On skewed / bounded metrics (AUC near 1.0,
    Pearson r) percentile silently UNDER-COVERS; BCa recovers close-to-nominal coverage. When the BCa inputs
    are degenerate (no jackknife, all-equal samples, non-finite z0/a) BCa gracefully falls back to percentile.

    ``n_total`` is the full sample size. When the jackknife was sub-sampled to ``m < n_total`` points, the
    acceleration (``sum d^3 / (6 sum d^2 ^1.5)`` scales as ``m^-1/2``) is rescaled by ``sqrt(m / n_total)`` so it
    estimates the full-sample value instead of being inflated by ``sqrt(n / m)``.
    """
    lo_pct = (alpha / 2.0) * 100.0
    hi_pct = (1.0 - alpha / 2.0) * 100.0

    def _pct_pair(p_lo: float, p_hi: float) -> tuple[float, float]:
        """Fetch both percentile cut-points from ``samples`` in a single ``np.percentile`` call (see rationale below)."""
        # CPX24: one np.percentile call over the [lo, hi] vector instead of two
        # separate calls. Each np.percentile internally np.partition's the array;
        # two calls partition the SAME samples twice. The vectorised single call
        # partitions once and is BIT-IDENTICAL (==) to the two scalar calls
        # (verified across n=1k-10k). Pure post-processing of the CI cut-points,
        # no RNG touched -- the resample draws are already complete here.
        both = np.percentile(samples, [p_lo, p_hi])
        return float(both[0]), float(both[1])

    if method != "bca":
        return _pct_pair(lo_pct, hi_pct)

    n_s = samples.shape[0]
    # z0: bias correction = inverse-normal of the fraction of resamples below the point estimate.
    # Resamples equal to the point estimate (discrete metrics: AUC on small n, accuracy) count half, otherwise z0 is biased downward.
    n_below = int(np.count_nonzero(samples < point))
    n_equal = int(np.count_nonzero(samples == point))
    below_frac = (n_below + 0.5 * n_equal) / n_s
    if below_frac <= 0.0 or below_frac >= 1.0:
        return _pct_pair(lo_pct, hi_pct)
    z0 = stats.norm.ppf(below_frac)

    # a: acceleration from the jackknife skew of the metric (Efron 1987 eq 6.6). No jackknife -> percentile.
    if jackknife is None or jackknife.shape[0] < 3:
        return _pct_pair(lo_pct, hi_pct)
    jk_mean = jackknife.mean()
    diffs = jk_mean - jackknife
    denom = 6.0 * (np.sum(diffs**2) ** 1.5)
    if denom == 0.0 or not np.isfinite(denom):
        return _pct_pair(lo_pct, hi_pct)
    a = float(np.sum(diffs**3) / denom)
    if n_total is not None and n_total > jackknife.shape[0]:
        a *= math.sqrt(jackknife.shape[0] / float(n_total))

    z_lo = stats.norm.ppf(alpha / 2.0)
    z_hi = stats.norm.ppf(1.0 - alpha / 2.0)
    a_lo = stats.norm.cdf(z0 + (z0 + z_lo) / (1.0 - a * (z0 + z_lo)))
    a_hi = stats.norm.cdf(z0 + (z0 + z_hi) / (1.0 - a * (z0 + z_hi)))
    if not (np.isfinite(a_lo) and np.isfinite(a_hi)) or a_lo >= a_hi:
        return _pct_pair(lo_pct, hi_pct)
    return _pct_pair(a_lo * 100.0, a_hi * 100.0)


def _jackknife_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    max_n: int = 2000,
) -> Optional[np.ndarray]:
    """Leave-one-out jackknife of ``metric_fn`` for the BCa acceleration term.

    Returns the ``(n,)`` leave-one-out metric values, or ``None`` if the jackknife is infeasible. For n > ``max_n``
    the full LOO is O(n^2) in metric calls, so we sub-sample to a deterministic stride of ``max_n`` rows -- the
    acceleration estimate is a low-order skew summary and tolerates sub-sampling far better than the percentile
    cut-points themselves. Failed / non-finite LOO evaluations are dropped.
    """
    n = y_true.shape[0]
    if n < 3:
        return None
    if n <= max_n:
        sel = np.arange(n)
    else:
        sel = np.linspace(0, n - 1, max_n).astype(np.int64)
    out = np.empty(sel.shape[0], dtype=np.float64)
    w = 0
    # Two-slice concatenation instead of a full-``n`` boolean mask + fancy-index gather: masking pays an
    # O(n) predicate build, an O(n) nonzero scan (numpy's boolean-index gather resolves the mask to
    # positions first), and an O(n-1) gather -- three passes over the row range EVERY LOO iteration.
    # ``concatenate([:i], [i+1:])`` is a single O(n-1) memcpy, no predicate/nonzero pass, and preserves
    # the identical row order (everything before i, then everything after i -- exactly what the mask
    # produced), so the metric sees bit-identical inputs. At n=2M / max_n=2000 the mask path re-scans the
    # full 2M-row range on every one of 2000 iterations (~4e9 element touches from the scan alone); this
    # drops to one memcpy pass per iteration.
    dropped = 0
    for i in sel:
        idx = int(i)
        y_true_loo = np.concatenate((y_true[:idx], y_true[idx + 1 :]))
        y_pred_loo = np.concatenate((y_pred[:idx], y_pred[idx + 1 :]))
        try:
            v = float(metric_fn(y_true_loo, y_pred_loo))
        except Exception as exc:
            logger.debug("jackknife LOO metric failed at i=%d: %r", idx, exc, exc_info=True)
            dropped += 1
            continue
        if not _isfinite(v):
            dropped += 1
            continue
        out[w] = v
        w += 1
    if dropped:
        # The BCa acceleration is computed from the kept values only; say how many evaluations it skipped.
        logger.warning("jackknife: dropped %d of %d leave-one-out evaluation(s); the BCa interval uses the remaining %d.", dropped, sel.shape[0], w)
    if w < 3:
        return None
    return out[:w]


def _jackknife_metric_idx(
    n: int,
    metric_fn_idx: Callable[[np.ndarray], float],
    max_n: int = 2000,
) -> Optional[np.ndarray]:
    """Leave-one-out jackknife for an INDEX-aware metric ``fn(idx) -> float`` (BCa acceleration term).

    Mirrors ``_jackknife_metric`` but feeds the metric the leave-one-out index array instead of pre-sliced views,
    so an index-aware metric (e.g. the pre-sorted AUC resampler) reuses its precomputed base structure.
    """
    if n < 3:
        return None
    sel = np.arange(n) if n <= max_n else np.linspace(0, n - 1, max_n).astype(np.int64)
    full = np.arange(n, dtype=np.int64)
    # CPX24: boolean mask-flip gather instead of per-iter np.delete(full, i).
    # np.delete allocates a fresh length-(n-1) array AND pays searchsorted /
    # range-rebuild dispatch every iteration; full[mask] is a single fancy-index
    # gather with the mask flipped in/out per iter (no per-call delete dispatch).
    # Bit-identical: full[mask] yields the same ascending indices delete did
    # (mirrors the already-mask-based _jackknife_metric above). No RNG here.
    keep_mask = np.ones(n, dtype=bool)
    out = np.empty(sel.shape[0], dtype=np.float64)
    w = 0
    for i in sel:
        keep_mask[i] = False
        try:
            v = float(metric_fn_idx(full[keep_mask]))
        except Exception as exc:
            log_throttle(logger, "_bootstrap_jackknife._jackknife_metric_idx", logging.WARNING, "jackknife-idx LOO metric failed at i=%d: %r", i, exc, exc_info=True)
            keep_mask[i] = True
            continue
        keep_mask[i] = True
        if not _isfinite(v):
            continue
        out[w] = v
        w += 1
    if w < 3:
        return None
    return out[:w]


def _jackknife_mean_metric(
    y_true: np.ndarray,
    per_row: np.ndarray,
    *,
    requires_both_classes: bool,
    reduce_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    max_n: int = 2000,
) -> Optional[np.ndarray]:
    """O(n) exact leave-one-out jackknife for a metric of the form ``metric == reduce_fn(mean(per_row))``.

    The generic ``_jackknife_metric`` re-gathers the ``n-1`` kept rows and re-runs ``metric_fn`` for each of the
    ``max_n`` sampled leave-out points -- O(max_n * n) row copies + O(max_n) full metric evaluations, which is ~11s
    for a single log-loss / Brier jackknife at n=300k (each of 2000 LOO points copies a ~300k array). But when the
    metric is ``g`` applied to the MEAN of per-row contributions (log-loss = mean of per-row cross-entropy; Brier =
    mean of squared errors; RMSE = sqrt(mean of squared errors)), the leave-one-out value is algebraic:
    ``LOO_i = g((S - per_row_i) / (n-1))`` with ``S = sum(per_row)`` computed ONCE. That is O(n) total (517x at
    n=300k: 10.9s -> 21ms), and matches the gather path to floating-point sum-reduction order (~1e-15 on the LOO
    values, <=1e-13 on the resulting BCa CI bounds -- negligible for the acceleration skewness term).

    ``requires_both_classes`` mirrors the metric's degenerate-value contract: log-loss returns NaN (and the gather
    jackknife skips) when the leave-one-out set collapses to a single class, so those indices are skipped here too;
    Brier / RMSE are defined on any set and skip nothing. Returns ``None`` (caller falls back to the generic gather
    jackknife) when the per-row contributions are non-finite -- e.g. probabilities out of range -- so the exact
    contract of the slow path is preserved on the degenerate inputs it was written for.
    """
    per_row = np.asarray(per_row, dtype=np.float64).ravel()
    n = per_row.shape[0]
    if n < 3 or not np.all(np.isfinite(per_row)):
        return None
    sel = np.arange(n) if n <= max_n else np.linspace(0, n - 1, max_n).astype(np.int64)
    total = float(per_row.sum())
    loo = (total - per_row[sel]) / (n - 1)
    if reduce_fn is not None:
        loo = reduce_fn(loo)
    if requires_both_classes:
        yt = np.asarray(y_true).ravel()
        n_pos = int(np.count_nonzero(yt == 1))
        pos_after = n_pos - (yt[sel] == 1).astype(np.int64)
        loo = loo[(pos_after != 0) & (pos_after != n - 1)]
    loo = loo[np.isfinite(loo)]
    return loo if loo.shape[0] >= 3 else None


def _jackknife_ece(y_true: np.ndarray, p_pred: np.ndarray, *, n_bins: int = 10, max_n: int = 2000) -> Optional[np.ndarray]:
    """O(n) exact leave-one-out jackknife for equal-width binary ECE (``mlframe.calibration.policy._ece_score``).

    ECE is NOT a mean of per-row contributions (the abs-value is applied AFTER per-bin aggregation), so
    ``_jackknife_mean_metric`` does not apply directly -- but it IS a sum, over bins, of an abs-of-per-bin-sum-
    difference: ``n * ECE = sum_b |Sy_b - Sp_b|`` with ``Sy_b = sum(y in bin b)``, ``Sp_b = sum(p in bin b)``.
    Leaving out row ``i`` (which falls in bin ``b_i``) only changes bin ``b_i``'s two sums -- every other bin's
    term is unchanged -- so the leave-one-out total is algebraic: ``LOO_i = (T - |Sy_bi - Sp_bi| + |(Sy_bi -
    y_i) - (Sp_bi - p_i)|) / (n - 1)`` with ``T = sum_b |Sy_b - Sp_b|`` computed ONCE. This mirrors
    ``_jackknife_mean_metric`` (Brier/log-loss) and ``_jackknife_auc`` (ROC-AUC): those two already replaced the
    generic O(max_n * n) gather jackknife for their metrics, but ECE -- the fourth metric in the same
    honest_diagnostics bootstrap bundle -- was left on the slow generic path (confirmed live via a 2M-row
    cProfile: ``_jackknife_metric`` cost 15.3s/6 calls in ``bootstrap_metrics``, the SAME duplicated pattern the
    other three metrics already closed). O(n) total instead of O(max_n * n): at n=1.6M/max_n=2000 that is the
    ~800x factor the other closed forms already banked.

    Returns ``None`` (caller falls back to the generic gather jackknife) on any degeneracy: n < 3, non-binary
    labels, or a non-finite total -- so the exact contract of the slow path is preserved on inputs it handles.
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.asarray(p_pred, dtype=np.float64)
    if p.ndim == 2 and p.shape[1] >= 2:
        p = p[:, 1]
    p = p.ravel()
    if y.shape[0] != p.shape[0]:
        return None
    finite = np.isfinite(y) & np.isfinite(p)
    if not finite.all():
        y = y[finite]
        p = p[finite]
    n = y.shape[0]
    if n < 3:
        return None
    uniq = np.unique(y)
    if uniq.size != 2 or not (uniq[0] == 0.0 and uniq[1] == 1.0):
        return None  # non-0/1 labels: defer to the generic path (mirrors _ece_score's own contract)
    n_bins = int(n_bins)
    bin_idx = (p * n_bins).astype(np.int64)
    np.clip(bin_idx, 0, n_bins - 1, out=bin_idx)
    sum_p = np.bincount(bin_idx, weights=p, minlength=n_bins)
    sum_y = np.bincount(bin_idx, weights=y, minlength=n_bins)
    diff = sum_y - sum_p
    total = float(np.sum(np.abs(diff)))
    if not np.isfinite(total):
        return None
    sel = np.arange(n) if n <= max_n else np.linspace(0, n - 1, max_n).astype(np.int64)
    bi = bin_idx[sel]
    diff_bi = diff[bi]
    loo_diff = diff_bi - (y[sel] - p[sel])
    loo = (total - np.abs(diff_bi) + np.abs(loo_diff)) / (n - 1)
    loo = loo[np.isfinite(loo)]
    return loo if loo.shape[0] >= 3 else None


def _jackknife_auc(y_true: np.ndarray, scores: np.ndarray, *, max_n: int = 2000) -> Optional[np.ndarray]:
    """O(n log n) exact leave-one-out jackknife of ROC-AUC via Mann-Whitney placement values.

    ROC-AUC is NOT a mean of per-row contributions, so ``_jackknife_mean_metric`` does not apply -- but the tie-aware
    (midrank) Mann-Whitney AUC ``= (concordant + 0.5*ties) / (n_pos*n_neg)`` DOES decompose through per-observation
    PLACEMENT values, so leaving out one observation is O(1) once the placements are computed. The generic
    ``_jackknife_metric_idx`` instead recomputes an O(n log n) AUC for each of the ``max_n`` leave-out points
    (O(max_n * n log n)) -- ~34s for a single AUC jackknife at n=300k. This computes both rankings ONCE and derives
    every leave-one-out AUC algebraically: BIT-IDENTICAL to re-running ``fast_roc_auc`` on the n-1 kept rows (0.0 on
    both continuous and tied scores; both use the same midrank convention), 159x faster (33.7s -> 0.21s at n=300k).

    Placement of a positive = negatives it beats + 0.5 ties = ``rank_in_pooled - rank_within_positives``; the sum over
    positives is the total concordant mass. Leaving out positive i removes its placement from the numerator and one
    positive from the denominator; leaving out a negative removes the positives-above-it count it contributed. Skips
    leave-out points that collapse a class (AUC undefined -> the gather path returns NaN and drops them too). Returns
    ``None`` (caller falls back to the exact gather jackknife) on non-finite scores or fewer than 3 usable LOO points.
    """
    y = np.asarray(y_true).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = y.shape[0]
    if n < 3 or not np.all(np.isfinite(s)):
        return None
    pos = y == 1
    n_pos = int(np.count_nonzero(pos))
    n_neg = n - n_pos
    if n_pos < 2 or n_neg < 2:
        return None  # a single leave-out cannot keep both classes non-trivial; let the gather path handle it
    x = s[pos]
    z = s[~pos]
    ranks_pooled = stats.rankdata(np.concatenate([x, z]), method="average")
    plc_pos = ranks_pooled[:n_pos] - stats.rankdata(x, method="average")  # negatives each positive beats (+0.5 ties)
    plc_neg = ranks_pooled[n_pos:] - stats.rankdata(z, method="average")  # positives each negative beats (+0.5 ties)
    total = float(plc_pos.sum())  # total concordant (+0.5 tie) mass
    pos_of_row = np.full(n, -1, dtype=np.int64)
    pos_of_row[np.flatnonzero(pos)] = np.arange(n_pos)
    neg_of_row = np.full(n, -1, dtype=np.int64)
    neg_of_row[np.flatnonzero(~pos)] = np.arange(n_neg)
    sel = np.arange(n) if n <= max_n else np.linspace(0, n - 1, max_n).astype(np.int64)
    out = np.empty(sel.shape[0], dtype=np.float64)
    w = 0
    for i in sel:
        if pos[i]:
            if n_pos - 1 < 1 or n_neg < 1:
                continue
            out[w] = (total - plc_pos[pos_of_row[i]]) / ((n_pos - 1) * n_neg)
        else:
            if n_neg - 1 < 1 or n_pos < 1:
                continue
            # negative i contributed (n_pos - plc_neg_i) concordant units (the positives ranked ABOVE it).
            out[w] = (total - (n_pos - plc_neg[neg_of_row[i]])) / (n_pos * (n_neg - 1))
        w += 1
    loo = out[:w]
    loo = loo[np.isfinite(loo)]
    return loo if loo.shape[0] >= 3 else None
