"""Test-time augmentation: average predictions over slightly perturbed inputs (Workstream B2).

Adds small per-feature Gaussian jitter to the inputs, predicts ``n`` times, and aggregates -- a cheap
robustness boost and an empirical predictive-spread estimate. Regression aggregates by mean (default) or
median (robust to outlier passes under heavy perturbation); classification averages the PROBABILITIES
(arithmetic mean in probability space -- the standard, well-calibrated choice; geometric/logit mean is
sharper but overconfident, so it is not the default). Model-agnostic: takes any ``predict_fn``.

Opt-in (``behavior_config.tta_samples`` wiring is a later step); this module is the tested core.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Iterator, Optional

import numpy as np


def _jittered_inputs(Xf: np.ndarray, n_passes: int, sigma_scale: float, feature_std: Optional[np.ndarray], seed: int) -> Iterator[np.ndarray]:
    """``Xf`` plus independent per-feature Gaussian noise, once per pass (the single source of the jitter for every TTA function here).

    Jitter sd per feature = ``sigma_scale * feature_std`` (``nanstd`` of ``Xf`` when not supplied: a plain std is NaN for any column holding a NaN, which made that
    column's jittered passes all NaN, audit 28-F5). Per-pass independent RNG streams via ``SeedSequence.spawn``: each augmentation draws statistically independent noise,
    reproducible under a fixed ``seed`` and composable when several TTA ensembles are stacked (distinct parent seeds give disjoint child streams).
    """
    if feature_std is None:
        feature_std = np.nan_to_num(np.nanstd(Xf, axis=0))
    scale = sigma_scale * np.asarray(feature_std, dtype=np.float64).reshape(1, -1)
    for pass_rng in np.random.default_rng(seed).spawn(max(0, n_passes)):
        yield Xf + pass_rng.standard_normal(Xf.shape) * scale


def tta_predict(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    *,
    n: int = 16,
    sigma_scale: float = 0.02,
    feature_std: Optional[np.ndarray] = None,
    agg: str = "mean",
    seed: int = 0,
) -> np.ndarray:
    """Average ``predict_fn`` over ``n`` jittered copies of ``X``.

    Jitter sd per feature = ``sigma_scale * feature_std`` (computed from ``X`` when not supplied). ``agg``
    is ``"mean"`` (default; also the correct choice for class probabilities) or ``"median"`` (regression,
    heavy perturbation). ``n<=1`` or ``sigma_scale<=0`` returns the clean prediction unchanged. Works for
    1-D regression output and 2-D ``(rows, classes)`` probabilities alike.
    """
    Xf = np.asarray(X, dtype=np.float64)
    clean = np.asarray(predict_fn(Xf))
    if n <= 1 or sigma_scale <= 0:
        return clean
    preds = [clean] + [np.asarray(predict_fn(Xj)) for Xj in _jittered_inputs(Xf, n - 1, sigma_scale, feature_std, seed)]
    stacked = np.stack(preds, axis=0)
    if agg == "median":
        return np.asarray(np.median(stacked, axis=0))
    return np.asarray(np.mean(stacked, axis=0))


def tta_predict_spread(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    *,
    n: int = 16,
    sigma_scale: float = 0.02,
    feature_std: Optional[np.ndarray] = None,
    seed: int = 0,
) -> np.ndarray:
    """Per-row std of the prediction across the ``n`` perturbed passes -- an (approximate, uncalibrated) input-sensitivity spread.

    NOTE: this is the POPULATION standard deviation (numpy ``np.std`` default ``ddof=0``), which is low-biased
    for small ``n`` (divides by ``n``, not ``n-1``). Treat it as a diagnostic spread, not a calibrated sample
    sd; rescale by ``sqrt(n/(n-1))`` if an unbiased sd estimate is required.
    """
    Xf = np.asarray(X, dtype=np.float64)
    preds = [np.asarray(predict_fn(Xf))] + [np.asarray(predict_fn(Xj)) for Xj in _jittered_inputs(Xf, n - 1, sigma_scale, feature_std, seed)]
    return np.asarray(np.std(np.stack(preds, axis=0), axis=0))


def tta_point_mean_spread(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    *,
    n: int = 16,
    sigma_scale: float = 0.02,
    feature_std: Optional[np.ndarray] = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the clean point prediction, the TTA mean, and the per-element TTA spread (population std, ddof=0) in ONE streaming pass.

    Fuses what ``predict_fn(X)`` + ``tta_predict(..., agg="mean")`` + ``tta_predict_spread(...)`` would otherwise do in three separate
    sweeps (3 clean passes + 2*(n-1) jittered passes = 2n+1 model calls) into a single sweep of n model calls: one clean pass reused as
    both the point estimate and the first augmentation member, plus n-1 jittered passes accumulated via Welford. The clean pass and the
    per-pass jittered noise streams (``default_rng(seed).spawn(n-1)``) are identical to those of the two standalone functions, so ``mean``
    and ``spread`` match them to floating-point reduction-order tolerance (Welford streaming vs two-pass ``np.mean``/``np.std`` differ by ~1e-9 ULP only).

    Returns ``(point, mean, spread)``; ``mean`` and ``spread`` are over the same n-member population as the standalone helpers. With
    ``n<=1`` or ``sigma_scale<=0`` the mean equals the clean point and the spread is all-zero.

    NOTE: ``spread`` is the POPULATION standard deviation (``ddof=0``, ``sqrt(m2/count)``), low-biased for small ``n``; it is a diagnostic
    spread, not a calibrated sample sd. Rescale by ``sqrt(n/(n-1))`` if an unbiased sd estimate is required.
    """
    Xf = np.asarray(X, dtype=np.float64)
    point = np.asarray(predict_fn(Xf), dtype=np.float64)
    if n <= 1 or sigma_scale <= 0:
        return point, point.copy(), np.zeros_like(point)
    # Welford accumulators seeded with the clean pass as member #1.
    count = 1
    mean = point.astype(np.float64).copy()
    m2 = np.zeros_like(mean)
    for Xj in _jittered_inputs(Xf, n - 1, sigma_scale, feature_std, seed):
        x = np.asarray(predict_fn(Xj), dtype=np.float64)
        count += 1
        delta = x - mean
        mean += delta / count
        m2 += delta * (x - mean)
    spread = np.sqrt(m2 / count)  # ddof=0 to match np.std default
    return point, mean, spread
