"""Statistics used in ML."""

from __future__ import annotations

# pylint: disable=wrong-import-order,wrong-import-position,unidiomatic-typecheck,pointless-string-statement

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


import numpy as np
from functools import lru_cache
from scipy.stats import norm
from scipy.stats._continuous_distns import norm_gen


def get_dist_percentage_span_for_sd(sd_sigma: float, dist: norm_gen = norm, **dist_kwargs) -> float:
    """Compute percentage of values lying within sigma std deviations from the mean (of a normal distribution).

    >>> float(round(get_dist_percentage_span_for_sd(3), 10))
    0.9973002039

    >>> from scipy.stats import t
    >>> float(round(get_dist_percentage_span_for_sd(3, dist=t, df=1e20), 10))
    0.9973002039
    """
    return float(1 - 2 * dist.cdf(-sd_sigma, **dist_kwargs))


def get_sd_for_dist_percentage(dist_percentage: float, dist: norm_gen = norm, **dist_kwargs) -> float:
    """Compute sigma std deviations from the mean where desired percentage of (normally distributed) values lies.

    >>> float(round(get_sd_for_dist_percentage(0.9973002039367398), 10))
    3.0
    """
    return float(-dist.ppf(-(dist_percentage - 1) / 2, **dist_kwargs))


def _tukey_fences_multiplier(
    quantile: float, sd_sigma: float = 2.7, nonoutlying_dist_percentage: float | None = None, dist: norm_gen = norm, **dist_kwargs
) -> float:
    """Compute Tukey fences [https://en.wikipedia.org/wiki/John_Tukey] multiplier for a desired quantile or nonoutlying dist coverage percent.

    For some nonnegative constant k John Tukey proposed this test, where k=1.5 indicates an "outlier", and k=3 indicates data that is "far out".
    Reasoning: https://math.stackexchange.com/questions/966331/why-john-tukey-set-1-5-iqr-to-detect-outliers-instead-of-1-or-2/

    >>> float(round(get_tukey_fences_multiplier_for_quantile(quantile=0.25, sd_sigma=2.7), 10))
    1.501512995

    >>> float(round(get_tukey_fences_multiplier_for_quantile(quantile=0.1, sd_sigma=2.7), 10))
    0.5534105972
    """
    # replaced bare ``assert`` with explicit ValueError.
    # The assert was stripped under ``python -O`` (production-perf deploys),
    # letting quantile=0 / 1.0 slip into dist.ppf which returns +/-inf and
    # silently propagated NaN downstream.
    if not (0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1); got {quantile!r}.")
    if quantile > 0.5:
        quantile = 1 - quantile

    if sd_sigma is None:
        if nonoutlying_dist_percentage is None or not (0 < nonoutlying_dist_percentage < 1.0):  # None would otherwise raise TypeError (22-F32)
            raise ValueError(f"nonoutlying_dist_percentage must be in (0, 1); " f"got {nonoutlying_dist_percentage!r}.")
        sd_sigma = get_sd_for_dist_percentage(nonoutlying_dist_percentage, dist=dist, **dist_kwargs)

    ppf = np.abs(dist.ppf(quantile, **dist_kwargs))
    if ppf == 0.0:
        # The median of a symmetric distribution: the fence multiplier divides by it and has no value there.
        raise ValueError(f"get_tukey_fences_multiplier_for_quantile: quantile {quantile!r} is the median; the multiplier is undefined there.")
    return float(np.asarray((sd_sigma - ppf) / (2 * ppf)).item())  # .item(): a size-1 array loc gives a (1,) result, which float() rejects on current NumPy


@lru_cache
def _tukey_fences_multiplier_cached(quantile: float, sd_sigma: float, nonoutlying_dist_percentage: float | None, dist: norm_gen) -> float:
    """Cached form for the common case: only hashable arguments reach lru_cache (22-F32)."""
    return _tukey_fences_multiplier(quantile, sd_sigma=sd_sigma, nonoutlying_dist_percentage=nonoutlying_dist_percentage, dist=dist)


def get_tukey_fences_multiplier_for_quantile(
    quantile: float, sd_sigma: float = 2.7, nonoutlying_dist_percentage: float | None = None, dist: norm_gen = norm, **dist_kwargs
) -> float:
    """Tukey fences multiplier for a quantile or nonoutlying coverage; see ``_tukey_fences_multiplier`` for the doctests and rules.

    Extra ``dist_kwargs`` are not hashable in general, so they bypass the cache rather than raising TypeError from lru_cache (22-F32).
    """
    if dist_kwargs:
        return _tukey_fences_multiplier(quantile, sd_sigma=sd_sigma, nonoutlying_dist_percentage=nonoutlying_dist_percentage, dist=dist, **dist_kwargs)
    return _tukey_fences_multiplier_cached(quantile, sd_sigma, nonoutlying_dist_percentage, dist)


def get_expected_unique_random_numbers_qty(span_size: int, sample_size: int) -> float:
    """Get expected number of unique elements drawn uniformly with replacement.

    https://stats.stackexchange.com/questions/296005/the-expected-number-of-unique-elements-drawn-with-replacement

    >>> float(get_expected_unique_random_numbers_qty(span_size=2000, sample_size=10))
    10.0
    >>> float(get_expected_unique_random_numbers_qty(span_size=200, sample_size=100))
    79.0
    """
    return float(np.ceil(span_size * (1 - np.exp(-sample_size / span_size))))
