"""Numerical feature engineering for ML. Optimized & rich set of aggregates for 1d vectors."""

from __future__ import annotations

__all__ = [
    "compute_simple_stats_numba",
    "compute_simple_stats_numba_arr",
    "get_simple_stats_names",
    "compute_numerical_aggregates_numba",
    "get_basic_feature_names",
    "compute_nunique_modes_quantiles_numpy",
    "compute_ncrossings",
    "compute_nunique_mode_quantiles_numba",
    "compute_numaggs",
    "get_numaggs_names",
    "get_moments_slope_mi_feature_names",
    "rolling_moving_average",
    "numaggs_over_matrix_rows",
    "compute_numaggs_parallel",
    "cont_entropy",
    "compute_mutual_info_regression",
]

import logging
from contextlib import contextmanager
from typing import Any, Optional, Sequence, cast

import numba
import numpy as np
import pandas as pd
import psutil
from joblib import delayed
# antropy is imported lazily (see _get_entropy_funcs below): the top-level
# ``import antropy`` eagerly JIT-compiles its numba kernels, costing ~5s at
# import time. These six fractal/entropy features are only touched when
# return_entropy=True, so we defer that cost to first actual use.

# astropy is imported lazily on first histogram() call (see _resolve below):
# the top-level import costs ~0.6s and this module is on the eager MRMR
# import path, yet most fits never call histogram(). The try/except still
# guards the case where astropy is wedged by a transitive numpy-API
# deprecation (e.g. numpy 2.x removing np.in1d) -- we fall back to
# np.histogram, equivalent for the bins="scott"/"auto" string-rule cases.
_astropy_histogram = None
_astropy_resolved = False


def _resolve_astropy_histogram():
    """Lazily import and cache ``astropy.stats.histogram``, resolving it only once per process."""
    global _astropy_histogram, _astropy_resolved
    if not _astropy_resolved:
        try:
            from astropy.stats import histogram as _h
            _astropy_histogram = _h
        except (ImportError, AttributeError):
            _astropy_histogram = None
        _astropy_resolved = True
    return _astropy_histogram


def histogram(a: Any, bins: Any = "auto", **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Thin shim over astropy.stats.histogram with numpy fallback.

    Keeps the module importable when astropy is wedged by a transitive
    numpy-API deprecation; downstream callers see the same (hist, edges)
    contract for the string-rule bins values cont_entropy / extras rely on.
    """
    _h = _resolve_astropy_histogram()
    if _h is not None:
        return cast(tuple[np.ndarray, np.ndarray], _h(a, bins=bins, **kwargs))
    return np.histogram(a, bins=bins, **kwargs)
from scipy.stats import kstest, rv_continuous

from mlframe.feature_engineering.hurst import compute_hurst_exponent
from pyutilz.parallel import parallel_run

from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.warning_filters import install_filter_once

logger = logging.getLogger(__name__)


@contextmanager
def _suppress_numeric_warnings():
    """Silence this module's own known-noisy warnings, safely from a worker thread.

    The previous version used ``warnings.catch_warnings()``, which snapshots and restores the process-global filter
    list: these helpers run inside joblib ``backend="threading"`` workers, where two overlapping blocks restore each
    other's snapshot - one thread's suppression vanishes mid-computation, or its "ignore" leaks out and hides a real
    RuntimeWarning in unrelated code. The scipy ``nperseg`` message is filtered once, process-wide and by message;
    the blanket FutureWarning / RuntimeWarning suppression is replaced by ``np.errstate``, which is thread-local and
    covers what those RuntimeWarnings actually were (numpy divide / invalid on degenerate windows).
    """
    install_filter_once(message="nperseg =")
    install_filter_once(category=FutureWarning, module=r".*mlframe\.feature_engineering\.numerical")
    with np.errstate(all="ignore"):
        yield

# ----------------------------------------------------------------------------------------------------------------------------
# Inits
# ----------------------------------------------------------------------------------------------------------------------------

from ._numerical_constants import (
    NUMBA_NJIT_PARAMS,
    distributions,
    default_quantiles,
)


def cont_entropy(arr: np.ndarray, bins: str = "scott") -> float:
    """Shannon entropy of a continuous distribution (binned).

    Earlier versions computed
    ``-(hist * log(hist + eps)).sum()`` where ``hist`` was raw integer
    counts, not normalised probabilities. That formula is NOT Shannon
    entropy; it scales with bin count and total sample size, giving
    arbitrary values like 12_345 nats instead of the expected
    (0, log(n_bins)) range. The commented hint
    ``# np.histogram(arr, bins=bins, density=True)`` shows the author
    spotted the missing normalisation but didn't apply it.

    Post-fix: compute probabilities from counts (``p = counts / counts.sum()``)
    then apply the Shannon formula ``-sum(p * log(p))`` over the
    nonzero-probability bins (``p == 0`` contributions are zero by the
    ``0 * log(0) = 0`` convention; we filter them to avoid log(0)
    instead of adding an epsilon that biases the result).
    """
    arr = np.asarray(arr)
    if arr.dtype.kind == "f":
        arr = arr[np.isfinite(arr)]  # np.histogram rejects NaN/inf; they are not samples
    try:
        hist, _bin_edges = histogram(arr, bins=bins)
        total = float(hist.sum())
        if total <= 0:
            return float("nan")
        p = np.asarray(hist, dtype=np.float64) / total
        nonzero = p > 0.0
        if not np.any(nonzero):
            return 0.0
        ent = -float(np.sum(p[nonzero] * np.log(p[nonzero])))
    except Exception:
        # NaN sentinel is the documented degenerate result; warn (throttled) so a genuine histogram/log-coding
        # bug is diagnosable rather than silently returned as a NaN feature value.
        log_throttle(logger, "feature_engineering.numerical.cont_entropy", logging.WARNING, "cont_entropy: returning NaN after an unexpected error", exc_info=True)
        return float("nan")
    return ent


_entropy_funcs_cache = None

# Static names of the entropy callables, in the exact order _get_entropy_funcs
# builds them. Kept as literals so feature-name construction never needs to
# import antropy (whose import JIT-compiles for ~5s); only actual entropy
# *computation* materialises the callables.
_ENTROPY_FUNC_NAMES = ("cont_entropy", "svd_entropy", "sample_entropy", "petrosian_fd", "perm_entropy", "katz_fd", "detrended_fluctuation")


def _get_entropy_funcs() -> tuple:
    """Lazily import antropy and build the entropy-feature callable tuple.

    Deferring the ``antropy`` import to here (rather than module top-level)
    avoids the ~5s of numba JIT that antropy runs on import for callers that
    never request entropy features. Result is cached after the first call.
    """
    global _entropy_funcs_cache
    if _entropy_funcs_cache is None:
        from antropy import detrended_fluctuation, katz_fd, perm_entropy, petrosian_fd, sample_entropy, svd_entropy
        _entropy_funcs_cache = (cont_entropy, svd_entropy, sample_entropy, petrosian_fd, perm_entropy, katz_fd, detrended_fluctuation)  # continuous.get_h, app_entropy
    return _entropy_funcs_cache


def __getattr__(name):
    # PEP 562: preserve the historical module-level ``entropy_funcs`` /
    # ``entropy_funcs_names`` attributes for any external importer, while
    # keeping the antropy import lazy (they are only materialised on access).
    if name == "entropy_funcs":
        return _get_entropy_funcs()
    if name == "entropy_funcs_names":
        return list(_ENTROPY_FUNC_NAMES)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

default_dist_responses = dict(levy_l=(np.nan, np.nan), logistic=(np.nan, np.nan), pareto=(np.nan, np.nan, np.nan))


def get_distributions_features_names() -> list:
    """Return the flat list of feature names emitted by the distribution-fitting features (per-distribution params + KS stat/pvalue)."""
    distributions_features_names: list[str] = []
    for dist in distributions:
        distributions_features_names.extend(dist.name + str(i + 1) for i in range(len(default_dist_responses[dist.name])))
        distributions_features_names.append(dist.name + "_kss")
        distributions_features_names.append(dist.name + "_kspval")
    return distributions_features_names


distributions_features_names = get_distributions_features_names()


# ----------------------------------------------------------------------------------------------------------------------------
# Factory: macro-equivalent in Python via numba dead-code-elimination.
#
# Numba treats closure-captured Python bools as COMPILE-TIME CONSTANTS and DCE'es the unused
# branch. This lets us write ONE function body containing `if KAHAN:` checkpoints and
# specialize it into TWO compiled kernels (compensated/fast) at module import time, with
# zero runtime dispatch overhead. Single source of truth, dual implementation.
# ----------------------------------------------------------------------------------------------------------------------------


def _make_compute_simple_stats(use_kahan: bool, use_fastmath: bool):
    """Factory producing an njit-compiled simple-stats kernel; pass ``use_kahan=False`` +
    ``use_fastmath=True`` for the fast variant.

    The fast variant uses full ``fastmath=True`` (LLVM ``nnan``/``ninf`` flags ON) - it assumes
    the caller has pre-filtered NaN/inf. The Python wrapper enforces this contract via an
    ``np.isfinite(arr).all()`` gate that routes NaN-containing input to the compensated kernel.
    """
    KAHAN = use_kahan
    njit_kwargs = dict(NUMBA_NJIT_PARAMS)
    njit_kwargs["fastmath"] = use_fastmath

    @numba.njit(**njit_kwargs)
    def kernel(arr: np.ndarray) -> tuple:  # pragma: no cover
        """Compiled reduction: single pass min/max/argmin/argmax + moment accumulators, honoring the KAHAN/fastmath settings closed over above."""
        minval, maxval, argmin, argmax = 0.0, 0.0, 0, 0
        for i, next_value in enumerate(arr):
            if np.isfinite(next_value):
                minval, maxval, argmin, argmax = arr[i], arr[i], i, i
                break
        size = 0
        total, std_val = 0.0, 0.0

        for i, next_value in enumerate(arr):
            if np.isfinite(next_value):
                size += 1
                total += next_value
                # Independent if/if (not if/elif): on a flat array like [5, 5, 5, 5] the `elif`
                # branch would keep argmax at 0 (first scan) while argmin stayed at 0 too - but
                # a value equal to minval could never reach the max-update branch.
                if next_value < minval:
                    minval = next_value
                    argmin = i
                if next_value > maxval:
                    maxval = next_value
                    argmax = i

        if size == 0:
            size = len(arr)

        if size:
            mean_value = total / size
        else:
            mean_value = 0.0
            minval, maxval = 0.0, 0.0

        std_compensation = 0.0
        for _i, next_value in enumerate(arr):
            if np.isfinite(next_value):
                d = next_value - mean_value
                summand = d * d
                if KAHAN:
                    # Kahan-Babuska-Neumaier compensated accumulator. DCE'd when KAHAN=False.
                    t = std_val + summand
                    if abs(std_val) >= abs(summand):
                        std_compensation += (std_val - t) + summand
                    else:
                        std_compensation += (summand - t) + std_val
                    std_val = t
                else:
                    std_val += summand
        # Unbiased sample std (divide by n - 1), the convention of the other feature std columns (audit 24-F55). Fewer than two finite
        # values leave it undefined: NaN, as the polars path reports (ddof=1 on a single value is null).
        if size > 1:
            std_val = np.sqrt((std_val + std_compensation) / (size - 1))
        else:
            std_val = np.nan
        return minval, maxval, argmin, argmax, mean_value, std_val

    return kernel


# Private specializations: njit-callable from other numba kernels in this module. The fast path
# is the default in the public wrapper because two-pass deviation form already gives ~14 digits
# of accuracy on float64 N<=1e7 - Kahan buys nothing observable there for ~1.4x extra cost.
_compute_simple_stats_compensated = _make_compute_simple_stats(use_kahan=True, use_fastmath=False)
_compute_simple_stats_fast = _make_compute_simple_stats(use_kahan=False, use_fastmath=True)


def compute_simple_stats_numba(arr: np.ndarray, compensated: bool = False) -> tuple:
    """Return ``(min, max, argmin, argmax, mean, std)`` over the finite elements of ``arr``.

    Parameters
    ----------
    arr
        1D numeric array. Non-finite values (NaN, +/-inf) are skipped.
    compensated
        ``False`` (default) prefers the fastmath+no-Kahan kernel, but falls back to the
        compensated kernel when ``arr`` contains any NaN/inf (the fastmath kernel sets LLVM
        ``nnan``/``ninf`` flags and would silently mishandle non-finite inputs). On all-finite
        float64 N<=1e7 the fast path is 1.3-1.5x faster and matches Kahan to 1e-12.
        ``True`` forces the Kahan kernel unconditionally - use for float32 with N>=1e6 or
        known ill-conditioned (uncentered, large-magnitude) data.

    Returns an all-zero tuple when ``arr`` contains no finite element. ``std`` is the unbiased sample std (ddof=1); NaN with fewer than two finite values.
    """
    if compensated:
        return cast(tuple, _compute_simple_stats_compensated(arr))
    # Pre-flight finiteness check: O(N) vectorised in C, ~2us per 100k. Cheap insurance against
    # the LLVM `nnan`/`ninf` assumptions in the fast kernel.
    if not np.isfinite(arr).all():
        return cast(tuple, _compute_simple_stats_compensated(arr))
    return cast(tuple, _compute_simple_stats_fast(arr))


def compute_simple_stats_numba_arr(arr: np.ndarray, dtype: type = np.float32, compensated: bool = False) -> np.ndarray:
    """``compute_simple_stats_numba`` packed into an ndarray of ``dtype`` for column-stacking."""
    return np.array(compute_simple_stats_numba(arr, compensated=compensated), dtype=dtype)


def get_simple_stats_names() -> list:
    """Return the feature names matching the tuple order returned by ``compute_simple_stats_numba``."""
    return "min,max,argmin,argmax,mean,std".split(",")


# compute_numerical_aggregates_numba moved to
# _numerical_numba.py (along with its @numba.njit(cache=False) decorator,
# which is needed because numba's AOT cache corrupts on the function's
# bool-kwarg-heavy signature on Windows + Python 3.11 + numba 0.59).
from ._numerical_numba import compute_numerical_aggregates_numba

def get_basic_feature_names(
    weights: Optional[np.ndarray] = None,
    whiten_means: bool = True,
    return_drawdown_stats: bool = False,
    return_profit_factor: bool = False,
    return_n_zer_pos_int: bool = True,
    return_exotic_means: bool = True,
    return_unsorted_stats: bool = True,
) -> list[str]:
    """Feature names produced by ``compute_numerical_aggregates_numba`` under the same kwargs.

    Length and order are guaranteed to match the kernel's return tuple. ``has_weights`` is
    conveyed via ``weights is not None`` only - the actual weight values are not inspected here.
    """
    basic_fields = ["arimean"]
    if weights is not None:
        basic_fields.append("warimean")
    basic_fields.extend("min,max,arimean_to_first,first_to_max,min_to_first,last_to_first".split(","))

    if return_unsorted_stats:  # must be false for arrays known to be sorted
        basic_fields.append("minr")
        basic_fields.append("maxr")
        basic_fields.append("nmaxupdates")
        basic_fields.append("nminupdates")
        basic_fields.append("lastcross")
        basic_fields.append("lasttouch")

    if return_exotic_means:
        basic_fields.extend(("quadmean,qubmean,geomean,harmmean" if not whiten_means else "quadmeanw,qubmeanw,geomeanw,harmmeanw").split(","))

    if return_n_zer_pos_int:
        basic_fields.append("nonzero")
        basic_fields.append("npos")
        basic_fields.append("nint")

    if weights is not None:
        if return_exotic_means:
            basic_fields.extend(("wquadmean,wqubmean,wgeomean,wharmmean" if not whiten_means else "wquadmeanw,wqubmeanw,wgeomeanw,wharmmeanw").split(","))

    res = basic_fields.copy()

    if return_profit_factor:
        res.append("profit_factor")

    if return_drawdown_stats:
        for var in "pos_dd pos_dd_dur neg_dd neg_dd_dur".split():
            res.extend([var + "_" + field for field in basic_fields])

    return res


from ._numerical_counts import (  # noqa: F401  re-export: count / crossing / quantile kernels carved to a sibling
    _fused_nunique_modes_quantiles_kernel,
    _fused_nunique_modes_quantiles,
    compute_nunique_modes_quantiles_numpy,
    _compute_ncrossings_serial,
    _compute_ncrossings_marks_prange,
    compute_ncrossings,
    compute_nunique_mode_quantiles_numba,
)


from ._numerical_numba import (  # noqa: F401
    _make_compute_moments_slope_mi,
    compute_moments_slope_mi,
    _compute_moments_slope_mi_compensated,
    _compute_moments_slope_mi_fast,
    _EMPTY_FLOAT32,
)

def compute_mutual_info_regression(arr: np.ndarray, xvals: np.ndarray = _EMPTY_FLOAT32) -> float:
    """KNN-based mutual information between ``arr`` and ``xvals`` (or ``arr``'s row index when ``xvals`` is empty)."""
    from mlframe.feature_selection.filters.shared import ksg_mi_columns

    # the repository's own kernels give sklearn's estimate; the seed is fixed, so the value is the same on every call
    feature = xvals.reshape(-1, 1) if len(xvals) else np.arange(len(arr)).reshape(-1, 1)
    mi = ksg_mi_columns(feature, arr, discrete_target=False, n_neighbors=2, random_state=0)

    return float(mi[0])


# Below this many finite samples the entropies are not estimates of anything and are reported as 0.0.
_ENTROPY_MIN_FINITE = 10


def compute_entropy_features(arr: np.ndarray, sampling_frequency: int = 100, spectral_method: str = "welch") -> tuple:
    """Apply every function in ``entropy_funcs`` to ``arr`` and return their outputs as a tuple.

    Non-finite INPUTS (NaN and +/-inf alike) are dropped; with fewer than ``_ENTROPY_MIN_FINITE`` finite samples left,
    every entropy is returned as 0.0, since sample / permutation entropies on a handful of points are not estimates of
    anything. Non-finite OUTPUTS are collapsed to 0 via ``np.nan_to_num``.
    """
    # Hjorth mobility / complexity, spectral entropy (see ``rolling_spectral_entropy`` in ``feature_engineering.spectral``) and the zero-crossing
    # count are deliberately not part of this tuple; ``sampling_frequency`` and ``spectral_method`` are kept for call-site compatibility.

    _entropy_funcs = _get_entropy_funcs()
    # np.isfinite, not ~np.isnan: an inf is not a sample either. Counting it as one let [1.0, inf] * 6 through the gate,
    # and the old nan_to_num then turned every inf into a real 0.0 that the entropy computation read as data.
    finite = np.asarray(arr, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size < _ENTROPY_MIN_FINITE:
        return (0.0,) * len(_entropy_funcs)
    return tuple(np.nan_to_num([f(finite) for f in _entropy_funcs], posinf=0, neginf=0))


def fit_distribution(dist: rv_continuous, data: np.ndarray, method: str = "mle") -> tuple[Any, ...]:
    """Fit a scipy distribution to ``data`` and return parameters + Kolmogorov-Smirnov fit quality.

    Returns the distribution's fitted parameters concatenated with ``(ks_stat, ks_pval)``. On any
    exception during fitting, returns the predefined fallback tuple from ``default_dist_responses``.
    """
    try:
        params = dist.fit(data, method=method)
    except Exception:
        # Documented fallback for a failed scipy fit; warn (throttled) so a genuine bug (vs an unfittable sample)
        # is diagnosable rather than silently returned as the NaN fallback.
        log_throttle(logger, "feature_engineering.numerical.fit_distribution", logging.WARNING, "fit_distribution: %s fit failed; returning fallback", getattr(dist, "name", "?"), exc_info=True)
        return default_dist_responses[dist.name] + (np.nan, np.nan)
    else:
        dist_fitted = dist(*params)
        ks_stat, ks_pval = kstest(data, dist_fitted.cdf)

        return tuple(np.nan_to_num([*params, ks_stat, ks_pval], posinf=0, neginf=0))


def compute_distributional_features(arr: np.ndarray) -> tuple:
    """Concatenate ``fit_distribution`` outputs across the module-level ``distributions`` tuple.

    Order and length must match ``get_distributions_features_names()``.
    """
    # Build via list+extend then convert once - O(n) vs the previous tuple-concat-in-loop which
    # is O(n^2) over the number of distributions. Current `distributions` has 1 entry so the
    # impact is moot today, but the pattern stays correct as the roster grows.
    parts: list = []
    for dist in distributions:
        parts.extend(fit_distribution(dist=dist, data=arr))
    return tuple(parts)


def compute_numaggs(
    arr: np.ndarray,
    xvals: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    geomean_log_mode: bool = False,
    q: Sequence[float] = default_quantiles,
    quantile_method: str = "median_unbiased",
    max_modes: int = 10,
    sampling_frequency: int = 100,
    spectral_method: str = "welch",
    hurst_kwargs: Optional[dict] = None,
    directional_only: bool = False,
    whiten_means: bool = True,
    return_distributional: bool = False,
    return_entropy: bool = True,
    return_hurst: bool = True,
    return_float32: bool = True,
    return_profit_factor: bool = False,
    return_drawdown_stats: bool = False,
    return_n_zer_pos_int: bool = True,
    return_exotic_means: bool = True,
    return_unsorted_stats: bool = True,
    return_lintrend_approx_stats: bool = False,
    compensated: bool = False,
) -> np.ndarray | tuple[Any, ...]:
    """Compute a plethora of numerical aggregates for all values in an array.

    Converts an arbitrarily-length array into a fixed number of aggregates.

    ``compensated=False`` (default) routes the inner moment kernels through the fast (no Kahan,
    fastmath=True) path - identical to the compensated path within 1e-5 on well-conditioned
    float64. Set ``True`` for float32 with N>=1e6 or known ill-conditioned data.
    """
    if hurst_kwargs is None:
        hurst_kwargs = dict(min_window=10, max_window=None, windows_log_step=0.25, take_diffs=False)
    if len(arr) <= 1:
        n_names = len(
            get_numaggs_names(
                weights=weights,
                q=q,
                directional_only=directional_only,
                whiten_means=whiten_means,
                return_distributional=return_distributional,
                return_entropy=return_entropy,
                return_hurst=return_hurst,
                return_profit_factor=return_profit_factor,
                return_drawdown_stats=return_drawdown_stats,
                return_n_zer_pos_int=return_n_zer_pos_int,
                return_exotic_means=return_exotic_means,
                return_unsorted_stats=return_unsorted_stats,
                return_lintrend_approx_stats=return_lintrend_approx_stats,
            )
        )
        # Match the normal path's return type: an np.float32 ndarray when return_float32=True (the
        # default), not a raw Python tuple regardless of the flag -- a caller downstream that always
        # expects an ndarray (e.g. np.stack over many rows) would otherwise break on short-input rows.
        if return_float32:
            return np.full(n_names, np.nan, dtype=np.float32)
        return (np.nan,) * n_names

    res = compute_numerical_aggregates_numba(
        arr,
        weights=weights,
        geomean_log_mode=geomean_log_mode,
        directional_only=directional_only,
        whiten_means=whiten_means,
        return_profit_factor=return_profit_factor,
        return_drawdown_stats=return_drawdown_stats,
        return_n_zer_pos_int=return_n_zer_pos_int,
        return_exotic_means=return_exotic_means,
        return_unsorted_stats=return_unsorted_stats,
    )

    arithmetic_mean = res[0]
    if weights is not None:
        weighted_arithmetic_mean = res[1]
    else:
        weighted_arithmetic_mean = 0.0

    res = tuple(res)
    if not directional_only:
        res = res + compute_nunique_modes_quantiles_numpy(
            arr=arr, q=q, quantile_method=quantile_method, max_modes=max_modes, return_unsorted_stats=return_unsorted_stats
        )

    moments_slope_mi, lintrend_data_diffs = compute_moments_slope_mi(
        arr=arr,
        weights=weights,
        mean_value=arithmetic_mean,
        weighted_mean_value=weighted_arithmetic_mean,
        xvals=xvals,
        directional_only=directional_only,
        return_lintrend_approx_stats=return_lintrend_approx_stats,
        compensated=compensated,
    )
    res = res + tuple(moments_slope_mi)

    if return_hurst:
        res = res + compute_hurst_exponent(arr=arr, **hurst_kwargs)

    if not (directional_only or not return_entropy):
        res = res + compute_entropy_features(arr=arr, sampling_frequency=sampling_frequency, spectral_method=spectral_method)
    if return_distributional:
        res = res + tuple(compute_distributional_features(arr=arr))
    if return_lintrend_approx_stats:
        params: dict[str, Any] = dict(
            weights=weights,
            geomean_log_mode=geomean_log_mode,
            q=q,
            quantile_method=quantile_method,
            max_modes=max_modes,
            sampling_frequency=sampling_frequency,
            spectral_method=spectral_method,
            hurst_kwargs=hurst_kwargs,
            directional_only=directional_only,
            whiten_means=whiten_means,
            return_distributional=return_distributional,
            return_entropy=return_entropy,
            return_hurst=return_hurst,
            # Forward the OUTER caller's own return_float32 instead of hard-coding True -- a caller
            # requesting return_float32=False (full float64 precision) previously still got this recursive
            # lintrend-approx block silently rounded through np.float32 before being folded back into the
            # (otherwise float64) output tuple.
            return_float32=return_float32,
            return_profit_factor=False,
            return_drawdown_stats=False,
            return_n_zer_pos_int=return_n_zer_pos_int,
            return_exotic_means=return_exotic_means,
            return_unsorted_stats=return_unsorted_stats,
            return_lintrend_approx_stats=False,
        )
        res = res + tuple(compute_numaggs(arr=lintrend_data_diffs, xvals=xvals, **params))

    if return_float32:
        return np.array(res, dtype=np.float32)
    else:
        return res


def get_numaggs_names(
    weights: Optional[np.ndarray] = None,
    q: Sequence[float] = default_quantiles,
    directional_only: bool = False,
    whiten_means: bool = True,
    return_distributional: bool = False,
    return_entropy: bool = True,
    return_hurst: bool = True,
    return_profit_factor: bool = False,
    return_drawdown_stats: bool = False,
    return_n_zer_pos_int: bool = True,
    return_exotic_means: bool = True,
    return_unsorted_stats: bool = True,
    return_lintrend_approx_stats: bool = False,
    **kwargs,
) -> tuple:
    """Feature names produced by ``compute_numaggs`` under the same kwargs.

    Length and order are guaranteed to match the values tuple from ``compute_numaggs``. Excess
    ``**kwargs`` are accepted (but ignored) so callers can pass the same dict to both functions
    without filtering it.
    """
    res = tuple(
        (
            ["arimean", "ratio"]
            if directional_only
            else get_basic_feature_names(
                weights=weights,
                whiten_means=whiten_means,
                return_profit_factor=return_profit_factor,
                return_drawdown_stats=return_drawdown_stats,
                return_n_zer_pos_int=return_n_zer_pos_int,
                return_exotic_means=return_exotic_means,
                return_unsorted_stats=return_unsorted_stats,
            )
        )
        + ([] if (directional_only or not return_unsorted_stats) else "nuniques,modmin,modmax,modmean,modqty".split(","))
        + ([] if directional_only else (["q" + str(q) for q in q]))
        + ([] if (directional_only or not return_unsorted_stats) else ["ncrs" + str(q) for q in q])
        + get_moments_slope_mi_feature_names(weights=weights, directional_only=directional_only, return_lintrend_approx_stats=return_lintrend_approx_stats)
        + (["hursth", "hurstc"] if return_hurst else [])
        + ([] if (directional_only or not return_entropy) else list(_ENTROPY_FUNC_NAMES))
        + (distributions_features_names if return_distributional else [])
    )

    if return_lintrend_approx_stats:
        params: dict[str, Any] = dict(
            weights=weights,
            q=q,
            directional_only=directional_only,
            whiten_means=whiten_means,
            return_distributional=return_distributional,
            return_entropy=return_entropy,
            return_hurst=return_hurst,
            return_float32=True,
            return_profit_factor=False,
            return_drawdown_stats=False,
            return_n_zer_pos_int=return_n_zer_pos_int,
            return_exotic_means=return_exotic_means,
            return_unsorted_stats=return_unsorted_stats,
            return_lintrend_approx_stats=False,
        )
        res += tuple(["ltrappr_" + el for el in get_numaggs_names(**params)])
    return res


def get_moments_slope_mi_feature_names(weights: Optional[np.ndarray] = None, directional_only: bool = False, return_lintrend_approx_stats: bool = True) -> list[str]:
    """Feature names produced by ``compute_moments_slope_mi``. ``weights is not None`` toggles weighted variants."""
    res = []
    if not directional_only:
        res.extend("mad,std,skew,kurt".split(","))
        if weights is not None:
            res.extend("wmad,wstd,wskew,wkurt".split(","))
    res.extend("slope,intercept,r,meancross,trendcross".split(","))
    return res


# fastmath=False is REQUIRED for the Kahan path: the compensator relies on the exact identity
# `c = (t - sum_window) - y` where `t = sum_window + y`. With fastmath, LLVM is allowed to
# reassociate `(t - sum_window) - y` -> `t - (sum_window + y)` -> `t - t` -> `0`, nullifying
# the compensator and reverting the loop to naive sliding-window drift (~n*eps*max_value, several
# decimal digits on float32 windows). MEASURED cost of disabling fastmath here: ~260% slowdown
# on Windows / numba 0.59 (LLVM also SIMD-vectorises the cumsum once Kahan is folded out).
@numba.njit(fastmath=False, cache=True)
def _rolling_moving_average_compensated(arr: np.ndarray, n: int) -> np.ndarray:  # pragma: no cover
    """Kahan-Babuska-Neumaier compensated rolling mean. Slow but precision-stable."""
    result = np.empty(len(arr) - n + 1, dtype=arr.dtype)
    sum_window = np.sum(arr[:n])
    mult = 1 / n
    result[0] = sum_window * mult
    kahan_c = 0.0
    for i in range(1, len(arr) - n + 1):
        y = (arr[i + n - 1] - arr[i - 1]) - kahan_c
        t = sum_window + y
        kahan_c = (t - sum_window) - y
        sum_window = t
        result[i] = sum_window * mult
    return result


@numba.njit(fastmath=True, cache=True)
def _rolling_moving_average_fast(arr: np.ndarray, n: int) -> np.ndarray:  # pragma: no cover
    """Plain sliding-window rolling mean. ~3.5x faster than the compensated variant.

    Use when the input is well-conditioned (magnitudes within ~6 orders of magnitude on float64,
    ~3 on float32) and accumulated rounding drift is acceptable. Both variants have identical
    output to within ~n*eps*max(|x|), but on long ill-conditioned windows (e.g. 1e9 + N(0,1))
    the fast path can lose 7+ digits while the compensated path stays at 1 ULP.
    """
    result = np.empty(len(arr) - n + 1, dtype=arr.dtype)
    sum_window = np.sum(arr[:n])
    mult = 1 / n
    result[0] = sum_window * mult
    for i in range(1, len(arr) - n + 1):
        sum_window = sum_window + (arr[i + n - 1] - arr[i - 1])
        result[i] = sum_window * mult
    return result


def rolling_moving_average(arr: np.ndarray, n: int = 2, compensated: bool = True) -> np.ndarray:
    """Rolling mean over a 1D array. Length of the return is ``len(arr) - n + 1``.

    Parameters
    ----------
    arr
        1D numeric array. Floating input keeps its dtype on output; integer input is promoted to
        float64 so that the means are not truncated to integers (audit 24-F4).
    n
        Window size (>= 1, <= len(arr)).
    compensated
        ``True`` (default) uses Kahan-Babuska-Neumaier compensated summation: precision-stable
        on ill-conditioned and float32 inputs, ~3.5x slower (measured on Windows / numba 0.59).
        ``False`` uses a plain sliding-window sum with fastmath enabled: faster but accumulates
        ~n*eps*max(|x|) rounding drift, which can be ~7 digits on long ill-conditioned windows.
        Pick False when downstream features are robust to that drift (and you're not on float32
        with a large additive offset).

    Raises
    ------
    ValueError
        If ``n <= 0`` or ``n > len(arr)``.
    """
    if n <= 0:
        raise ValueError("n must be greater than 0")
    if n > len(arr):
        raise ValueError("n must be less than or equal to the length of the array")
    arr = np.asarray(arr)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    # The sliding kernels never recompute the window sum, so one NaN/inf would poison every later window. Feed them a zero-filled
    # copy and NaN-out only the windows that really contain a non-finite value (audit 05-F6). Done outside the fastmath kernel,
    # where isfinite checks could be folded away.
    bad = ~np.isfinite(arr)
    has_bad = bool(bad.any())
    if has_bad:
        arr = np.where(bad, 0, arr).astype(arr.dtype, copy=False)
    res = _rolling_moving_average_compensated(arr, n) if compensated else _rolling_moving_average_fast(arr, n)
    if has_bad:
        bad_cs = np.concatenate(([0], np.cumsum(bad)))
        res = np.where(bad_cs[n:] - bad_cs[:-n] > 0, np.nan, res).astype(arr.dtype, copy=False)
    return cast(np.ndarray, res)


def _defined_relative_changes(numer: np.ndarray, denom: np.ndarray) -> np.ndarray:
    """``numer / denom - 1`` for the steps where that ratio exists; steps from a zero base are left out.

    ``nan_to_num`` used to turn x/0 and 0/0 into 0.0 - a flat step - so the row ``[0, 5, 5]`` produced the same diff
    series as the genuinely flat ``[5, 5, 5]``, and the invented zeros entered every variance / entropy statistic as
    data. A relative change from zero does not exist; dropping it keeps the statistics about the steps that do.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = numer / denom - 1
    return np.asarray(ratios[np.isfinite(ratios)])


def numaggs_over_matrix_rows(vals: np.ndarray, numagg_params: dict, rolling_ma: int = 0, use_diffs: bool = False, dtype: type = np.float32) -> np.ndarray:
    """Compute numaggs over rows of a 2D matrix and stack into a (n_rows, n_features) array."""

    # Local copy so the caller's dict is not mutated by the `return_float32` override below.
    numagg_params = dict(numagg_params)
    numagg_params["return_float32"] = True
    feature_names = get_numaggs_names(**numagg_params)

    res: np.ndarray = np.empty(shape=(len(vals), len(feature_names)), dtype=dtype)

    for i in range(vals.shape[0]):
        vals_to_compute = vals[i, :]

        if rolling_ma:
            if use_diffs:
                vals_to_compute = _defined_relative_changes(vals_to_compute[rolling_ma - 1 :], rolling_moving_average(vals_to_compute, rolling_ma))
            else:
                vals_to_compute = vals_to_compute[rolling_ma - 1 :] - rolling_moving_average(vals_to_compute, rolling_ma)
        else:
            if use_diffs:
                vals_to_compute = _defined_relative_changes(vals_to_compute[1:], vals_to_compute[:-1])

        res[i, :] = compute_numaggs(vals_to_compute, **numagg_params)
    return res


def compute_numaggs_parallel(
    df: Optional[pd.DataFrame] = None,
    cols: Optional[Sequence] = None,
    values: Optional[np.ndarray] = None,
    use_diffs: bool = False,
    rolling_ma: int = 0,
    numagg_params: Optional[dict] = None,
    dtype: type = np.float32,
    n_jobs: int = -1,
    prefetch_factor: int = 2,
    **parallel_kwargs,
) -> np.ndarray:
    """Computes numaggs over columns of a dataframe, in parallel fashion.

    Example of parallel_kwargs: ``compute_numaggs_parallel(df=X, cols=cols, temp_folder=<temp>)``.
    Exactly one of ``values`` or ``(df, cols)`` must be supplied.
    """
    if numagg_params is None:
        numagg_params = {}
    if values is None and (df is None or cols is None):
        raise ValueError("compute_numaggs_parallel: must provide either `values` or both `df` and `cols`.")
    if n_jobs <= 0:
        # psutil.cpu_count can return None on container/restricted hosts; fall back to logical.
        n_jobs = psutil.cpu_count(logical=False) or psutil.cpu_count(logical=True) or 1

    if values is None:
        assert df is not None  # guaranteed by the `values is None and (df is None or cols is None)` check above
        values = df.loc[:, cols].values

    res = parallel_run(
        [
            delayed(numaggs_over_matrix_rows)(vals=chunk, use_diffs=use_diffs, rolling_ma=rolling_ma, numagg_params=numagg_params)
            for chunk in np.array_split(values, n_jobs * prefetch_factor)
        ],
        max_nbytes=0,
        n_jobs=n_jobs,
        **parallel_kwargs,
    )
    res = np.vstack(res).astype(dtype)

    return res
