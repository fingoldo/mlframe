"""``hull_moving_average``: lag-reduced moving average, ``2*SMA(n/2) - SMA(n)`` smoothed by ``sqrt(n)``.

Source: 9th_g-research-crypto-forecasting.md -- explicit Hull MA implementation used as "most precious
feature": ``last_close - HullMA``. A plain SMA/EMA lags behind sharp trend changes by roughly half its
window length; the Hull MA construction (weighted-difference of a fast and slow SMA, then re-smoothed at a
shorter window) cancels most of that lag while still suppressing high-frequency noise -- a genuinely
different lag/smoothness tradeoff than mlframe's existing EWMA/rolling-window transforms, not a
re-parameterization of them.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def _cumsum_with_prefix(x: np.ndarray) -> tuple[np.ndarray, int, int, float]:
    """Skip the leading-NaN run of ``x`` and cumsum the valid suffix (prefixed with a 0.0 anchor).

    Factored out of ``_sma`` so ``hull_moving_average_multi`` can compute this ONCE per input series and
    reuse it across every requested window's fast/slow SMA pass, instead of recomputing an identical cumsum
    once per window (the dominant per-call cost, per cProfile).

    The valid suffix is centred on its mean before the cumsum (the mean is returned as the 4th element and
    added back by ``_sma_from_cumsum``), so a large price offset does not inflate the running sum and lose precision.
    """
    n = x.shape[0]
    first_valid = 0
    while first_valid < n and np.isnan(x[first_valid]):
        first_valid += 1
    valid = x[first_valid:]
    n_valid = valid.shape[0]
    if np.isnan(valid).any():
        # An INTERIOR NaN used to propagate through `np.cumsum` and turn every later value into NaN -- one
        # missing tick at index 500 of a 100k-row close series returned NaN for indices 500..99,999, i.e. 99.5%
        # of the output, from a single absent point. Only the LEADING NaN run was ever handled.
        #
        # Raising rather than silently imputing: this is a moving average of a price series, and any fill (last
        # value, interpolation, dropping the row) changes what the indicator MEANS, which is the caller's
        # decision and not something to make quietly inside a cumsum helper. The message names the positions so
        # the caller can act.
        _bad = np.flatnonzero(np.isnan(valid))[:5] + first_valid
        raise ValueError(
            f"hull_moving_average: the input contains {int(np.isnan(valid).sum())} interior NaN(s) (first at "
            f"index/indices {_bad.tolist()}). A cumulative-sum moving average cannot skip them -- one NaN would "
            "make every later output NaN. Forward-fill, interpolate or drop them first, as suits the series."
        )
    centre = float(valid.mean()) if n_valid else 0.0
    cumsum = np.concatenate([[0.0], np.cumsum(valid - centre)])
    return cumsum, first_valid, n_valid, centre


def _sma_from_cumsum(cumsum: np.ndarray, first_valid: int, n_valid: int, n: int, window: int, centre: float = 0.0) -> np.ndarray:
    """Windowed-mean reduction over a precomputed ``_cumsum_with_prefix`` result -- see ``_sma`` for the
    single-call entry point and the NaN-prefix rationale."""
    if window <= 0:
        # cumsum[window:] - cumsum[:-window] relies on window being a POSITIVE slice length; window=0 hits
        # Python's arr[:-0] == arr[:0] trap (an empty slice, not "no truncation"), producing a shape mismatch
        # instead of a clear error.
        raise ValueError(f"_sma_from_cumsum: window must be a positive integer, got {window}")
    if window > n_valid:
        return np.full(n, np.nan)
    cumsum_valid = cumsum[window:] - cumsum[:-window]
    sma_valid = cumsum_valid / window + centre
    return np.concatenate([np.full(first_valid + window - 1, np.nan), sma_valid])


def _sma(x: np.ndarray, window: int) -> np.ndarray:
    """Simple moving average via cumulative sum -- O(n), no pandas rolling-engine overhead.

    ``hull_moving_average`` calls this 3x per invocation (fast SMA, slow SMA, final re-smoothing pass);
    pandas' generic ``Series.rolling().mean()`` pays real per-call setup cost (window-bounds computation,
    Series wrapping) that a direct cumsum reduction skips entirely -- measured as the dominant cProfile cost.

    A leading-NaN prefix in ``x`` (as produced by the FIRST two SMA calls, feeding into the third) would
    otherwise contaminate a naive cumsum: NaN propagates through every subsequent cumulative sum, not just
    the windows that actually contain it. Skip the leading-NaN run and apply the cumsum reduction only to
    the valid suffix, then re-pad.
    """
    n = x.shape[0]
    cumsum, first_valid, n_valid, centre = _cumsum_with_prefix(x)
    return _sma_from_cumsum(cumsum, first_valid, n_valid, n, window, centre)


def hull_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Hull Moving Average: ``WMA_style(2*SMA(n/2) - SMA(n), sqrt(n))`` via nested SMA (the source's own
    simplified SMA-based construction, not the canonical WMA-based Hull formula -- kept faithful to the
    winning solution's actual code).

    Parameters
    ----------
    values
        ``(n,)`` time-ordered series (e.g. close prices).
    window
        Hull MA period; internally uses ``SMA(window // 2)``, ``SMA(window)``, and a final
        ``SMA(round(sqrt(window)))`` re-smoothing pass.

    Returns
    -------
    np.ndarray
        ``(n,)`` Hull MA values; the first ``~window`` entries are NaN (insufficient history), matching
        standard rolling-window edge behavior.
    """
    x = np.asarray(values, dtype=np.float64)
    half_window = max(1, window // 2)
    sqrt_window = max(1, round(np.sqrt(window)))

    sma_half = _sma(x, half_window)
    sma_full = _sma(x, window)
    raw_hma_input = 2.0 * sma_half - sma_full
    hma = _sma(raw_hma_input, sqrt_window)
    return hma


def hull_ma_deviation(values: np.ndarray, window: int) -> np.ndarray:
    """``value - hull_moving_average(value, window)`` -- the reduced-lag trend-deviation feature the source
    used directly ("most precious feature"), a Composite Target ``diff``-style base variant."""
    x = np.asarray(values, dtype=np.float64)
    return np.asarray(x - hull_moving_average(x, window))


def hull_moving_average_multi(values: np.ndarray, windows: Sequence[int]) -> dict[int, np.ndarray]:
    """``hull_moving_average`` for several ``windows`` at once -- a common real usage (regime detection
    typically compares a fast and a slow Hull MA rather than trusting a single window).

    Bit-identical to calling ``hull_moving_average(values, w)`` once per ``w`` in ``windows``: same formula,
    same NaN-prefix handling, just restructured so the two first-stage SMA passes (fast/slow, both windowed
    reductions of the SAME input series) share one ``_cumsum_with_prefix`` call instead of each window
    recomputing an identical cumsum of ``values`` from scratch. Only the final re-smoothing pass (its input
    differs per window) still needs a per-window cumsum.

    Parameters
    ----------
    values
        ``(n,)`` time-ordered series (e.g. close prices).
    windows
        Hull MA periods to compute, e.g. ``[10, 20, 50]`` for a fast/medium/slow regime-detection stack.

    Returns
    -------
    dict[int, np.ndarray]
        ``{window: hma}``, one ``(n,)`` array per requested window.
    """
    x = np.asarray(values, dtype=np.float64)
    n = x.shape[0]
    cumsum, first_valid, n_valid, centre = _cumsum_with_prefix(x)

    results: dict[int, np.ndarray] = {}
    for window in windows:
        half_window = max(1, window // 2)
        sqrt_window = max(1, round(np.sqrt(window)))

        sma_half = _sma_from_cumsum(cumsum, first_valid, n_valid, n, half_window, centre)
        sma_full = _sma_from_cumsum(cumsum, first_valid, n_valid, n, window, centre)
        raw_hma_input = 2.0 * sma_half - sma_full
        hma = _sma(raw_hma_input, sqrt_window)
        results[window] = hma
    return results


__all__ = ["hull_moving_average", "hull_ma_deviation", "hull_moving_average_multi"]
