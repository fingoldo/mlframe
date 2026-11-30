"""FFT-based rolling spectral features.

Per-row spectral band energies, spectral entropy, dominant frequency,
and HF/LF ratio computed over a fixed-K trailing window inside each
group. Vectorised via ``np.fft.rfft`` on the sliding-window stack.

Distinct from ``wavelet_dwt.py``: this is straight FFT (linear basis),
not wavelets. Use this when the signal-of-interest is frequency-banded
(seismic, audio, telemetry, sensor noise) and use wavelets when the
signal has localised transients (spikes, edges).

Underpinned by ``grouped.per_group_sliding_window`` so per-group
boundary handling is consistent with other rolling-feature modules.
"""

from __future__ import annotations

__all__ = [
    "rolling_spectral_band_energies",
    "rolling_spectral_entropy",
    "rolling_dominant_freq_idx",
    "rolling_hf_lf_ratio",
    "rolling_spectral_centroid",
    "rolling_spectral_bandwidth",
    "rolling_spectral_rolloff",
    "rolling_spectral_flatness",
    "rolling_spectral_flux",
    "rolling_periodicity_score",
]

from typing import Optional, Tuple

import numpy as np

from ._safe_ratio import safe_div
from .grouped import per_group_sliding_window


def _bands_for(K: int, n_bands: int = 3) -> Tuple[Tuple[int, int], ...]:
    """Default lo/mid/hi (or n_bands-way) band edges for an rfft of length K.

    Skips DC bin (bin 0): the ``n_freq - 1`` remaining (non-DC) bins are split into ``n_bands`` contiguous,
    non-overlapping, gap-free ranges via cumulative integer division (the standard "distribute m items into n
    nearly-equal chunks" formula) -- guaranteed to partition ``[1, n_freq)`` exactly regardless of
    divisibility. The prior formula used ad-hoc integer-division edges (a hard-coded asymmetric split for
    ``n_bands == 3``, floor-width for the generic case) that overlapped, omitted bins, or even included bin 0
    (DC) for small ``window_K``. At very small
    ``window_K`` (fewer than ``n_bands`` non-DC bins available), the earliest band(s) come out empty
    (``start == end``, contributing 0 energy) rather than overlapping or stealing DC -- an honest "not enough
    spectral resolution" signal, not a silently wrong one.
    """
    n_freq = K // 2 + 1
    if n_bands < 1:
        raise ValueError(f"n_bands must be >= 1, got {n_bands}")
    m = max(0, n_freq - 1)
    edges = [1 + (i * m) // n_bands for i in range(n_bands + 1)]
    return tuple((edges[i], edges[i + 1]) for i in range(n_bands))


def _detrend_zero_mean(wins: np.ndarray) -> np.ndarray:
    """Subtract per-window mean. Avoids DC dominating the spectrum."""
    return np.asarray(wins - wins.mean(axis=1, keepdims=True))


def rolling_spectral_band_energies(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    bands: Tuple[Tuple[int, int], ...] | None = None,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Energy in each frequency band of an rfft of the K-window.

    Output shape: ``(len(values), n_bands)`` where ``n_bands = len(bands)``
    (default 3 = lo/mid/hi after dropping DC).

    Energy = ``|rfft(window)|^2`` summed inside the band's bin range.
    Bands default to a 1/6, 1/2, n-split of the non-DC spectrum, which
    matches the convention in `mlframe.training` composite-target FE.
    Pass explicit ``bands=((1, 8), (8, 32), ...)`` for custom splits.

    NaN-safe: non-finite input values are replaced with the per-window
    mean before FFT so a single missing observation in the window
    does not propagate to all bands.
    """
    if bands is None:
        bands = _bands_for(window_K)
    n_bands = len(bands)
    out = np.full((values.size, n_bands), fill_value, dtype=np.float64)
    for _sort_idx_seg, wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        finite_mask = np.isfinite(wins)
        if not finite_mask.all():
            # per-window mean impute
            mu = np.where(
                finite_mask.any(axis=1, keepdims=True),
                np.nanmean(wins, axis=1, keepdims=True),
                0.0,
            )
            wins = np.where(finite_mask, wins, mu)
        if detrend:
            wins = _detrend_zero_mean(wins)
        spec = np.abs(np.fft.rfft(wins, axis=1)) ** 2
        for b, (lo, hi) in enumerate(bands):
            out[write_idx, b] = spec[:, lo:hi].sum(axis=1)
    return out


def rolling_spectral_entropy(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Shannon entropy of the normalised power spectrum per K-window.

    Entropy is in nats (natural log). Higher = energy spread evenly
    across frequencies (noise-like); lower = energy concentrated at
    a few peaks (oscillatory / structured).

    ``H = -sum(p_k * log(p_k))`` where ``p_k = |F_k|^2 /
    sum(|F_k|^2)``. DC bin included by default to match
    ``scipy.signal.welch`` + ``antropy.spectral_entropy`` conventions.
    """
    out = np.full(values.size, fill_value, dtype=np.float64)
    for _sort_idx_seg, wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        finite_mask = np.isfinite(wins)
        if not finite_mask.all():
            mu = np.where(
                finite_mask.any(axis=1, keepdims=True),
                np.nanmean(wins, axis=1, keepdims=True),
                0.0,
            )
            wins = np.where(finite_mask, wins, mu)
        if detrend:
            wins = _detrend_zero_mean(wins)
        spec = np.abs(np.fft.rfft(wins, axis=1)) ** 2
        # Normalise by the window's own power, with no absolute floor: the old 1e-9 and 1e-12 floors are in squared-amplitude
        # units and dominated small-amplitude series (audit 24-F33). A zero-power window has p = 0 everywhere and entropy 0.
        total = spec.sum(axis=1, keepdims=True)
        spec_norm = np.divide(spec, total, out=np.zeros_like(spec), where=total > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(spec_norm > 0, spec_norm * np.log(spec_norm), 0.0)
        ent = -np.sum(plogp, axis=1)
        out[write_idx] = ent
    return out


def rolling_dominant_freq_idx(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Index of the dominant frequency bin (excluding DC) per K-window.

    Returns the argmax of ``|rfft(window)|`` over bins 1..n_freq-1.
    Distance from 1 = how high-frequency the signal is locally.
    """
    out = np.full(values.size, fill_value, dtype=np.float64)
    for _sort_idx_seg, wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        finite_mask = np.isfinite(wins)
        if not finite_mask.all():
            mu = np.where(
                finite_mask.any(axis=1, keepdims=True),
                np.nanmean(wins, axis=1, keepdims=True),
                0.0,
            )
            wins = np.where(finite_mask, wins, mu)
        if detrend:
            wins = _detrend_zero_mean(wins)
        spec = np.abs(np.fft.rfft(wins, axis=1))
        # Skip DC (column 0)
        dom = np.argmax(spec[:, 1:], axis=1) + 1
        out[write_idx] = dom.astype(np.float64)
    return out


def rolling_hf_lf_ratio(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    detrend: bool = True,
    fill_value: float = 1.0,
    clip_range: Tuple[float, float] = (0.0, 100.0),
) -> np.ndarray:
    """Ratio of high-frequency band energy to low-frequency band energy.

    Convenience wrapper around ``rolling_spectral_band_energies`` with
    the default 3-band split: returns ``e_hi / e_lo`` clipped to
    ``clip_range``, or ``fill_value`` where the low band is empty.
    Values >>1 = signal energy concentrated in HF; <<1 = LF-dominated;
    ~1 = balanced. The ratio is scale-invariant, so the same series
    expressed in different units gives the same answer.

    Useful as a single-scalar "smoothness" feature.
    """
    bands = rolling_spectral_band_energies(
        values, group_ids, window_K=window_K, detrend=detrend,
        fill_value=np.nan,
    )
    # bands[:, 0] = lo, bands[:, -1] = hi
    e_lo = bands[:, 0]
    e_hi = bands[:, -1]
    # Guarded by a ZERO test, not by adding a fixed 1e-6. These are unnormalised squared FFT magnitudes, so their
    # units are the square of the input's: on log-returns at amplitude ~1e-3 the band energies land near 1e-8 and
    # the epsilon dominated the denominator entirely, collapsing the ratio to ``e_hi * 1e6`` -- near zero for every
    # row, and different again if the same series is expressed in basis points. The feature became a function of
    # the input's SCALE rather than its spectral balance, with no NaN and no warning, and `clip_range` hid what
    # was left. The `fill_value` default of 1.0 ("balanced") is already the right answer for a genuinely empty
    # low band, which is what the isfinite pass below now handles alone.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(e_lo > 0.0, e_hi / np.where(e_lo > 0.0, e_lo, 1.0), np.nan)
    ratio = np.where(np.isfinite(ratio), ratio, fill_value)
    return np.clip(ratio, clip_range[0], clip_range[1])


_SPEC_CHUNK_WINDOWS: int = 50_000  # windows materialised at once; bounds the (rows, K) detrended matrix and the rfft output (audit 05-F24)


def _spec_chunks(seg: np.ndarray, K: int, detrend: bool, overlap: int = 0):
    """Yield ``(lo, hi, spec)`` over row chunks of a segment's sliding windows, ``spec`` = |rfft|^2 of windows ``lo-overlap .. hi-1``.

    Peak memory is O(chunk * K) instead of O(n_windows * K) for a long entity (a 2M-row group with K=100 needed several 1.6 GB temporaries at once).
    ``overlap=1`` prepends the previous window to every chunk after the first (spectral flux compares neighbouring windows).
    """
    n_win = seg.shape[0] - K + 1
    for lo in range(0, max(n_win, 0), _SPEC_CHUNK_WINDOWS):
        hi = min(lo + _SPEC_CHUNK_WINDOWS, n_win)
        first = max(lo - overlap, 0)
        spec, _ = _spec_pow(seg, K, detrend, first, hi)
        yield lo, hi, spec


def _spec_pow(seg: np.ndarray, K: int, detrend: bool, start: int = 0, stop: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Window into K-stride (windows ``start:stop``), impute NaN per window, optional zero-mean detrend, return |rfft|^2.

    NaN is filled with the mean of the finite values inside each window, not of the whole segment: a segment-wide mean
    would carry future values into every window that precedes them (audit 24-F32). An all-NaN window is filled with 0.
    Helper shared by centroid/bandwidth/rolloff/flatness/flux/periodicity.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    wins = sliding_window_view(seg, K)[start:stop]
    finite_mask = np.isfinite(wins)
    if not finite_mask.all():
        mu = np.where(finite_mask.any(axis=1, keepdims=True), np.nanmean(wins, axis=1, keepdims=True), 0.0)
        wins = np.where(finite_mask, wins, mu)
    if detrend:
        wins = wins - wins.mean(axis=1, keepdims=True)
    return np.abs(np.fft.rfft(wins, axis=1)) ** 2, wins


def rolling_spectral_centroid(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Power-weighted mean bin index per window: ``Sum(k * P_k) / Sum(P_k)``.

    "Where the mass of the spectrum sits": low = LF-dominated, high =
    HF-dominated. Used in audio brightness / timbre, bearing-wear
    monitoring (centroid drifts up as raceway pits develop), road-
    roughness telemetry, EEG alpha-vs-beta shift detection.
    Almost always shipped together with ``rolling_spectral_bandwidth``.
    """
    out = np.full(values.size, fill_value, dtype=np.float64)
    for sort_idx_seg, _wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        seg = values[sort_idx_seg].astype(np.float64)
        for lo, hi, spec in _spec_chunks(seg, window_K, detrend):
            n_freq = spec.shape[1]
            k = np.arange(n_freq, dtype=np.float64)
            denom = spec.sum(axis=1)
            # spec @ k == (spec * k[None, :]).sum(axis=1) but via BLAS gemv (no (rows, n_freq) temporary): 5-30x faster on the reduction, ~1e-16 reduction-order delta.
            out[write_idx[lo:hi]] = safe_div(spec @ k, denom)
    return out


def rolling_spectral_bandwidth(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Power-weighted std of bin index around the centroid.

    "How spread the spectral mass is". Pair with ``rolling_spectral_
    centroid`` for a (location, scale) descriptor of the spectrum as
    a 1D distribution.
    """
    out = np.full(values.size, fill_value, dtype=np.float64)
    for sort_idx_seg, _wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        seg = values[sort_idx_seg].astype(np.float64)
        for lo, hi, spec in _spec_chunks(seg, window_K, detrend):
            n_freq = spec.shape[1]
            k = np.arange(n_freq, dtype=np.float64)
            denom = spec.sum(axis=1)
            centroid = safe_div(spec @ k, denom)  # BLAS gemv; see rolling_spectral_centroid for the equivalence note.
            # variance about centroid
            var = (spec * (k[None, :] - centroid[:, None]) ** 2).sum(axis=1)
            var = safe_div(var, denom)
            out[write_idx[lo:hi]] = np.sqrt(np.clip(var, 0.0, None))
    return out


def rolling_spectral_rolloff(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    percentile: float = 0.85,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Smallest bin k* such that the cumulative power up to k* >= q * total.

    Robust tail descriptor: unlike ``dominant_freq_idx`` it doesn't
    collapse to a single peak; unlike ``centroid`` it isn't pulled by
    distant outliers. Cheap CDF lookup per window.

    Use cases: voiced/unvoiced speech, audio fingerprinting, network
    burstiness, predictive maintenance (rolloff jump = new HF noise
    source even when total energy unchanged).
    """
    if not (0.0 < percentile <= 1.0):
        raise ValueError(f"percentile must be in (0, 1], got {percentile}")
    out = np.full(values.size, fill_value, dtype=np.float64)
    for sort_idx_seg, _wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        seg = values[sort_idx_seg].astype(np.float64)
        for lo, hi, spec in _spec_chunks(seg, window_K, detrend):
            cum = np.cumsum(spec, axis=1)
            # No epsilon here (unlike centroid's denom, `total` is never a divisor in this function): at
            # percentile=1.0 (explicitly allowed by this function's own validation), `target = total + eps`
            # was strictly greater than the true cumulative total at every bin, so `cum >= target` was False
            # everywhere and argmax silently returned bin 0 instead of the correct last bin.
            total = cum[:, -1:]
            targets = percentile * total
            # First column index where cum >= target per row.
            idx = (cum >= targets).argmax(axis=1)
            out[write_idx[lo:hi]] = idx.astype(np.float64)
    return out


def rolling_spectral_flatness(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    detrend: bool = True,
    eps: float = 1e-12,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Wiener entropy: ``geomean(P) / mean(P)``, bounded [0, 1].

    ~0 = pure tone / strong periodicity, ~1 = white-noise-like.
    Distinct from ``rolling_spectral_entropy`` (unbounded in nats);
    flatness is a normalised ratio downstream models prefer.

    ``eps`` is a floor relative to each window's mean power, so the ratio does not depend on the amplitude of the series.
    A zero-power window reports 0.0.

    Use cases: tonal vs noisy regime classifier (engine knock, ECG vs
    noise, voice-activity), volatility regime compression in finance,
    audio codec quality.
    """
    out = np.full(values.size, fill_value, dtype=np.float64)
    for sort_idx_seg, _wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        seg = values[sort_idx_seg].astype(np.float64)
        for lo, hi, spec in _spec_chunks(seg, window_K, detrend):
            # Drop DC bin (always 0 after detrend; would give log(0) noise).
            s = spec[:, 1:]
            a = s.mean(axis=1)
            # eps is relative to each window's own mean power, so the ratio is scale-free; a zero-power window is undefined (NaN).
            floor = a[:, None] * eps
            with np.errstate(divide="ignore", invalid="ignore"):
                log_g = np.log(np.maximum(s, floor)).mean(axis=1)
                flat = np.exp(log_g) / a
            # A zero-power window (e.g. all NaN) has no spectral shape; it reports 0.0 so the output stays finite.
            out[write_idx[lo:hi]] = np.where(a > 0, flat, 0.0)
    return out


def rolling_spectral_flux(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    normalize: bool = True,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """L2 distance between consecutive magnitude spectra: ``Sum_k (|F_k|_t - |F_k|_{t-1})^2``.

    Captures *temporal change of the spectrum* — the derivative side
    that all 4 base spectral features (snapshot statistics) miss.
    Canonical "is something happening NOW?" feature in audio/sensor
    pipelines.

    Use cases: audio onset detection (MIR), change-point in vibration
    monitoring (tool-breakage moment), EEG event detection, regime
    change in market microstructure.

    ``normalize=True`` divides by the sum of both spectra (cosine-like
    bound) so flux is comparable across signal amplitude levels.
    """
    out = np.full(values.size, fill_value, dtype=np.float64)
    for sort_idx_seg, _wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        seg = values[sort_idx_seg].astype(np.float64)
        for lo, hi, spec in _spec_chunks(seg, window_K, detrend, overlap=1):
            mag = np.sqrt(spec)
            # Flux at window r = sum over k of (mag[r, k] - mag[r-1, k])^2; window 0 of the segment has no previous -> NaN. Chunks after the first
            # carry the previous window as their first row, so their flux rows are windows lo .. hi-1 exactly.
            diff = mag[1:] - mag[:-1]
            flux = (diff**2).sum(axis=1)
            if normalize:
                tot = mag[1:].sum(axis=1) + mag[:-1].sum(axis=1)
                flux = safe_div(flux, tot)
            # write_idx points to the LAST-position anchor for each window; the flux rows map to windows max(lo, 1) .. hi-1.
            out[write_idx[max(lo, 1) : hi]] = flux
    return out


def rolling_periodicity_score(
    values: np.ndarray,
    group_ids: np.ndarray,
    window_K: int = 100,
    *,
    exclude_lag_zero: bool = True,
    detrend: bool = True,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Periodicity strength via autocorrelation (Wiener-Khinchin).

    ACF = irfft(|rfft(window)|^2). Score =
    ``max(ACF[lag>0]) / mean(|ACF[lag>0]|)``. High = strong repeating
    pattern at SOME lag (no need to know which); low = aperiodic.

    Use cases: rhythmic pattern detection without committing to a
    fundamental (HRV breathing-rate coupling, motor cycle counting
    from accelerometer, recurring fault signatures, periodic-vs-
    aperiodic user behaviour).
    """
    out = np.full(values.size, fill_value, dtype=np.float64)
    for sort_idx_seg, _wins, write_idx in per_group_sliding_window(
        values, group_ids, window_K=window_K,
    ):
        seg = values[sort_idx_seg].astype(np.float64)
        for lo, hi, spec in _spec_chunks(seg, window_K, detrend):
            acf = np.fft.irfft(spec, n=window_K, axis=1)
            # Use first half (lags 0 .. K//2) where ACF is meaningful.
            half = window_K // 2
            start = 1 if exclude_lag_zero else 0
            acf_lags = acf[:, start : half + 1]
            peak = np.abs(acf_lags).max(axis=1)
            mean_abs = np.abs(acf_lags).mean(axis=1)
            out[write_idx[lo:hi]] = safe_div(peak, mean_abs)
    return out
