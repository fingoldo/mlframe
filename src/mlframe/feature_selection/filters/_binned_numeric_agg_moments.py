"""Per-cell and global moment kernels of the binned numeric aggregation FE (carved out of _binned_numeric_agg_fe for its size; re-exported there)."""

from __future__ import annotations

import numpy as np
from collections.abc import Sequence
from mlframe.utils.numeric_floors import SD_FLOOR
from numba import njit


@njit(cache=True, nogil=True)
def _per_cell_count_sum_njit(codes, v, n_cells):
    """Per-cell ``(cnt, s1)`` only -- pass 1 of the two-pass stable scheme, with the dead higher moments gone.

    Accumulates in the same row order as :func:`_per_cell_raw_moments_njit`, so ``cnt`` and ``s1`` are
    bit-identical to that kernel's first two outputs.
    """
    n_cells = int(n_cells)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    cnt = np.zeros(n_cells, dtype=np.float64)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    s1 = np.zeros(n_cells, dtype=np.float64)
    for i in range(codes.shape[0]):
        c = codes[i]
        cnt[c] += 1.0
        s1[c] += v[i]
    return cnt, s1


@njit(cache=True, nogil=True)
def _per_cell_raw_moments_njit(codes, v, n_cells):
    """One-pass per-cell raw moment accumulator: returns ``(cnt, s1, s2, s3, s4)`` each ``(n_cells,)``.

    Replaces the per-cell-stats path's FOUR separate ``np.bincount(weights=v**k)`` passes (each a full
    array power + histogram) with a SINGLE O(n) walk. ``s_k = sum(v**k)`` per cell; the powers are built
    by repeated multiplication (``x2=x*x``; ``s3+=x2*x``; ``s4+=x2*x2``) - matches ``np.bincount(v*v)``
    for s2 exactly; s3/s4 differ from numpy ``v**3``/``v**4`` only at the last ULP, far below the
    quantile-bin resolution the moments feed, so the engineered codes are unchanged."""
    n_cells = int(n_cells)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    cnt = np.zeros(n_cells, dtype=np.float64)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    s1 = np.zeros(n_cells, dtype=np.float64)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    s2 = np.zeros(n_cells, dtype=np.float64)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    s3 = np.zeros(n_cells, dtype=np.float64)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    s4 = np.zeros(n_cells, dtype=np.float64)
    for i in range(codes.shape[0]):
        c = codes[i]
        x = v[i]
        x2 = x * x
        cnt[c] += 1.0
        s1[c] += x
        s2[c] += x2
        s3[c] += x2 * x
        s4[c] += x2 * x2
    return cnt, s1, s2, s3, s4


@njit(cache=True, nogil=True)
def _per_cell_centered_moments_njit(codes, v, cell_mean, n_cells):
    """One-pass per-cell CENTERED moment accumulator: given each cell's already-computed mean (indexed
    by cell id), returns ``(cm2, cm3, cm4)`` each ``(n_cells,)`` -- ``sum((x-mean_c)^k)`` per cell for
    k=2,3,4. Numerically stable (no raw-power cancellation) -- the whole-array analog of
    :func:`_centered_moments_njit`, whose own docstring documents the measured catastrophic failure of
    the raw-moment binomial-expansion form this replaces in :func:`_derive_cell_stats`."""
    n_cells = int(n_cells)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    cm2 = np.zeros(n_cells, dtype=np.float64)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    cm3 = np.zeros(n_cells, dtype=np.float64)
    # Intentional float64: moment accumulator (sum of powers) kept f64 for the centred-moment cancellation; the policy dtype would lose the higher moments.
    cm4 = np.zeros(n_cells, dtype=np.float64)
    for i in range(codes.shape[0]):
        c = codes[i]
        d = v[i] - cell_mean[c]
        d2 = d * d
        cm2[c] += d2
        cm3[c] += d2 * d
        cm4[c] += d2 * d2
    return cm2, cm3, cm4


def _per_cell_moments_stable(codes: np.ndarray, v: np.ndarray, n_cells: int) -> tuple:
    """Per-cell ``(cnt, mean, cm2, cm3, cm4)`` via the numerically-stable two-pass scheme: pass 1
    (:func:`_per_cell_raw_moments_njit`, cnt/s1 only used) gets each cell's mean -- a plain additive sum,
    safe from cancellation; pass 2 (:func:`_per_cell_centered_moments_njit`) accumulates CENTERED powers
    directly. Feeds :func:`_derive_cell_stats`."""
    codes_i = np.ascontiguousarray(codes, dtype=np.int64)
    # Intentional float64: moment-kernel input (centred moments) kept f64, paired with the accumulators above.
    v_f = np.ascontiguousarray(v, dtype=np.float64)
    # The pruned twin: this pass needs only `cnt` and `s1`, and the full kernel also accumulated s2, s3 and s4
    # -- 2.5x the arithmetic and three unused `np.zeros(n_cells)` per call, on a kernel `fit_binned_numeric_agg`
    # runs once per fold per (group_col, agg_col) pair. Bit-identical by construction: same row order, same adds.
    # The GPU twin already bincounts only cnt and s1, so this was a host-only gap.
    cnt, s1 = _per_cell_count_sum_njit(codes_i, v_f, int(n_cells))
    mean = s1 / np.maximum(cnt, 1.0)
    cm2, cm3, cm4 = _per_cell_centered_moments_njit(codes_i, v_f, mean, int(n_cells))
    return cnt, mean, cm2, cm3, cm4


SUPPORTED_STATS = ("mean", "std", "skew", "kurt")


def _derive_cell_stats(cnt: np.ndarray, mean: np.ndarray, cm2: np.ndarray, cm3: np.ndarray, cm4: np.ndarray, stats: Sequence[str]) -> dict:
    """Derive per-cell statistics from ``(cnt, mean, cm2, cm3, cm4)`` -- CENTERED moment sums (see
    :func:`_per_cell_moments_stable` / :func:`_per_cell_centered_moments_njit`), not the raw-power form this
    replaced: the raw-power binomial-expansion derivation (``s3/n - 3*mean*s2/n + 2*mean**3``)
    is catastrophically unstable on large-offset/small-scale columns -- the exact bug class already fixed for
    the whole-column global stats (:func:`_global_stats_all`) and target-encoding's per-category moments
    (``_target_encoding_fe.py``), confirmed live here too via a 1e13-scale skew/kurt error on synthetic data
    with a large per-cell offset. No ``+1e-12`` epsilon pad on the skew/kurt denominators either (that pad
    corrupts an already-small-but-correctly-computed denominator by ~30-100% once cancellation itself is
    fixed -- see the target-encoding fix's own docstring for the same finding); the ``std > 1e-9`` /
    ``m2 > 1e-12`` guards already bound the denominator away from true zero.

    Empty cells get NaN (caller substitutes the global value)."""
    safe = np.maximum(cnt, 1.0)
    out: dict = {}
    need_hi = any(s in ("std", "skew", "kurt") for s in stats)
    if need_hi:
        m2 = cm2 / safe
        std = np.sqrt(np.maximum(m2, 0.0))
    for stat in stats:
        if stat == "mean":
            raw = mean
        elif stat == "std":
            raw = std
        elif stat == "skew":
            m3 = cm3 / safe
            # np.where evaluates BOTH branches elementwise before selecting, so m3/std**3 still runs
            # (and warns) on the std<=1e-9 cells even though their result is discarded -- suppress the
            # resulting divide/invalid RuntimeWarning locally rather than at every one of this
            # function's callers; the discarded values are never read.
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = np.where(std > 1e-9, m3 / std**3, 0.0)
        elif stat == "kurt":
            m4 = cm4 / safe
            with np.errstate(divide="ignore", invalid="ignore"):
                raw = np.where(m2 > 1e-12, m4 / (m2 * m2) - 3.0, 0.0)
        else:
            raise ValueError(f"binned_numeric_agg stat {stat!r} not in {SUPPORTED_STATS}")
        out[stat] = np.where(cnt > 0, raw, np.nan)
    return out


def _global_stat(v: np.ndarray, stat: str) -> float:
    """Fallback statistic computed over the whole (finite-valued) column, used to fill empty bin cells at fit/apply time."""
    vf = v[np.isfinite(v)]
    if vf.size == 0:
        return 0.0
    if stat == "mean":
        return float(np.mean(vf))
    if stat == "std":
        return float(np.std(vf))
    from scipy.stats import kurtosis, skew

    sd = float(np.std(vf))
    if sd <= SD_FLOOR:
        return 0.0
    if stat == "skew":
        return float(skew(vf)) if vf.size > 2 else 0.0
    if stat == "kurt":
        return float(kurtosis(vf)) if vf.size > 3 else 0.0
    return 0.0


@njit(cache=True, nogil=True)
def _centered_moments_njit(vf: np.ndarray) -> tuple:
    """Two-pass (mean, then centred sums) computation of ``(mean, sum((x-mean)^2), sum((x-mean)^3),
    sum((x-mean)^4))`` over the WHOLE array in one njit call.

    bench-attempt-rejected (2026-08-04): a single-pass RAW-moment form (``sum(x)``/``sum(x**2)``/
    ``sum(x**3)``/``sum(x**4)``, deriving centred moments via the textbook binomial expansion - the same
    approach :func:`_derive_cell_stats` uses for per-cell stats) was measured CATASTROPHICALLY WRONG on
    columns with a large mean relative to their spread (e.g. offset~1e4, std~1e-3): skew/kurt errors up to
    15 orders of magnitude on synthetic data, from the classic large-nearly-equal-numbers cancellation in
    ``sum(x**k) - k*mean*sum(x**(k-1)) + ...``. This two-pass form (mean first, then accumulate CENTRED
    powers ``(x-mean)**k`` directly - no expansion, no cancellation) is what scipy's own skew/kurtosis
    implementation does internally, and is what this function replicates. Still only 2 full traversals
    instead of 4 (one per separately-called stat), the real win this fusion targets."""
    n = vf.shape[0]
    s = 0.0
    for i in range(n):
        s += vf[i]
    mean = s / n
    s2 = 0.0
    s3 = 0.0
    s4 = 0.0
    for i in range(n):
        d = vf[i] - mean
        d2 = d * d
        s2 += d2
        s3 += d2 * d
        s4 += d2 * d2
    return mean, s2, s3, s4


def _global_stats_all(v: np.ndarray, needed: Sequence[str]) -> dict:
    """Fused replacement for calling :func:`_global_stat` separately per stat.

    ``{s: _global_stat(v, s) for s in needed}`` pays one INDEPENDENT full-array pass per stat -
    ``np.mean``, ``np.std`` (recomputes mean internally), ``scipy.stats.skew``/``kurtosis`` (each
    recomputes mean + variance internally) - up to 4 full traversals of the same column for the
    ``SUPPORTED_STATS`` default. This instead calls :func:`_centered_moments_njit` (mean pass + one fused
    centred-power pass) - 2 traversals total, numerically stable (see that function's docstring for the
    catastrophic-cancellation failure of the naive raw-moment-expansion alternative). Verified against the
    original per-stat calls across 30 synthetic scenarios spanning extreme scale/offset combinations, incl.
    NaN-mixed and constant columns."""
    vf = v[np.isfinite(v)]
    n = vf.shape[0]
    if n == 0:
        return {s: 0.0 for s in needed}
    if not any(s in ("std", "skew", "kurt") for s in needed):
        # mean-only request: skip the centred-moment kernel entirely (no second pass needed).
        return {"mean": float(np.mean(vf))}
    vmin = float(vf.min())
    vmax = float(vf.max())
    if vmin == vmax:
        # Constant-column fast path: sequential float summation of n copies of the SAME value is not
        # always bit-exact to n*value (accumulator rounding drift for large n / certain values), which can
        # leave `mean` a few ULP off `value` and inflate std from a true 0 to a tiny-but->1e-12 epsilon on
        # a huge-offset column, blowing up skew/kurt as (near-zero)/(near-zero)^k. Skip the kernel and
        # numpy's own mean/std entirely; this matches BOTH exactly by construction (variance of a constant
        # set is exactly 0, no accumulation involved).
        out_const: dict = {}
        if "mean" in needed:
            out_const["mean"] = vmin
        if "std" in needed:
            out_const["std"] = 0.0
        if "skew" in needed:
            out_const["skew"] = 0.0
        if "kurt" in needed:
            out_const["kurt"] = 0.0
        return out_const
    # Intentional float64: moment-kernel input (centred moments) kept f64, paired with the accumulators above.
    from ._binned_numeric_agg_fe_ktc import centered_moments_auto

    mean, s2, s3, s4 = centered_moments_auto(vf)
    out: dict = {}
    if "mean" in needed:
        out["mean"] = mean
    var = s2 / n
    std = float(var**0.5)
    if "std" in needed:
        out["std"] = std
    if std <= 1e-12:
        if "skew" in needed:
            out["skew"] = 0.0
        if "kurt" in needed:
            out["kurt"] = 0.0
        return out
    if "skew" in needed:
        m3 = s3 / n
        out["skew"] = (m3 / std**3) if n > 2 else 0.0
    if "kurt" in needed:
        m4 = s4 / n
        out["kurt"] = (m4 / (var * var) - 3.0) if n > 3 else 0.0
    return out
