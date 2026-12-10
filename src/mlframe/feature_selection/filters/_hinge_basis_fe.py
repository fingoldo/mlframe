"""Hinge / piecewise-linear change-point basis FE.

A NEW univariate operator for a signal shape the catalog cannot capture: a
**slope change at a data-dependent threshold** ``y = a*x + b*max(x - tau, 0)``
(pricing tiers, dose-response, saturation). The closest existing operators all
have the WRONG form for a sharp kink:

* ``numeric_rounding`` -> flat steps (piecewise-CONSTANT, not piecewise-linear);
* cubic B-spline -> smooth + FIXED quantile knots that round off a sharp kink at
  a non-knot location;
* orthogonal polynomials -> need a high degree to approximate a kink and ring
  (Gibbs) around it.

Mechanism
---------
Detect 1-2 breakpoints ``tau`` per column by scanning candidate quantile cuts for
the max DROP in a 2-segment linear-fit SSE (a slope-aware stump): for each
candidate cut ``c`` fit ``y ~ [1, x, max(x - c, 0)]`` and keep the ``c`` whose
residual SSE is smallest. The detected ``tau`` is then emitted as the closed-form
basis legs ``relu(x - tau) = max(x - tau, 0)`` and ``relu(tau - x) = max(tau - x,
0)`` (optionally an indicator ``1[x > tau]``). Stacking the per-tau relu legs
yields an ADAPTIVE-KNOT piecewise-linear basis (knots placed where the slope
actually changes, unlike the spline's fixed quantile knots).

Leak-safe replay
----------------
The recipe (kind ``"hinge_basis"``) stores only ``{tau, side}`` - NO y - so
``transform`` replay is the pure function ``np.maximum(x - tau, 0)`` /
``np.maximum(tau - x, 0)`` / ``(x > tau)``. The breakpoint search consumes y at
FIT time (like every supervised FE here - spline knot selection, Fourier
frequency detection) but the emitted COLUMN VALUE does not depend on y, so the
replayed feature is leakage-free by construction.

Gates
-----
A hinge has a genuinely DIFFERENT LINEAR SHAPE from raw x, so unlike the
MI-invariant isotonic / RankGauss operators it clears the normal MI-uplift gate
over raw x. On top of that the detector runs a HELD-OUT tau-validation on the
``%3`` stride split (the same split the adaptive-Fourier detector uses): the
breakpoint is RANKED on the train rows and the 2-segment fit's held-out R^2
uplift over a 1-segment (plain linear) fit must clear a floor on the held-out
rows - a chance breakpoint that fits a train slice but not the held-out slice is
rejected, so pure noise admits no hinge. On a MONOTONE target a hinge can be
near-collinear with raw x; the downstream cross-stage Spearman dedup drops it
(verified, no duplicate columns survive).

Mirrors the spline / Fourier extra-basis FE module
(``_orthogonal_univariate_fe._orth_extra_basis_fe``): ``generate_hinge_features``
emits columns + per-column fit meta, ``hybrid_hinge_fe_with_recipes`` scores by
MI uplift, applies the same two-gate (uplift + noise-aware MAD floor) chain, and
returns ``EngineeredRecipe`` objects for leak-safe transform-time replay.
"""
from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

import logging
import os
from typing import TYPE_CHECKING, Any, Optional
from collections.abc import Sequence

import numpy as np
from ._fe_frame_ops import fe_frame_from_columns
from mlframe.utils.array_shape import size_of
from mlframe._numerical_floors import VARIANCE_FLOOR
import pandas as pd
from numba import njit, prange

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

logger = logging.getLogger(__name__)

__all__ = [
    "generate_hinge_features",
    "hybrid_hinge_fe_with_recipes",
    "build_hinge_basis_recipe",
    "_apply_hinge_basis",
    "_detect_hinge_breakpoints",
    "_hinge_slope_change_plausible",
]


# Candidate-cut grid: inner quantiles of x. We avoid the extreme tails (a cut at
# the 1st / 99th percentile leaves a near-empty segment whose slope is pure
# noise) by scanning the inner ``[lo_q, hi_q]`` band.
_HINGE_CAND_Q_LO: float = 0.10
_HINGE_CAND_Q_HI: float = 0.90
_HINGE_N_CANDIDATES: int = 24
# Minimum rows on EACH side of a candidate cut for its segment slope to be
# trustworthy. Below this a "breakpoint" is fitting a handful of tail points.
_HINGE_MIN_SEG_ROWS: int = 30
# Held-out R^2-uplift floor: the 2-segment (hinge) fit must beat the 1-segment
# (plain linear) fit by at least this much OOS R^2 on the %3 stride slice. A
# chance kink fits a train slice but adds ~0 OOS over plain linear, so this
# rejects spurious breakpoints. Calibrated on the noise control (pure-noise
# x vs noise y: held-out uplift ~0, well below the floor) vs the slope-change
# fixture (uplift ~0.3+). Conservative 0.02 leaves a wide margin both ways.
_HINGE_MIN_HELDOUT_R2_UPLIFT: float = 0.02
# N-gate: below this row count a held-out slice is too small to validate a
# breakpoint reliably (mirrors the adaptive-Fourier >=800 philosophy, but a
# hinge needs far fewer rows than a multi-tone periodogram, so 200 suffices).
_HINGE_MIN_ROWS: int = 200
# COST PRE-CHECK (default-on dispatch): the full per-column scan is
# ``_HINGE_N_CANDIDATES`` (=24) lstsq solves - the stage hotspot (~2.2 ms/col).
# Default-ON over WIDE data (p=50+) would multiply that across every column even
# though almost all carry NO slope change. Before the full scan we run a CHEAP
# 3-cut probe: fit the 2-segment hinge at just the 0.3 / 0.5 / 0.7 quantiles and
# take the best whole-data SSE drop over plain linear (fraction of total SSE). If
# even the best of these 3 cuts barely beats the line, no inner cut will clear
# the held-out gate either, so we skip the 24-cut scan entirely. 3 lstsq vs 24
# -> ~8x cheaper on the common (no-kink) column, and the genuine slope-change
# column always trips the probe (a real kink lifts the SSE-drop far above the
# floor at the nearest of the 3 coarse cuts). The full scan still runs on any
# column that passes, so tau precision is unchanged where a kink exists.
_HINGE_PRECHECK_QS: tuple = (0.30, 0.50, 0.70)
# Min whole-data SSE-drop fraction (1 - SSE_hinge/SSE_linear) at the best coarse
# probe cut for the full scan to be worth running. A genuine slope change drops
# the in-sample SSE by tens of percent at a coarse cut near the kink; pure noise
# and a purely-linear column drop ~0 (measured < 1e-3 -> skipped). 0.005 is well
# below the held-out admission floor's in-sample footprint, so the probe is a
# CONSERVATIVE pre-filter: it NEVER vetoes a column the full held-out gate would
# have admitted (it only short-circuits the obviously-flat columns). A smooth
# curve like x^2 DOES dent the line at a coarse cut and so PASSES the probe -
# that is correct: the probe is a cheap "worth scanning?" test, not the admission
# gate. The held-out tau-validation + the self-limiting support-protection (raw
# source must survive the screen) are what keep a smooth/quadratic column from
# adding a spurious hinge to support_ (verified end-to-end: x^2 -> 0 legs kept).
# Measured: slope-change probe drop ~0.5; noise/linear < 1e-3.
_HINGE_PRECHECK_MIN_SSE_DROP: float = 0.005


def _linear_qr_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """QR fit of ``y ~ [1, x]``: returns ``(Q, r_y, sse)`` where ``Q`` is the thin QR factor of ``B=[1,x]``,
    ``r_y = y - Q @ (Q.T @ y)`` is the residual after projecting out the linear design, and ``sse = r_y @ r_y``.

    Same numeric path (QR + projection) that ``_detect_hinge_breakpoints``'s round-0 FWL scan uses for its
    fixed design block (``extra_legs`` empty on round 0 -> ``B=[1,x]`` there is IDENTICAL to this one), so a
    caller needing both the precheck's SSE and round-0's projection basis can share ONE factorization instead
    of computing it twice via two different numerical paths (this used to be lstsq here vs QR there)."""
    B = stack_columns([np.ones_like(x), x])
    Q, _ = np.linalg.qr(B)
    r_y = y - Q @ (Q.T @ y)
    return Q, r_y, float(r_y @ r_y)


def _hinge_slope_change_plausible(
    x: np.ndarray, y: np.ndarray,
    *, qs: Sequence[float] = _HINGE_PRECHECK_QS,
    min_sse_drop: float = _HINGE_PRECHECK_MIN_SSE_DROP,
    qr_out: Optional[dict] = None,
) -> bool:
    """Cheap O(len(qs)) gate: is a slope change plausible enough to justify the
    full ``_HINGE_N_CANDIDATES``-cut scan?

    Fit the continuous 2-segment hinge at just ``qs`` (default 3 coarse inner
    quantiles) on the WHOLE column and keep the best fractional SSE drop over the
    plain-linear fit. Returns True iff that best drop clears ``min_sse_drop``.
    The full scan + the held-out tau-validation downstream are unchanged; this
    only SKIPS the scan for a column whose best coarse cut cannot even dent the
    line (the common case on wide data), so default-on does not bloat wide fits.
    A genuine kink trips at least one of the coarse cuts well above the floor.

    ``qr_out``, when passed an empty dict, is populated with ``{"Q", "r_y", "sse_B"}`` - the round-0 QR
    factorization of ``B=[1,x]`` this precheck already computes for ``sse_lin`` - so
    ``_detect_hinge_breakpoints`` can reuse it for round 0 instead of re-factoring the identical design."""
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    x = np.asarray(x, dtype=np.float64).ravel()
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    y = np.asarray(y, dtype=np.float64).ravel()
    n = x.size
    if n != y.size or n < _HINGE_MIN_ROWS:
        return False
    Q, r_y, sse_lin = _linear_qr_fit(x, y)
    if not np.isfinite(sse_lin) or sse_lin <= VARIANCE_FLOOR:
        # Plain linear already fits perfectly (or degenerate y) -> a hinge cannot
        # add a second slope; skip.
        return False
    if qr_out is not None:
        qr_out["Q"] = Q
        qr_out["r_y"] = r_y
        qr_out["sse_B"] = sse_lin
    try:
        # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
        cuts = np.unique(np.quantile(x, np.asarray(qs, dtype=np.float64)))
    except Exception as e:
        log_throttle(logger, "_hinge_basis_fe._hinge_slope_change_plausible", logging.WARNING, "hinge candidate cut-quantile computation failed, no hinge candidate produced: %s", e)
        return False
    best_drop = 0.0
    # PERF FIX (incidental to a profiling cycle): this loop used to call ``_segmented_sse`` (a
    # fresh ``np.linalg.lstsq`` per cut) even though the precheck ALREADY has the QR factorization (``Q``,
    # ``r_y``) of the fixed design ``B=[1,x]`` from ``_linear_qr_fit`` right above -- exactly the projection
    # basis ``_detect_hinge_breakpoints``'s round-0 FWL scan uses to score each cut in one rank-1 update
    # instead of a full solve (see that function's docstring). The precheck's own 3-cut loop just never got
    # the same treatment. A 2M-row cProfile (combo c0417_7a16cb7d) caught ``_segmented_sse`` costing 13.7s
    # cumtime across 74 calls (~2.6s pure self-time in the column_stack/lstsq call overhead alone) -- all of
    # it from HERE, since the main scan already uses the FWL path exclusively. Replaced with the identical
    # FWL rank-1 update (``sse_h = sse_lin - (r_relu.r_y)^2 / (r_relu.r_relu)``): bit-identical math to the
    # full lstsq SSE (FP reduction order ~1e-12, the same tolerance already accepted for the main scan), no
    # per-cut QR/lstsq at all. ``_segmented_sse`` itself is kept as the full-lstsq reference this FWL update is pinned against
    # (tests/feature_selection/filters/test_segmented_sse_fwl_parity.py) -- this only rewires ITS caller.
    for c in cuts:
        n_right = int(np.count_nonzero(x > c))
        if n_right < _HINGE_MIN_SEG_ROWS or (n - n_right) < _HINGE_MIN_SEG_ROWS:
            continue
        relu = np.maximum(x - c, 0.0)
        r_relu = relu - Q @ (Q.T @ relu)
        denom = float(r_relu @ r_relu)
        if denom < VARIANCE_FLOOR:
            sse_h = sse_lin
        else:
            num = float(r_relu @ r_y)
            sse_h = sse_lin - num * num / denom
        if not np.isfinite(sse_h):
            continue
        drop = 1.0 - sse_h / sse_lin
        if drop > best_drop:
            best_drop = drop
    return bool(best_drop >= float(min_sse_drop))


def _segmented_sse(x: np.ndarray, y: np.ndarray, tau: float) -> float:
    """Residual SSE of the 2-segment continuous piecewise-linear fit
    ``y ~ [1, x, max(x - tau, 0)]`` (a slope CHANGE at ``tau``, continuous at
    the knot). Returns ``inf`` on a degenerate design (so the caller's argmin
    skips it)."""
    relu = np.maximum(x - tau, 0.0)
    A = stack_columns([np.ones_like(x), x, relu])
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    except Exception as e:
        logger.debug("_segmented_sse: lstsq failed for tau=%.6g, returning inf (caller's argmin skips it): %s", tau, e)
        return float("inf")
    resid = y - A @ coef
    return float(resid @ resid)


def _heldout_hinge_r2_uplift(
    x: np.ndarray, y: np.ndarray, tau: float, prev_taus: "Sequence[float]" = (),
) -> float:
    """Held-out R^2 uplift of the 2-segment hinge fit over the 1-segment linear
    fit, validated on the ``%3`` stride slice.

    Both models are FIT on the train rows (``idx % 3 != 0``) and SCORED on the
    held-out rows (``idx % 3 == 0``). Returns ``R2_hinge_val - R2_linear_val``.
    A genuine slope change lifts the held-out R^2 (the relu leg captures
    variance the plain line cannot); a chance kink over-fits the train slice and
    adds ~0 (often slightly negative) OOS, so the uplift sits below the floor.
    The split is the SAME deterministic stride the adaptive-Fourier detector
    uses - no RNG, so the validation is reproducible and recipe-free.

    ``prev_taus`` are the breakpoints already accepted in earlier rounds: the baseline then is ``[1, x, relu(x - t) for t in prev_taus]`` and the candidate adds
    ``relu(x - tau)`` to it, so the uplift measures a genuinely NEW slope change instead of a re-explanation of an accepted kink.
    """
    n = x.size
    if n < _HINGE_MIN_ROWS:
        return 0.0
    idx = np.arange(n)
    va = (idx % 3) == 0
    tr = ~va
    if int(tr.sum()) < 32 or int(va.sum()) < 16:
        return 0.0
    x_tr, y_tr = x[tr], y[tr]
    x_va, y_va = x[va], y[va]
    yv_ss = float(np.sum((y_va - y_va.mean()) ** 2))
    if yv_ss < VARIANCE_FLOOR:
        return 0.0

    def _val_r2(design_fn) -> float:
        """Fit an OLS model on the train split's design matrix (``design_fn(x_tr)``) and return its held-out R^2 on the val split; ``-inf`` if lstsq fails."""
        A_tr = design_fn(x_tr)
        A_va = design_fn(x_va)
        try:
            coef, *_ = np.linalg.lstsq(A_tr, y_tr, rcond=None)
        except Exception as e:
            log_throttle(logger, "_hinge_basis_fe._val_r2", logging.WARNING, "_val_r2: train-split lstsq failed, returning -inf so this design loses the comparison: %s", e)
            return -np.inf
        pred = A_va @ coef
        sse = float(np.sum((y_va - pred) ** 2))
        return 1.0 - sse / yv_ss

    prev = [float(t) for t in prev_taus]
    r2_lin = _val_r2(lambda xx: stack_columns([np.ones_like(xx), xx, *[np.maximum(xx - t, 0.0) for t in prev]]))
    r2_hinge = _val_r2(lambda xx: stack_columns([np.ones_like(xx), xx, *[np.maximum(xx - t, 0.0) for t in prev], np.maximum(xx - tau, 0.0)]))
    if not (np.isfinite(r2_lin) and np.isfinite(r2_hinge)):
        return 0.0
    return float(r2_hinge - r2_lin)


@njit(cache=True, nogil=True)
def _is_already_found(c: float, found_arr: np.ndarray) -> bool:
    """True when ``c`` lies within 1e-9 of a breakpoint already accepted this fit."""
    for fi in range(found_arr.shape[0]):
        d = c - found_arr[fi]
        if d < 0:
            d = -d
        if d < 1e-9:
            return True
    return False


@njit(cache=True, nogil=True)
def _hinge_cut_sse(Q: np.ndarray, r_y: np.ndarray, sse_B: float, x: np.ndarray, c: float, min_seg_rows: int, found_arr: np.ndarray) -> float:
    """FWL SSE of the hinge design at cut ``c``; ``inf`` when the cut fails the segment-size or already-found gates."""
    n = x.shape[0]
    k = Q.shape[1]
    n_right = 0
    for i in range(n):
        if x[i] > c:
            n_right += 1
    if n_right < min_seg_rows or (n - n_right) < min_seg_rows:
        return np.inf
    if _is_already_found(c, found_arr):
        return np.inf
    qr = np.zeros(k)
    for j in range(k):
        s = 0.0
        for i in range(n):
            relu_i = x[i] - c
            if relu_i < 0.0:
                relu_i = 0.0
            s += Q[i, j] * relu_i
        qr[j] = s
    rr_dot_rr = 0.0
    rr_dot_ry = 0.0
    for i in range(n):
        relu_i = x[i] - c
        if relu_i < 0.0:
            relu_i = 0.0
        proj_i = 0.0
        for j in range(k):
            proj_i += Q[i, j] * qr[j]
        r_relu_i = relu_i - proj_i
        rr_dot_rr += r_relu_i * r_relu_i
        rr_dot_ry += r_relu_i * r_y[i]
    if rr_dot_rr < VARIANCE_FLOOR:
        return sse_B
    return sse_B - (rr_dot_ry * rr_dot_ry) / rr_dot_rr


@njit(cache=True, parallel=True, nogil=True)
def _hinge_cut_scan_njit(Q: np.ndarray, r_y: np.ndarray, sse_B: float, x: np.ndarray, cand: np.ndarray, min_seg_rows: int, found_arr: np.ndarray) -> tuple:
    """``prange``-parallel fusion of the per-candidate-cut FWL scan loop in :func:`_detect_hinge_breakpoints`.

    That loop was a plain Python ``for c in cand:`` walking up to ``_HINGE_N_CANDIDATES`` (=24) candidates,
    each doing a handful of numpy calls (``count_nonzero``, two matrix-vector products via ``Q @ (...)``, two
    dot products) -- correct FWL math (see that function's docstring), but paying Python-level dispatch
    overhead per cut on top of already-small per-cut numpy calls. A 2M-row cProfile (combo `c0412`) caught
    `_detect_hinge_breakpoints` itself (not a callee) at 48.0s tottime / 97 calls -- the loop body running
    directly in this function's own frame. Candidates are mutually independent given the fixed
    ``Q``/``r_y``/``sse_B`` (computed once per round, outside this loop), so this fuses the whole scan into
    ONE `prange`-parallel njit call: each candidate's ``n_right`` count, ``relu`` construction, and the two
    O(n*k) projection reductions run in a private per-candidate accumulator, with the argmin taken over the
    per-candidate SSEs afterward (avoids a cross-thread running-min race). Recomputes ``relu`` twice (once
    accumulating ``Q.T @ relu``, once forming ``r_relu``) rather than materialising an ``(n,)`` array, to
    keep the per-candidate working set O(k) instead of O(n) under ``prange``.

    Returns ``(best_tau, best_sse)`` with ``best_tau = nan`` when no candidate clears the ``min_seg_rows`` /
    already-found-tau gates (caller's contract for "no valid cut", mirroring the original loop's
    ``best_tau is None``). Verified bit-identical `tau` and ~1e-14 relative `sse` (well within the FWL
    identity's own already-documented ~1e-12 FP-reorder tolerance) against the original Python loop across
    40 synthetic scenarios (varying `n`, design width `k`, and already-found taus) -- see
    ``bench_hinge_cut_scan.py``. 2.4x (serial) / 14x (this parallel form) faster at n=2M/24 candidates."""
    m = cand.shape[0]
    sse_out = np.full(m, np.inf)
    for ci in prange(m):
        sse_out[ci] = _hinge_cut_sse(Q, r_y, sse_B, x, cand[ci], min_seg_rows, found_arr)
    best_ci = -1
    best_sse = np.inf
    for ci in range(m):
        if sse_out[ci] < best_sse:
            best_sse = sse_out[ci]
            best_ci = ci
    if best_ci < 0:
        return np.nan, best_sse
    return cand[best_ci], best_sse


def _detect_hinge_breakpoints(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_breakpoints: int = 2,
    min_heldout_r2_uplift: float = _HINGE_MIN_HELDOUT_R2_UPLIFT,
    scan_on_train_rows: bool = True,
) -> list[float]:
    """Detect up to ``max_breakpoints`` slope-change locations ``tau`` in ``x``.

    Greedy: each round scans the inner-quantile candidate cuts for the one whose
    continuous 2-segment fit minimises residual SSE on the train rows (``idx % 3 != 0``, the rows the held-out gate fits on; ``scan_on_train_rows=False`` restores the legacy all-row scan whose tau is optimistic against the held-out gate),
    HELD-OUT-validates it (the 2-segment fit must beat plain linear by
    ``min_heldout_r2_uplift`` OOS on the ``%3`` slice), and if it passes ADDS the
    relu leg of that ``tau`` to the running design so the next round detects a
    SECOND, distinct slope change in the residual structure. Stops at
    ``max_breakpoints`` or the first ``tau`` that fails the held-out gate.

    Returns the validated breakpoint list (possibly empty). Pure noise -> the
    first candidate fails the held-out uplift gate -> empty list (no hinge).

    Perf (cProfile p=20 n=4000): the full scan is the stage hotspot, originally dominated by a per-candidate ``np.linalg.lstsq``. Two stacked optimisations:
    (1) a cheap 3-cut pre-check (:func:`_hinge_slope_change_plausible`) runs FIRST and short-circuits the 24-cut scan for any column without a plausible slope change
    (the common case on wide data) - ~8x fewer solves on a no-kink column. (2) On a column that trips the probe, the per-cut SSE is scored by the Frisch-Waugh-Lovell
    rank-1 update: the fixed design block ``B = [1, x, *extra_legs]`` is QR-factored ONCE per round, and each candidate cut's SSE is ``SSE_B - (r_relu.r_y)^2/(r_relu.r_relu)``
    where the residuals project out B (O(n*k) per cut, no per-cut SVD). Bit-identical to the full-lstsq SSE / tau precision (~1e-12 FP reduction order) and ~2.4x faster
    on the n=4000 / 24-cut scan (bench: src/mlframe/feature_selection/_benchmarks/bench_hinge_fwl_rank1.py). bench-attempt-rejected (2026-06-09): a normal-equations 3x3 solve (``A.T@A`` / ``np.linalg.solve``)
    was 2.2x SLOWER than the original lstsq because it rebuilt + re-formed ``A.T@A`` per cut; the FWL update wins precisely by NOT rebuilding the fixed block per cut.
    """
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    x = np.asarray(x, dtype=np.float64).ravel()
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    y = np.asarray(y, dtype=np.float64).ravel()
    n = x.size
    if n != y.size or n < _HINGE_MIN_ROWS:
        return []
    # DEVICE-RESIDENT detector (kernel-residency): under the STRICT-resident path the whole
    # detection - pre-check, the per-round QR + batched FWL cut scan, the held-out tau-validation - runs on
    # the GPU (see _hinge_detect_gpu_resident); only the found taus return. Identical math + guards; device FP
    # differs ~1e-12, far below the tau-selection scale -> selection-equivalent (F2 + hinge suite verified).
    # ``None`` (non-strict / no cupy / any cupy fault) -> the exact host detector below, byte-identical.
    try:
        from ._hinge_detect_gpu_resident import detect_hinge_breakpoints_gpu, hinge_gpu_enabled
        if hinge_gpu_enabled():
            _dev = detect_hinge_breakpoints_gpu(
                x, y, max_breakpoints=max_breakpoints, min_heldout_r2_uplift=min_heldout_r2_uplift,
                precheck_qs=_HINGE_PRECHECK_QS, precheck_min_sse_drop=_HINGE_PRECHECK_MIN_SSE_DROP,
                cand_q_lo=_HINGE_CAND_Q_LO, cand_q_hi=_HINGE_CAND_Q_HI, n_candidates=_HINGE_N_CANDIDATES,
                min_rows=_HINGE_MIN_ROWS, min_seg_rows=_HINGE_MIN_SEG_ROWS, scan_on_train_rows=scan_on_train_rows,
            )
            if _dev is not None:
                return _dev
    except Exception as e:
        log_throttle(
            logger, "hinge_gpu_detector_failed", logging.WARNING,
            "hinge: the device breakpoint detector failed (%s: %s); the host detector runs for this column", type(e).__name__, e,
        )
    finite = np.isfinite(x) & np.isfinite(y)
    if not finite.all():
        x = x[finite]
        y = y[finite]
        n = x.size
        if n < _HINGE_MIN_ROWS:
            return []
    if float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return []
    # COST PRE-CHECK: skip the full 24-cut scan on a column whose best coarse
    # 3-cut probe cannot dent the plain-linear SSE (no plausible slope change).
    # Keeps default-on cheap on wide data without changing the outcome on a
    # column that genuinely has a kink (it always trips the probe).
    _qr0: dict = {}
    if not _hinge_slope_change_plausible(
        x, y, min_sse_drop=_HINGE_PRECHECK_MIN_SSE_DROP, qr_out=_qr0,
    ):
        return []
    # Candidate cuts at inner quantiles - avoid the tails where a segment is
    # near-empty.
    qs = np.linspace(_HINGE_CAND_Q_LO, _HINGE_CAND_Q_HI, _HINGE_N_CANDIDATES)
    cand = np.unique(np.quantile(x, qs))
    if cand.size == 0:
        return []
    # The tau scan must not see the held-out rows (idx % 3 == 0) that _heldout_hinge_r2_uplift validates on, otherwise the argmin tau is fit to them.
    if scan_on_train_rows:
        _tr = (np.arange(n) % 3) != 0
        x_s, y_s = x[_tr], y[_tr]
        _qr0.clear()
    else:
        x_s, y_s = x, y
    found: list[float] = []
    # Extra relu legs accumulated from already-found breakpoints, appended to
    # the design so the next round measures the INCREMENTAL SSE drop of a new,
    # distinct kink (not a re-detection of the first one).
    extra_legs: list[np.ndarray] = []
    ones = np.ones_like(x_s)  # intercept column is invariant across every candidate cut and round; build once, not per-cut.
    for _round_idx in range(max(1, int(max_breakpoints))):
        # The fixed design block ``B = [1, x, *extra_legs]`` is identical across every candidate cut in this round; only the ``relu`` column varies. So we
        # QR-factor B ONCE and score each cut by the partitioned-regression (Frisch-Waugh-Lovell) identity: the SSE of regressing y on ``[B | relu]`` equals
        # ``SSE_B - (r_relu . r_y)^2 / (r_relu . r_relu)`` where ``r_relu`` / ``r_y`` are the residuals of relu / y after projecting out B (one O(n*k) projection
        # per cut, no per-cut SVD). This is mathematically identical to the full ``lstsq`` SSE (FP reduction order ~1e-12, far below any tau-selection scale) and
        # ~2.4x faster on the n=4000 / 24-cut scan (the lstsq SVD per cut was the stage hotspot). bench: src/mlframe/feature_selection/_benchmarks/bench_hinge_fwl_rank1.py.
        # Round 0's fixed design IS B=[1,x] (extra_legs still empty) - IDENTICAL to what the precheck above
        # just QR-factored for sse_lin, so reuse (Q, r_y, sse_B) from there instead of re-factoring.
        if _round_idx == 0 and _qr0:
            Q = _qr0["Q"]
            r_y = _qr0["r_y"]
            sse_B = _qr0["sse_B"]
        else:
            B = stack_columns([ones, x_s, *extra_legs])
            Q, _ = np.linalg.qr(B)
            r_y = y_s - Q @ (Q.T @ y_s)
            sse_B = float(r_y @ r_y)
        # Fused prange-parallel scan over every candidate cut (see _hinge_cut_scan_njit's docstring for the
        # rationale and A/B): replaces the per-cut Python loop (count_nonzero + two matrix-vector products +
        # two dot products, all at Python-level dispatch cost per cut) with ONE compiled call.
        # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
        found_arr = np.asarray(found, dtype=np.float64)
        raw_tau, _best_sse = _hinge_cut_scan_njit(
            # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
            np.ascontiguousarray(Q, dtype=np.float64), np.ascontiguousarray(r_y, dtype=np.float64), float(sse_B),
            # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
            np.ascontiguousarray(x_s, dtype=np.float64), np.ascontiguousarray(cand, dtype=np.float64),
            int(_HINGE_MIN_SEG_ROWS), found_arr,
        )
        best_tau = None if np.isnan(raw_tau) else float(raw_tau)
        if best_tau is None:
            break
        # HELD-OUT tau-validation: the 2-segment fit at best_tau must beat plain
        # linear OOS on the %3 stride slice. This is the chance-breakpoint guard.
        uplift = _heldout_hinge_r2_uplift(x, y, best_tau, found)
        if uplift < float(min_heldout_r2_uplift):
            break
        found.append(best_tau)
        extra_legs.append(np.maximum(x_s - best_tau, 0.0))
    return found


# Batch-vs-per-column crossover for the hinge breakpoint detector (cProfile-driven; measured
# A/B in bench_hinge_batch_vs_percolumn.py, wellbore-100k-like shape n=99401): K=1 batch=167.8ms
# per-col=57.3ms (0.34x, batch LOSES - fixed setup cost with nothing to amortise), K=2 1.05x,
# K=4 2.88x, K=8 1.76x, K=16 1.63x, K=32 1.57x, K=64 1.64x, K=216 1.87x (all K>=2 batch WINS). Threshold
# set at the measured crossover; MLFRAME_HINGE_BATCH_MIN_K overrides for re-benching on other hardware.
def _hinge_batch_min_k() -> int:
    """Minimum surviving-column count at which the batched precheck (``detect_hinge_breakpoints_gpu_batch``)
    is used instead of the per-column detector loop - see the crossover measurement above the caller."""
    raw = os.environ.get("MLFRAME_HINGE_BATCH_MIN_K", "").strip()
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return v
        except ValueError:
            pass
    return 2


def _precheck_survivors(cols_x: list, y_arr: np.ndarray) -> list:
    """The ``(col_name, x)`` pairs of ``cols_x`` whose coarse hinge probe clears ``_HINGE_PRECHECK_MIN_SSE_DROP``, from ONE batched pass over the block (:mod:`._hinge_precheck_gpu`: the numba kernel or the
    fused CUDA kernel, per the kernel-tuning cache) instead of one ``np.linalg.qr`` per column inside :func:`_detect_hinge_breakpoints` (1.14 s against 0.10 s on 100 columns x 100000 rows). A column the
    probe drops is one the per-column detector would have returned ``[]`` for; the survivors still run the detector, whose own precheck and pinned QR are unchanged. Any failure keeps every column."""
    if len(cols_x) < 2 or int(size_of(y_arr)) < _HINGE_MIN_ROWS:
        return cols_x
    try:
        from ._hinge_precheck_gpu import column_block_width, hinge_precheck_drops

        y64 = np.asarray(y_arr, dtype=np.float64).ravel()  # Intentional float64: statistic / reference vector in double precision (compared exactly with its host twin)
        width = column_block_width(int(y64.size))
        survivors: list = []
        for a in range(0, len(cols_x), width):
            block = cols_x[a : a + width]
            xs = np.stack([np.asarray(x, dtype=np.float64).ravel() for _c, x in block])  # Intentional float64: statistic / reference vector in double precision
            drops = hinge_precheck_drops(xs, y64, _HINGE_PRECHECK_QS, _HINGE_MIN_SEG_ROWS)
            survivors.extend(item for item, d in zip(block, drops) if d >= _HINGE_PRECHECK_MIN_SSE_DROP)
        return survivors
    except Exception as exc:
        log_throttle(logger, "hinge_precheck_batch_failed", logging.WARNING, "hinge: the batched precheck failed (%s: %s); every column goes to the per-column detector", type(exc).__name__, exc)
        return cols_x


def _detect_hinge_breakpoints_for_columns(
    cols_x: list, y_arr: np.ndarray, *, max_breakpoints: int, min_heldout_r2_uplift: float, frame: Any = None,
) -> dict:
    """Detect breakpoints for every ``(col_name, x)`` in ``cols_x`` (all already finite, sharing len(y_arr)
    rows - the caller's precondition), preferring the batched cross-column precheck
    (``detect_hinge_breakpoints_gpu_batch``, WINS at K>=2 - see the crossover comment above) with a
    fallback to the per-column detector (``_detect_hinge_breakpoints``, WINS at K=1 and is also the exact
    host/GPU-per-column path used whenever the batch call is unavailable or errors) for every remaining
    column. Returns ``{col_name: [tau, ...]}`` - columns whose detector raised or found nothing are simply
    absent/empty, matching the prior per-column loop's ``continue``-on-exception behaviour."""
    out: dict = {}
    remaining = list(cols_x)
    if len(remaining) >= _hinge_batch_min_k():
        try:
            from ._hinge_detect_gpu_resident import hinge_gpu_enabled
            from ._hinge_detect_gpu_resident_batch import detect_hinge_breakpoints_gpu_batch
            if hinge_gpu_enabled():
                xs = [x for _c, x in remaining]
                batch_out = detect_hinge_breakpoints_gpu_batch(
                    xs, y_arr, max_breakpoints=max_breakpoints, min_heldout_r2_uplift=min_heldout_r2_uplift,
                    precheck_qs=_HINGE_PRECHECK_QS, precheck_min_sse_drop=_HINGE_PRECHECK_MIN_SSE_DROP,
                    cand_q_lo=_HINGE_CAND_Q_LO, cand_q_hi=_HINGE_CAND_Q_HI, n_candidates=_HINGE_N_CANDIDATES,
                    min_rows=_HINGE_MIN_ROWS, min_seg_rows=_HINGE_MIN_SEG_ROWS, frame=frame, names=[c for c, _x in remaining],
                )
                if batch_out is not None:
                    for (col, _x), taus in zip(remaining, batch_out):
                        if taus:
                            out[col] = taus
                    remaining = []
        except Exception as exc:
            log_throttle(
                logger, "hinge_gpu_batch_detector_failed", logging.WARNING,
                "hinge: the batched device detector failed (%s: %s); the per-column detector runs for every column", type(exc).__name__, exc,
            )
    from ._fe_deadline import fe_deadline_passed

    remaining = _precheck_survivors(remaining, y_arr)
    for col, x in remaining:
        # Optional-enrichment wall-clock budget: stop the per-column hinge-breakpoint scan once MRMR.fit's
        # deadline passes; return whatever was engineered so far. No-op without a budget (mirrors the
        # orth-univariate/pair-cross/extra-basis generators' internal deadline check).
        if fe_deadline_passed():
            break
        try:
            taus = _detect_hinge_breakpoints(
                x, y_arr, max_breakpoints=max_breakpoints, min_heldout_r2_uplift=min_heldout_r2_uplift,
            )
        except Exception as exc:
            log_throttle(
                logger,
                "hinge_basis_fe_breakpoint_detect_failed",
                logging.WARNING,
                "generate_hinge_features: breakpoint detect on col=%r raised %r; skipping hinge for that column.",
                col, exc,
            )
            continue
        if taus:
            out[col] = taus
    return out


@fe_timed("hinge")
def generate_hinge_features(
    X: pd.DataFrame,
    *,
    cols: Optional[Sequence[str]] = None,
    y: Optional[np.ndarray] = None,
    max_breakpoints: int = 2,
    emit_indicator: bool = False,
    min_heldout_r2_uplift: float = _HINGE_MIN_HELDOUT_R2_UPLIFT,
    dedup_collinear_sources: bool = True,
    dedup_corr_threshold: float = 0.999,
) -> tuple[pd.DataFrame, dict]:
    """For each numeric column, detect slope-change breakpoints (held-out
    validated) and emit the hinge basis legs, returning the columns alongside
    the per-column fit meta needed to build leak-safe recipes.

    Parameters
    ----------
    X : DataFrame
        Source frame. Only numeric columns are processed; non-numeric skipped.
    cols : sequence of column names, optional
        Columns to expand. None = all numeric columns.
    y : array-like, optional
        Target. Consulted ONLY by the breakpoint DETECTOR (which tau best fits +
        held-out validation). Never read for the emitted column VALUE, so the
        recipe replay stays leakage-free / y-independent.
    max_breakpoints : int
        Max distinct slope-change knots to detect per column (default 2).
    emit_indicator : bool, default False
        When True, additionally emit a step indicator ``1[x > tau]`` per
        breakpoint. Default False (the relu legs already span the continuous
        piecewise-linear family; the indicator is a discontinuous extra that the
        ``numeric_rounding`` family partly covers).

    Returns
    -------
    (engineered_X, meta)
        engineered_X : DataFrame of new columns named ``"{col}__relu_gt{tau:g}"``
            (``max(x-tau,0)``), ``"{col}__relu_lt{tau:g}"`` (``max(tau-x,0)``),
            and optionally ``"{col}__ind_gt{tau:g}"`` (``1[x>tau]``).
        meta : dict mapping each emitted column name to the recipe metadata
            ``{"src": col, "tau": float, "side": "gt"|"lt"|"ind"}``.
    """
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    if y is None:
        # The breakpoint detector is supervised; with no y there is nothing to
        # detect. Return empty (the caller's MI-uplift gate would drop them
        # anyway).
        return pd.DataFrame(index=X.index), {}
    if dedup_collinear_sources:
        from ._orthogonal_univariate_fe import _dedup_collinear_source_cols
        cols = _dedup_collinear_source_cols(
            X, list(cols), corr_threshold=dedup_corr_threshold,
        )
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if y_arr.size != len(X) or not np.all(np.isfinite(y_arr)):
        return pd.DataFrame(index=X.index), {}
    valid_cols: list = []
    for col in cols:
        if col not in X.columns or not pd.api.types.is_numeric_dtype(X[col]):
            continue
        # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
        x = np.asarray(X[col].to_numpy(), dtype=np.float64)
        finite_mask = np.isfinite(x)
        if not finite_mask.any():
            continue
        if not finite_mask.all():
            # A hinge basis over a NaN column is unsound: the nanmean-imputed hinge becomes a missingness proxy that displaces the genuine missingness-FE
            # columns, and the recipe replay does not impute (transform() emits all-NaN). Skip; the missingness signal belongs to the missingness-FE family.
            continue
        valid_cols.append((col, x))
    taus_by_col = _detect_hinge_breakpoints_for_columns(
        valid_cols, y_arr, max_breakpoints=max_breakpoints, min_heldout_r2_uplift=min_heldout_r2_uplift, frame=X,
    )
    out_cols: dict = {}
    meta: dict = {}
    for col, x in valid_cols:
        taus = taus_by_col.get(col, [])
        for tau in taus:
            relu_gt = np.maximum(x - tau, 0.0)
            relu_lt = np.maximum(tau - x, 0.0)
            if float(np.std(relu_gt)) > 1e-12:
                name_gt = f"{col}__relu_gt{tau:g}"
                out_cols[name_gt] = relu_gt
                meta[name_gt] = {"src": col, "tau": float(tau), "side": "gt", "fill": float(np.mean(x))}
            if float(np.std(relu_lt)) > 1e-12:
                name_lt = f"{col}__relu_lt{tau:g}"
                out_cols[name_lt] = relu_lt
                meta[name_lt] = {"src": col, "tau": float(tau), "side": "lt", "fill": float(np.mean(x))}
            if emit_indicator:
                # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
                ind = (x > tau).astype(np.float64)
                if float(np.std(ind)) > 1e-12:
                    name_ind = f"{col}__ind_gt{tau:g}"
                    out_cols[name_ind] = ind
                    meta[name_ind] = {"src": col, "tau": float(tau), "side": "ind", "fill": float(np.mean(x))}
    return fe_frame_from_columns(out_cols, X.index), meta


def build_hinge_basis_recipe(
    *, name: str, src_name: str, tau: float, side: str, fill: Optional[float] = None,
) -> "EngineeredRecipe":
    """Frozen recipe for one hinge basis column.

    * ``side="gt"``  -> ``max(X[src_name] - tau, 0)`` (slope change for x > tau);
    * ``side="lt"``  -> ``max(tau - X[src_name], 0)`` (slope change for x < tau);
    * ``side="ind"`` -> ``1[X[src_name] > tau]`` (step indicator).

    Replay is closed-form in the source column alone - no y reference captured,
    so ``transform`` is leakage-free by construction. ``fill`` is the source column's fit-time mean, used at
    replay for a non-finite value (the column was all-finite at fit; None keeps the legacy batch-mean fill).
    Mirrors ``build_orth_spline_recipe``."""
    from .engineered_recipes import EngineeredRecipe
    if side not in ("gt", "lt", "ind"):
        raise ValueError(f"build_hinge_basis_recipe: side must be 'gt'|'lt'|'ind'; got {side!r}")
    return EngineeredRecipe(
        name=name,
        kind="hinge_basis",
        src_names=(str(src_name),),
        extra={"tau": float(tau), "side": str(side), **({} if fill is None else {"fill": float(fill)})},
    )


def _apply_hinge_basis(recipe, X) -> np.ndarray:
    """Replay one hinge basis column from the stored ``{tau, side}`` - a pure
    function of the source column (no y). Mirrors ``_apply_orth_spline``."""
    from mlframe.feature_selection.filters.engineered_recipes.shared import extract_column as _extract_column
    if len(recipe.src_names) != 1:
        raise ValueError(f"hinge_basis recipe '{recipe.name}' must have exactly 1 " f"src_names; got {len(recipe.src_names)}")
    for key in ("tau", "side"):
        if key not in recipe.extra:
            raise KeyError(f"hinge_basis recipe '{recipe.name}' missing '{key}' in extra. " f"Re-fit MRMR to regenerate.")
    name = recipe.src_names[0]
    tau = float(recipe.extra["tau"])
    side = str(recipe.extra["side"])
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    vals = np.asarray(_extract_column(X, name), dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.all():
        if recipe.extra.get("fill") is not None:
            fill = float(recipe.extra["fill"])
        else:
            fill = float(np.nanmean(vals[finite])) if finite.any() else 0.0
        vals = np.where(finite, vals, fill)
    if side == "gt":
        return np.maximum(vals - tau, 0.0)
    if side == "lt":
        return np.maximum(tau - vals, 0.0)
    if side == "ind":
        # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
        return (vals > tau).astype(np.float64)
    raise ValueError(f"hinge_basis recipe '{recipe.name}': unknown side {side!r}")


# Above this condition number of A'A the normal equations lose too many digits and the SVD-based lstsq (rank-revealing, minimum norm) decides instead.
_OLS_NORMAL_EQ_MAX_COND = 1e9


def _ols_coef(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS coefficients of ``y ~ A`` for a tall design with a handful of columns.

    One BLAS pass builds ``A'A`` and ``A'y`` and the small system is solved directly; ``np.linalg.lstsq`` computes an SVD of the full tall matrix (~25 ms for 670k rows x 3)
    for the same answer. A badly conditioned or rank-deficient ``A'A`` (a constant leg, a leg collinear with x) goes to ``lstsq`` so those cases keep its minimum-norm result."""
    gram = A.T @ A
    rhs = A.T @ y
    try:
        if np.linalg.cond(gram) < _OLS_NORMAL_EQ_MAX_COND:
            coef = np.linalg.solve(gram, rhs)
            if np.all(np.isfinite(coef)):
                return np.asarray(coef)
    except np.linalg.LinAlgError:
        pass
    return np.asarray(np.linalg.lstsq(A, y, rcond=None)[0])


def _heldout_incremental_r2_prep(x: np.ndarray, y: np.ndarray) -> Optional[dict]:
    """Per-SOURCE-COLUMN prep for :func:`_heldout_incremental_r2`: the ``%3`` split and ``r2_base`` (held-out
    R^2 of ``[1, x]`` ALONE) do not depend on any particular leg, yet a column emitting several legs had this
    recomputed byte-for-byte once per leg. Compute ONCE per source column (:func:`hybrid_hinge_fe_with_recipes`
    groups legs by source column) and reuse via :func:`_heldout_incremental_r2_from_prep`. Returns ``None`` on
    the same guards :func:`_heldout_incremental_r2` used to return ``0.0`` for - the caller then scores every
    leg of this column as ``0.0``."""
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    x = np.asarray(x, dtype=np.float64).ravel()
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    y = np.asarray(y, dtype=np.float64).ravel()
    n = x.size
    if n != y.size or n < _HINGE_MIN_ROWS:
        return None
    idx = np.arange(n)
    va = (idx % 3) == 0
    tr = ~va
    if int(tr.sum()) < 32 or int(va.sum()) < 16:
        return None
    yv = y[va]
    yv_ss = float(np.sum((yv - yv.mean()) ** 2))
    if yv_ss < VARIANCE_FLOOR:
        return None
    x_tr, x_va = x[tr], x[va]

    def _val_r2(cols_tr, cols_va) -> float:
        """Fit an OLS model on ``cols_tr`` (already-assembled design columns) and return its held-out R^2 on ``cols_va``; ``-inf`` if lstsq fails."""
        A_tr = stack_columns(cols_tr)
        A_va = stack_columns(cols_va)
        try:
            coef = _ols_coef(A_tr, y[tr])
        except Exception as e:
            log_throttle(logger, "_hinge_basis_fe._val_r2", logging.WARNING, "_val_r2: train-split lstsq failed, returning -inf so this design loses the comparison: %s", e)
            return -np.inf
        pred = A_va @ coef
        sse = float(np.sum((yv - pred) ** 2))
        return 1.0 - sse / yv_ss

    r2_base = _val_r2([np.ones_like(x_tr), x_tr], [np.ones_like(x_va), x_va])
    return {"tr": tr, "va": va, "x_tr": x_tr, "x_va": x_va, "r2_base": r2_base, "_val_r2": _val_r2}


def _heldout_incremental_r2_from_prep(prep: Optional[dict], leg: np.ndarray) -> float:
    """Leg-dependent completion of :func:`_heldout_incremental_r2` given a source column's cached ``prep``
    (:func:`_heldout_incremental_r2_prep`) - only ``r2_full`` (which DOES depend on the leg) is recomputed."""
    if prep is None:
        return 0.0
    tr = prep["tr"]
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    leg = np.asarray(leg, dtype=np.float64).ravel()
    if leg.size != tr.size:
        return 0.0
    va = prep["va"]
    x_tr, x_va = prep["x_tr"], prep["x_va"]
    leg_tr, leg_va = leg[tr], leg[va]
    r2_full = prep["_val_r2"](
        [np.ones_like(x_tr), x_tr, leg_tr],
        [np.ones_like(x_va), x_va, leg_va],
    )
    r2_base = prep["r2_base"]
    if not (np.isfinite(r2_base) and np.isfinite(r2_full)):
        return 0.0
    return float(r2_full - r2_base)


def _heldout_incremental_r2(
    x: np.ndarray, leg: np.ndarray, y: np.ndarray,
) -> float:
    """Held-out R^2 GAIN of adding ``leg`` to a ``[1, x]`` linear model, scored
    on the ``%3`` stride slice. ``R2([1, x, leg])_val - R2([1, x])_val``.

    This is the CORRECT admission statistic for the hinge: a single relu leg is
    MONOTONE in x (max(x-tau,0) is non-decreasing), so it is MI-INVARIANT by the
    data-processing inequality - an MI-uplift gate would DROP it exactly as it
    drops the isotonic / RankGauss monotone reshapes (caveat, and the
    project's MI-vs-linear-usability rule). The hinge's value is the SECOND SLOPE
    it hands a downstream linear / shallow model: ``[1, x, relu(x-tau)]`` fits a
    two-slope kink that ``[1, x]`` cannot. So we admit a leg on its held-out
    INCREMENTAL linear usability over raw x, not on MI. The split is the same
    deterministic ``%3`` stride the detector's tau-validation uses (no RNG).

    Thin wrapper over :func:`_heldout_incremental_r2_prep` + :func:`_heldout_incremental_r2_from_prep`; a
    caller scoring MULTIPLE legs of the same source column should call those directly and cache the prep
    (see :func:`hybrid_hinge_fe_with_recipes`) instead of recomputing it per leg via this wrapper."""
    return _heldout_incremental_r2_from_prep(_heldout_incremental_r2_prep(x, y), leg)


def hybrid_hinge_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    max_breakpoints: int = 2,
    emit_indicator: bool = False,
    min_heldout_r2_uplift: float = _HINGE_MIN_HELDOUT_R2_UPLIFT,
    top_k: int = 5,
    min_leg_incr_r2: float = 0.005,
    **_legacy_ignored,
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Hinge basis FE + held-out-linear-usability selection, returning leak-safe
    recipes. Returns ``(X_augmented, scores, recipes)``.

    Why NOT an MI-uplift gate (the gate the spline / Fourier hybrid uses):
    a single relu leg ``max(x - tau, 0)`` is MONOTONE in x, hence MI-INVARIANT by
    the data-processing inequality - an MI-uplift gate DROPS it, exactly as it
    drops the isotonic / RankGauss monotone reshapes (this is the project's
    MI-vs-linear-usability principle, and 's explicit caveat). The
    hinge's value is the SECOND SLOPE it hands a downstream linear / shallow
    model: ``[1, x, relu(x-tau)]`` fits a two-slope kink ``[1, x]`` cannot.

    So a leg is admitted on its held-out INCREMENTAL linear usability over raw x
    (:func:`_heldout_incremental_r2` >= ``min_leg_incr_r2`` on the ``%3`` stride
    slice). The detector ALREADY rejected chance breakpoints via the held-out
    2-segment-vs-linear R^2 gate, so pure noise emits no leg to score here; the
    incremental gate then keeps only legs that genuinely lift a linear fit OOS.
    ``scores`` reports each leg's incremental held-out R^2 (the ranking key) and
    its raw-x baseline R^2. On a monotone target the relu is near-collinear with
    x -> the downstream cross-stage Spearman dedup drops it.
    """
    engineered, meta = generate_hinge_features(
        X, cols=cols, y=y,
        max_breakpoints=max_breakpoints,
        emit_indicator=emit_indicator,
        min_heldout_r2_uplift=min_heldout_r2_uplift,
    )
    if engineered.empty:
        empty_scores = pd.DataFrame(columns=[
            "engineered_col", "source_col", "incr_r2", "passed",
        ])
        return X, empty_scores, []
    # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    rows = []
    # r2_base (the held-out R^2 of [1, x] alone) and the extracted/filled x_src don't depend on the LEG, only
    # on the source column - cache the prep per src (a column can emit several legs) instead of recomputing
    # it once per emitted leg.
    _prep_cache: dict = {}
    for name in engineered.columns:
        m = meta.get(name, {})
        src = str(m.get("src", name.split("__", 1)[0]))
        leg_vals = engineered[name].to_numpy()
        if src in X.columns and pd.api.types.is_numeric_dtype(X[src]):
            if src not in _prep_cache:
                # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
                x_src = np.asarray(X[src].to_numpy(), dtype=np.float64)
                finite = np.isfinite(x_src)
                if not finite.all():
                    x_src = np.where(
                        finite, x_src,
                        float(np.nanmean(x_src[finite])) if finite.any() else 0.0,
                    )
                _prep_cache[src] = _heldout_incremental_r2_prep(x_src, y_arr)
            incr = _heldout_incremental_r2_from_prep(_prep_cache[src], leg_vals)
        else:
            # src isn't a real numeric column in X (rare/defensive): each leg scores against ITS OWN values,
            # exactly as the pre-grouping code did, so nothing is cacheable across legs in this branch.
            # Intentional float64: hinge FWL/recipe replay is pinned bit-exact by test_detect_hinge_fwl_rank1_taus_bit_identical_*.
            x_src_fallback = engineered[name].to_numpy(dtype=np.float64)
            incr = _heldout_incremental_r2(x_src_fallback, leg_vals, y_arr)
        rows.append({
            "engineered_col": name, "source_col": src,
            "incr_r2": float(incr),
            "passed": bool(incr >= float(min_leg_incr_r2)),
        })
    scores = pd.DataFrame(rows).sort_values(
        "incr_r2", ascending=False,
    ).reset_index(drop=True)
    qualified = scores[scores["passed"]]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    recipes = []
    for name in keep:
        if name not in meta:
            continue
        m = meta[name]
        recipes.append(build_hinge_basis_recipe(
            name=name, src_name=str(m["src"]),
            tau=float(m["tau"]), side=str(m["side"]), fill=m.get("fill"),
        ))
    return X_aug, scores, recipes
