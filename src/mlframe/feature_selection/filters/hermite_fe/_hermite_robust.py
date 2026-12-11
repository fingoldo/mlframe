"""Outlier-robust axis normalisation AND warp-coefficient fitting for the
orthogonal-polynomial preprocessors.

Two independent robustness layers, each its own env gate, both heavy-tail-gated
so the clean common case is byte-identical to legacy:

1. AXIS NORMALISATION - a cheap per-column spike-contamination gate
   (``_detect_heavy_tail``) plus the MAD-anchored robust bounds
   (``_robust_lo_hi`` / ``_robust_scale``) the basis preprocessors use when the
   raw per-column scale is corrupted by injected spikes. GATED on
   ``_robust_axis_enabled`` (default ON; ``MLFRAME_ROBUST_AXIS=0`` replays the
   legacy raw-scale path).

2. WARP-COEFFICIENT FITTING (2026-06-10, backlog idea #17) - the prewarp / ALS
   fits that BUILD a warp feature solve an ORDINARY least-squares problem
   (``np.linalg.lstsq``), whose squared-error loss is dominated by a few extreme
   rows: under a heavy-tailed / outlier marginal the basis matrix entry ``x**k``
   explodes on an outlier row, so the OLS warp chases the outliers instead of
   recovering the true relationship (measured OOS R2 0.9999 -> 0.92 on a monotone
   cubic with 1.5% injected outliers). ``_huber_irls_lstsq`` is a drop-in robust
   replacement (iteratively-reweighted least squares with a Huber influence
   function) used ONLY when ``_detect_heavy_tail`` fires on the operand AND
   ``_robust_warp_fit_enabled`` is on (default ON; ``MLFRAME_ROBUST_WARP_FIT=0``
   replays the OLS path). On a clean (low-kurtosis) column the gate does not fire
   and the fit is byte-identical to the legacy OLS solve. The OLS solver is kept
   under its own name (``_ols_lstsq``) per the keep-all-kernels rule so the
   dispatcher can route by the heavy-tail predicate and we can A-B / roll back.

The two gates are deliberately ORTHOGONAL knobs (a user can robustify the axis
scale without changing the loss, or vice-versa) - not folded onto one flag.
"""

from __future__ import annotations


import numba
import numpy as np

from mlframe.core.shared import median_sorted as _median_sorted_njit
from mlframe.utils.env_flags import env_int

# Robust bounds = median +/- _ROBUST_AXIS_K * (1.4826*MAD). MAD is contamination-proof up to ~50% of the column, so the
# derived span ~ 6*sigma stays anchored to the CLEAN core regardless of how many 1000x spikes are injected - unlike an
# inner-quantile trim, which only excludes the tail when the trim fraction exceeds the contamination fraction. k=3 covers
# ~99.7% of a Gaussian core, matching the legacy intent that the working axis span the bulk of the data.
_ROBUST_SCALE_FLOOR = 1e-12  # a robust scale at or below it is a degenerate (collapsed) spread
_ROBUST_AXIS_K = 3.0
# Spike-contamination detector parameters. The gate must trip on INJECTED SPIKE contamination (a thin fraction of points
# orders of magnitude beyond a dense bulk) WITHOUT tripping on a genuinely heavy-tailed-but-clean column (lognormal,
# Student-t, exponential) - robustifying those would change engineered byte values on legitimate data. A single
# half-range/scale ratio cannot separate the two (a heavy lognormal and a 1%-spike column have similar max/MAD ratios), so
# we test for the SEPARATION SIGNATURE instead: contamination leaves a clear multiplicative GAP between the bulk and the
# spikes, while a smooth heavy tail is continuous. ``_ROBUST_AXIS_OUTER_K`` is the robust-scale multiple defining the
# candidate-outlier band; ``_ROBUST_AXIS_GAP`` is the bulk->outer jump that marks a true gap; ``_ROBUST_AXIS_MAX_FRAC``
# caps the outlier fraction so a column that is >20% beyond 10 sigma is treated as genuinely heavy, not spike-contaminated.
_ROBUST_AXIS_OUTER_K = 10.0
_ROBUST_AXIS_GAP = 3.0
_ROBUST_AXIS_MAX_FRAC = 0.20


def _robust_axis_enabled() -> bool:
    """Default ON. ``MLFRAME_ROBUST_AXIS=0`` forces the legacy raw-scale path for replay / A-B compare."""
    import os as _os

    flag = _os.environ.get("MLFRAME_ROBUST_AXIS", "").strip().lower()
    return flag not in ("0", "false", "off", "no")


@numba.njit(cache=True, nogil=True)
def _detect_heavy_tail_core_njit(xf: np.ndarray, outer_k: float, gap: float, max_frac: float) -> int:
    """Compiled core of ``_detect_heavy_tail`` for the common MAD>0 case. Returns 1 (trip) / 0 (no trip) / -1 (MAD
    collapsed -> caller must run the exact ``np.quantile`` IQR fallback). ``xf`` is the pre-filtered finite subset
    (size>=8 guaranteed by the caller). Numerics mirror the numpy body verbatim: a sort-based median (bit-identical to
    ``np.median``, see ``_median_sorted_njit``) for the centre and the MAD, the same ``1.4826*MAD`` robust scale, the same
    threshold / count / masked-max / masked-min reductions - so the boolean verdict is bit-identical to the numpy path on
    every column whose MAD does not collapse to zero."""
    med = _median_sorted_njit(xf)
    mad = _median_sorted_njit(np.abs(xf - med))
    scale = 1.4826 * mad
    if scale <= _ROBUST_SCALE_FLOOR:
        return -1  # MAD collapsed; exact IQR fallback handled in Python (np.quantile not njit-supported)
    thr = outer_k * scale
    n_outer = 0
    bulk_edge = -1.0
    outer_min = np.inf
    n = xf.size
    for i in range(n):
        dev = abs(xf[i] - med)
        if dev > thr:
            n_outer += 1
            if dev < outer_min:
                outer_min = dev
        elif dev > bulk_edge:
            bulk_edge = dev
    if n_outer == 0 or n_outer > max_frac * n:
        return 0
    be = bulk_edge if bulk_edge > 1e-12 else 1e-12
    return 1 if (outer_min / be) >= gap else 0


def _detect_heavy_tail_njit(x: np.ndarray) -> bool:
    """njit-accelerated ``_detect_heavy_tail``: identical verdict, fewer per-call passes / temporaries. Falls back to the
    exact numpy IQR path only when the MAD collapses (discrete/tied core), which ``np.quantile`` (not njit-supported) must
    handle to stay bit-identical."""
    xf = x[np.isfinite(x)]
    if xf.size < 8:
        return False
    # Intentional float64: heavy-tail gap detection on the tied core needs exact f64 comparisons (tie-sensitive)
    if xf.dtype != np.float64:
        # Intentional float64: heavy-tail gap detection on the tied core needs exact f64 comparisons (tie-sensitive).
        xf = xf.astype(np.float64)
    verdict = _detect_heavy_tail_core_njit(xf, _ROBUST_AXIS_OUTER_K, _ROBUST_AXIS_GAP, _ROBUST_AXIS_MAX_FRAC)
    if verdict >= 0:
        return bool(verdict == 1)
    # MAD collapsed: exact IQR-fallback scale, then the same gap test as the numpy body.
    med = float(np.median(xf))
    robust_scale = _robust_scale(xf, med)
    if robust_scale <= _ROBUST_SCALE_FLOOR:
        return False
    dev = np.abs(xf - med)
    thr = _ROBUST_AXIS_OUTER_K * robust_scale
    outer_mask = dev > thr
    n_outer = int(np.count_nonzero(outer_mask))
    if n_outer == 0 or n_outer > _ROBUST_AXIS_MAX_FRAC * xf.size:
        return False
    bulk_edge = float(dev[~outer_mask].max())
    outer_min = float(dev[outer_mask].min())
    return (outer_min / max(bulk_edge, 1e-12)) >= _ROBUST_AXIS_GAP


# Finite-subset size below which the fused njit core (one loop, no boolean-mask / abs-array temporaries) beats the numpy
# body; above it numpy's introselect ``np.median`` outpaces numba's sort-based median. Crossover ~3000 measured on the dev
# box (bench_detect_heavy_tail_njit.py: 1.31x@2407 / 1.20x@1000 win; 0.86-0.90x loss at n>=4000). Env-overridable per HW.
_DETECT_HEAVY_TAIL_NJIT_MAX_N = env_int("MLFRAME_DETECT_HEAVY_TAIL_NJIT_MAX_N", 3000, minimum=0)

# Fit-scoped memo for ``_detect_heavy_tail``: its verdict is a pure deterministic function of x's VALUES, but the
# orth-FE driver probes the SAME operand column up to ~5x per fit (4 routing bases each call fit_fn(x)->detect, +
# the chosen-basis build), each redoing the sort-based median+MAD (the dominant np.median caller in the post-
# subsample CPU tail). The memo is OFF by default (cache is None) so EVERY call outside an explicit scope is
# byte-identical to the legacy path; ``heavy_tail_memo_scope()`` turns it on for one column sweep and clears it.
# Keyed on id(x) WITH an identity-verify on hit (cache stores the array ref) -> collision-proof: a hit returns the
# cached verdict ONLY when it is the exact same live array object (the routing+build pass the one column array, kept
# alive for the scope body), else it recomputes. threading.local -> no cross-worker contamination.
import threading as _threading
import contextlib as _contextlib
import logging
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)
# One table for the process, entered by a counted scope: the column sweeps run on pool threads, and a per-thread table (as this was) is empty in every worker, so each column
# was examined again by every caller (715 examinations of about 105 columns in a 100000 x 100 fit).
_HEAVY_TAIL_MEMO: dict = {"cache": None, "depth": 0}
_HEAVY_TAIL_MEMO_LOCK = _threading.Lock()
_heavy_tail_hash: Optional[Callable[[Any], int]]
try:
    import xxhash as _xxhash

    _heavy_tail_hash = _xxhash.xxh3_64_intdigest
except ImportError:  # without xxhash the memo recognises an array by identity only
    _heavy_tail_hash = None


def _heavy_tail_key(x: np.ndarray) -> "tuple | None":
    """Content key of a column (shape, dtype, 64-bit hash of its bytes), or ``None`` for an input that is not a numeric array: the verdict is a function of the values alone.

    A strided column (a view of a frame block, the usual shape of ``frame[c].to_numpy()``) is hashed through a contiguous copy: the copy of 100000 float32 values costs 0.4 ms, the verdict it saves 6 ms,
    and without a key such a column was looked up by the identity of a fresh array on every call and never hit (237 of 811 lookups in the 100000 x 100 fit)."""
    if _heavy_tail_hash is None or not isinstance(x, np.ndarray) or x.dtype.kind not in "fiub":
        return None
    flat = x if x.flags.c_contiguous else np.ascontiguousarray(x)
    return (x.shape, x.dtype.str, int(_heavy_tail_hash(flat)))


@_contextlib.contextmanager
def heavy_tail_memo_scope() -> Iterator[None]:
    """Enable the fit-scoped ``_detect_heavy_tail`` memo for one orth-FE column sweep, then clear it. Nesting-safe:
    an inner scope reuses the outer cache and the outer owner clears it."""
    with _HEAVY_TAIL_MEMO_LOCK:
        if _HEAVY_TAIL_MEMO["depth"] == 0:
            _HEAVY_TAIL_MEMO["cache"] = {}
        _HEAVY_TAIL_MEMO["depth"] += 1
    try:
        yield
    finally:
        with _HEAVY_TAIL_MEMO_LOCK:
            _HEAVY_TAIL_MEMO["depth"] -= 1
            if _HEAVY_TAIL_MEMO["depth"] == 0:
                _HEAVY_TAIL_MEMO["cache"] = None  # the outermost scope clears; an inner or concurrent one reuses the table


#: Flags computed in one batch on the card, keyed by the content hash of the column (a miss runs the exact per-column gate below).
_HEAVY_TAIL_FLAGS: "dict[tuple, bool]" = {}
_HEAVY_TAIL_FLAGS_LOCK = _threading.Lock()
#: Every flag the batch has computed, kept after a sweep drops ``_HEAVY_TAIL_FLAGS``: the next sweep over the same columns (another orth family of the same fit) restores its flags from here instead of
#: uploading the columns again. The key is the content of the column, so a flag stays right for any array of these values; it is only read by the batch precompute, never by ``_detect_heavy_tail``.
_HEAVY_TAIL_SEEN: "dict[tuple, bool]" = {}
_HEAVY_TAIL_SEEN_MAX = 500_000


def heavy_tail_flag_seen(x: np.ndarray) -> bool:
    """Whether the batch has already computed the flag of a column with the content of ``x`` (an earlier sweep of this process): the precompute then restores it without the column going up."""
    key = _heavy_tail_key(np.asarray(x))
    with _HEAVY_TAIL_FLAGS_LOCK:
        return key is not None and key in _HEAVY_TAIL_SEEN


def precompute_heavy_tail_flags(columns: "list[np.ndarray]", device_stack: Any = None) -> int:
    """Flags of every column in ``columns`` in ONE device batch (median and MAD per column on the card, the same gap test as the exact gate), kept in the cache for the per-column callers.

    Selection-equivalent: the decision is the gap test of :func:`_detect_heavy_tail_numpy`; a column the batch cannot decide (too few finite values, a collapsed scale) is left for the exact gate.
    ``device_stack``: the ``(len(columns), n)`` double-precision device matrix of the same columns, when the caller has them resident (the columns are then not uploaded again).
    Returns the number of flags stored; 0 when no device is usable (the per-column gate then runs as before)."""
    try:
        import cupy as cp
    except ImportError:
        return 0
    cols = [np.asarray(c) for c in columns]  # as given: the key is the dtype the per-column call sees
    ok = [c for c in cols if c.ndim == 1 and c.size >= 8 and c.size == cols[0].size]
    if not ok or len({c.size for c in ok}) != 1:
        return 0
    restored = 0
    stack_rows = device_stack if (device_stack is not None and len(ok) == len(cols) and tuple(device_stack.shape) == (len(ok), ok[0].size)) else None
    with _HEAVY_TAIL_FLAGS_LOCK:
        todo = []
        for i, c in enumerate(ok):
            key = _heavy_tail_key(c)
            if key is not None and key in _HEAVY_TAIL_SEEN:
                _HEAVY_TAIL_FLAGS[key] = _HEAVY_TAIL_SEEN[key]
                restored += 1
            else:
                todo.append(i)
    if not todo:
        return restored
    if len(todo) < len(ok):
        if stack_rows is not None:
            stack_rows = stack_rows[cp.asarray(np.asarray(todo))]
        ok = [ok[i] for i in todo]
    try:
        if stack_rows is not None:
            X = stack_rows
        else:
            X = cp.asarray(np.stack([c if np.isfinite(c).all() else np.where(np.isfinite(c), c, np.nan) for c in ok]))
        med = cp.nanmedian(X, axis=1, keepdims=True)
        mad = cp.nanmedian(cp.abs(X - med), axis=1, keepdims=True) * 1.4826
        dev = cp.abs(X - med)
        thr = _ROBUST_AXIS_OUTER_K * mad
        outer = dev > thr
        bulk_edge = cp.where(outer | cp.isnan(dev), -cp.inf, dev).max(axis=1)
        outer_min = cp.where(outer, dev, cp.inf).min(axis=1)
        n_outer = outer.sum(axis=1)
        finite_n = cp.isfinite(X).sum(axis=1)
        trip = (n_outer > 0) & (n_outer <= _ROBUST_AXIS_MAX_FRAC * finite_n) & ((outer_min / cp.maximum(bulk_edge, 1e-12)) >= _ROBUST_AXIS_GAP) & (mad[:, 0] > 1e-12)
        flags = cp.asnumpy(trip).astype(bool)
        stored = 0
        with _HEAVY_TAIL_FLAGS_LOCK:
            for c, f in zip(ok, flags):
                key = _heavy_tail_key(c) or _heavy_tail_key(np.ascontiguousarray(c))  # audit-exempt: default_via_or -- the left operand is None or a non-empty object, never a falsy value that should be kept
                if key is not None:
                    _HEAVY_TAIL_FLAGS[key] = bool(f)
                    _HEAVY_TAIL_SEEN[key] = bool(f)
                    stored += 1
            if len(_HEAVY_TAIL_SEEN) > _HEAVY_TAIL_SEEN_MAX:
                _HEAVY_TAIL_SEEN.clear()
        return stored + restored
    except Exception as exc:  # a device failure leaves the exact per-column gate in charge
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(logger, "heavy_tail_batch_failed", logging.WARNING, "heavy-tail flags: the batch failed (%s: %s); the per-column gate runs", type(exc).__name__, exc)
        return 0


def clear_heavy_tail_flags() -> None:
    """Drop the batch flags once the column sweep that filled them is done."""
    with _HEAVY_TAIL_FLAGS_LOCK:
        _HEAVY_TAIL_FLAGS.clear()


def _detect_heavy_tail(x: np.ndarray) -> bool:
    """:func:`_detect_heavy_tail_exact`, answered from the batch cache when the column was precomputed."""
    x = np.asarray(x)
    if _HEAVY_TAIL_FLAGS:
        with _HEAVY_TAIL_FLAGS_LOCK:
            key = _heavy_tail_key(x)
            hit = _HEAVY_TAIL_FLAGS.get(key) if key is not None else None
        if hit is not None:
            return hit
    return _detect_heavy_tail_exact(x)


def _detect_heavy_tail_exact(x: np.ndarray) -> bool:
    """Cheap per-column SPIKE-contamination gate (size-gated dispatcher). True iff a thin fraction of points sit beyond
    ``_ROBUST_AXIS_OUTER_K`` robust scales AND are separated from the bulk by a multiplicative GAP of >= ``_ROBUST_AXIS_GAP``.

    The gap test is what distinguishes injected spike contamination (a dense bulk + a handful of order-of-magnitude
    outliers with empty space between them) from a genuinely heavy-tailed-but-clean column (lognormal / Student-t /
    exponential), whose tail is CONTINUOUS with the bulk (gap ~ 1.0-1.3, measured). Only spike contamination corrupts the
    raw scale; a smooth heavy tail is the legitimate home of the skewed bases and must stay on the byte-identical legacy
    path. Degenerate columns (<8 finite values, near-constant, all-non-finite) never trip - there is no scale to corrupt.

    Below ``_DETECT_HEAVY_TAIL_NJIT_MAX_N`` finite values the fused njit core (``_detect_heavy_tail_njit``) is the faster
    BIT-IDENTICAL path (the per-column FE search calls this thousands of times on small columns); above it the numpy body
    wins on its introselect median, so we route there."""
    _cache = _HEAVY_TAIL_MEMO["cache"]
    _k: object = None
    _by_content = False
    if _cache is not None:
        _k = _heavy_tail_key(x)
        _by_content = _k is not None
        if not _by_content:
            _k = id(x)
        _hit = _cache.get(_k)
        if _hit is not None and (_by_content or _hit[0] is x):  # an identity entry is verified against id reuse; a content entry holds for any array of these values
            return bool(_hit[1])
    finite = np.isfinite(x)
    n_finite = int(np.count_nonzero(finite))
    if n_finite < 8:
        _verdict = False
    elif n_finite < _DETECT_HEAVY_TAIL_NJIT_MAX_N:
        _verdict = _detect_heavy_tail_njit(x)
    else:
        _verdict = _detect_heavy_tail_numpy(x)
    if _cache is not None:
        _cache[_k] = (None if _by_content else x, _verdict)  # an identity entry holds the array so id() stays valid; a content entry needs no reference
    return _verdict


def _detect_heavy_tail_numpy(x: np.ndarray) -> bool:
    """Reference numpy body of ``_detect_heavy_tail`` (the large-n path of the dispatcher; also the bit-identity oracle)."""
    xf = x[np.isfinite(x)]
    if xf.size < 8:
        return False
    med = float(np.median(xf))
    robust_scale = _robust_scale(xf, med)
    if robust_scale <= _ROBUST_SCALE_FLOOR:
        return False
    dev = np.abs(xf - med)
    thr = _ROBUST_AXIS_OUTER_K * robust_scale
    outer_mask = dev > thr
    n_outer = int(np.count_nonzero(outer_mask))
    if n_outer == 0 or n_outer > _ROBUST_AXIS_MAX_FRAC * xf.size:
        # No extreme points, or so many that the tail is genuinely heavy rather than a thin contaminating spike.
        return False
    # Gap test without a full sort: the bulk edge is the largest deviation still inside the bulk, the outer edge the
    # smallest deviation in the candidate-outlier band - two masked reductions (O(n)) instead of an O(n log n) sort.
    bulk_edge = float(dev[~outer_mask].max())
    outer_min = float(dev[outer_mask].min())
    return (outer_min / max(bulk_edge, 1e-12)) >= _ROBUST_AXIS_GAP


def _robust_scale(xf: np.ndarray, med: float) -> float:
    """Contamination-proof scale: 1.4826*MAD, with an IQR fallback when MAD collapses on a discrete / tied core. Returns
    0.0 only on a genuinely degenerate (near-constant) column, which the caller treats as 'no robust path'."""
    mad = float(np.median(np.abs(xf - med)))
    scale = 1.4826 * mad
    if scale > _ROBUST_SCALE_FLOOR:
        return scale
    q25, q75 = np.quantile(xf, [0.25, 0.75])
    iqr_scale = float(q75 - q25) / 1.349  # IQR/1.349 ~ sigma for a Gaussian; recovers a scale when MAD ties to 0.
    return iqr_scale if iqr_scale > _ROBUST_SCALE_FLOOR else 0.0


def _robust_lo_hi(x: np.ndarray) -> tuple[float, float]:
    """MAD-anchored [lo, hi] bounds = median +/- k*(1.4826*MAD) on the finite subset. The span tracks the CLEAN core even
    under heavy contamination (MAD ignores up to ~50% outliers), unlike a fixed inner-quantile trim which only excludes
    the tail once the trim fraction exceeds the contamination fraction."""
    xf = x[np.isfinite(x)]
    med = float(np.median(xf))
    scale = _robust_scale(xf, med)
    if scale <= _ROBUST_SCALE_FLOOR:
        # Degenerate core: fall back to the actual finite min/max so the caller still gets a usable (non-zero) span.
        return float(np.min(xf)), float(np.max(xf))
    return med - _ROBUST_AXIS_K * scale, med + _ROBUST_AXIS_K * scale


# ---------------------------------------------------------------------------
# Robust warp-coefficient FITTING (backlog idea #17)
# ---------------------------------------------------------------------------
# Huber tuning constant in units of the robust residual scale. 1.345*sigma is the
# textbook value giving ~95% asymptotic efficiency at the Gaussian model: residuals
# inside +/-1.345 robust-sigma keep unit weight (ordinary least squares on the clean
# core), residuals beyond it are down-weighted ~1/|r| so a handful of order-of-
# magnitude outlier rows can no longer dominate the squared-error loss and drag the
# fitted warp toward themselves.
_HUBER_C = 1.345
# IRLS controls: few iterations suffice (the OLS solution is already a good start and
# Huber-IRLS converges geometrically). Measured convergence on the clipped Chebyshev
# warp basis is 4-5 iterations (relative-coef tol 1e-4); cap at 6 with margin so the
# common contaminated case stops at convergence rather than burning the old 12-iter
# ceiling - profiled 11.3ms -> ~6ms per fit at n=4000 with NO change to the fitted
# coefficients (the extra iters past ~5 only re-confirm the converged solution). This
# fit runs inside the per-pair FE search loop, so the halved iteration budget matters.
_IRLS_MAX_ITER = 6
_IRLS_TOL = 1e-4


def _robust_warp_fit_enabled() -> bool:
    """Default ON. ``MLFRAME_ROBUST_WARP_FIT=0`` forces the legacy OLS warp-fit path
    for replay / A-B compare. Independent of ``MLFRAME_ROBUST_AXIS`` (orthogonal knob:
    axis-scale robustness vs loss robustness)."""
    import os as _os

    flag = _os.environ.get("MLFRAME_ROBUST_WARP_FIT", "").strip().lower()
    return flag not in ("0", "false", "off", "no")


def _ols_lstsq(B: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Legacy ordinary-least-squares solve (kept under its own name per the
    keep-all-kernels rule). Returns the coefficient vector or ``None`` on failure /
    non-finite result. This is the EXACT call the prewarp / ALS fits used before the
    robust path; the heavy-tail dispatcher routes here on clean columns so the fit
    stays byte-identical to legacy."""
    try:
        coef, *_ = np.linalg.lstsq(B, y, rcond=None)
    except (np.linalg.LinAlgError, ValueError) as _exc:
        logger.warning("_ols_lstsq fell back to its default after %s", type(_exc).__name__)
        return None
    if not np.all(np.isfinite(coef)):
        return None
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it (coefficient output)
    return np.ascontiguousarray(coef, dtype=np.float64)


def _robust_residual_scale(resid: np.ndarray) -> float:
    """MAD-based residual scale (1.4826*median|r - median(r)|). Contamination-proof up
    to ~50% outlier rows - the right scale for the Huber threshold because the very
    rows we want to down-weight must NOT inflate the scale that decides who is an
    outlier (an ordinary std would be dragged up by the outliers and weaken the
    down-weighting). Falls back to std then a tiny floor on a degenerate residual."""
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    scale = 1.4826 * mad
    if scale > _ROBUST_SCALE_FLOOR:
        return scale
    s = float(np.std(resid))
    return s if s > 1e-12 else 1e-12


def _huber_irls_lstsq_svd(B: np.ndarray, y: np.ndarray, *, row_weight: np.ndarray | None = None) -> np.ndarray | None:
    """Outlier-robust drop-in for :func:`_ols_lstsq`: solve ``min_c sum rho_Huber((y -
    B c)/s)`` via iteratively-reweighted least squares.

    Each iteration computes residuals ``r = y - B c``, a robust residual scale ``s``
    (MAD, :func:`_robust_residual_scale`), then Huber weights ``w = 1`` where
    ``|r| <= _HUBER_C*s`` and ``w = _HUBER_C*s/|r|`` beyond - a weighted least-squares
    re-solve with ``sqrt(w)`` row scaling. Rows in the clean core keep OLS weight; a
    handful of extreme outlier rows are down-weighted ~``1/|r|`` so they can no longer
    dominate the loss and the fitted warp tracks the bulk (the true relationship).

    ``row_weight`` (optional) is an EXTRA per-row weight multiplied into the Huber
    weight before each solve - used by the rank-1 ALS sweep, which already scales rows
    by the partner factor ``g``/``f``. Passing it through keeps the ALS geometry while
    adding outlier robustness.

    Returns the coefficient vector, or ``None`` on a degenerate / non-finite solve
    (caller then falls back to the OLS result, which itself may be ``None``)."""
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it
    B = np.ascontiguousarray(B, dtype=np.float64)
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it
    y = np.ascontiguousarray(y, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] != y.shape[0] or B.shape[0] < B.shape[1]:
        return None
    rw = None
    if row_weight is not None:
        # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it
        rw = np.ascontiguousarray(row_weight, dtype=np.float64).reshape(-1)
        if rw.shape[0] != y.shape[0]:
            rw = None
    # Warm start from the OLS solution - IRLS then only has to re-balance the few
    # outlier rows, converging in a handful of iterations.
    coef = _ols_lstsq(B if rw is None else B * rw[:, None], y if rw is None else y * rw)
    if coef is None:
        return None
    prev = coef
    for _ in range(_IRLS_MAX_ITER):
        resid = y - B @ coef
        s = _robust_residual_scale(resid)
        thr = _HUBER_C * s
        aresid = np.abs(resid)
        w = np.ones_like(resid)
        beyond = aresid > thr
        if np.any(beyond):
            w[beyond] = thr / aresid[beyond]
        sw = np.sqrt(np.maximum(w, 0.0))
        if rw is not None:
            sw = sw * rw  # row scale rw (not sqrt(rw)): the same convention as the OLS warm start and the OLS fallback
        new = _ols_lstsq(B * sw[:, None], y * sw)
        if new is None:
            return prev  # degenerate re-solve -> keep last good coef
        if float(np.max(np.abs(new - coef))) <= _IRLS_TOL * (1.0 + float(np.max(np.abs(coef)))):
            coef = new
            break
        prev = coef
        coef = new
    if not np.all(np.isfinite(coef)):
        return None
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it (coefficient output)
    return np.ascontiguousarray(coef, dtype=np.float64)


_NORMAL_MAX_CONDITION = 1e11  # condition of the weighted Gram matrix up to which the normal equations stand in for the SVD solve (squared design condition: about 3e5 of the design)
_FALLBACK = object()  # the normal-equation loop hands the fit to the SVD loop


def _solve_weighted_normal(G: np.ndarray, b: np.ndarray) -> "np.ndarray | None":
    """Solution of ``G c = b`` for a weighted Gram matrix, or ``None`` when it is ill-conditioned (condition above ``_NORMAL_MAX_CONDITION``), singular or not finite: the SVD loop decides then."""
    try:
        if not np.isfinite(G).all() or np.linalg.cond(G) > _NORMAL_MAX_CONDITION:
            return None
        c = np.linalg.solve(G, b)
    except np.linalg.LinAlgError:  # best-effort: a singular Gram hands the solve to the SVD loop, which is the documented contract
        return None
    return c if np.isfinite(c).all() else None


def _huber_irls_normal(B: np.ndarray, y: np.ndarray, rw: "np.ndarray | None") -> "np.ndarray | object | None":
    """The Huber IRLS loop of ``_huber_irls_lstsq_svd`` with the weighted re-solve done on the normal equations (two parallel njit passes and a ``d x d`` solve instead of an SVD of the scaled design).

    Returns the coefficient vector, ``None`` for a non-finite fit, or ``_FALLBACK`` when any solve of the loop is ill-conditioned or fails (the SVD loop then runs from the start)."""
    from numba import get_num_threads

    from .._numba_utils_fe_kernels import huber_normal_njit, huber_residual_njit

    nchunk = 4 * get_num_threads()
    empty = np.empty(0)
    # warm start: the host scales the rows by ``rw`` itself, so the normal equations carry ``rw ** 2``
    G, b = huber_normal_njit(B, y, y, empty if rw is None else rw * rw, rw is not None, np.inf, nchunk)
    coef = _solve_weighted_normal(G, b)
    if coef is None:
        return _FALLBACK
    rw_arg = empty if rw is None else rw * rw  # the SVD loop scales rows by sqrt(huber w) * rw, so the normal equations carry huber w * rw ** 2 (as in the warm start)
    for _ in range(_IRLS_MAX_ITER):
        resid = huber_residual_njit(B, y, coef)
        thr = _HUBER_C * _robust_residual_scale(resid)
        G, b = huber_normal_njit(B, y, resid, rw_arg, rw is not None, thr, nchunk)
        new = _solve_weighted_normal(G, b)
        if new is None:
            return _FALLBACK
        if float(np.max(np.abs(new - coef))) <= _IRLS_TOL * (1.0 + float(np.max(np.abs(coef)))):
            coef = new
            break
        coef = new
    if not np.all(np.isfinite(coef)):
        return None
    return np.ascontiguousarray(coef, dtype=np.float64)  # Intentional float64: coefficient output of the double precision solve


def _huber_irls_lstsq(B: np.ndarray, y: np.ndarray, *, row_weight: np.ndarray | None = None) -> np.ndarray | None:
    """Outlier-robust drop-in for :func:`_ols_lstsq`: the Huber IRLS solve of ``y ~ B c`` (see :func:`_huber_irls_lstsq_svd` for the loop), the weighted re-solves on the normal equations by the njit passes
    (3 to 10 times faster than the SVD of the scaled design at 4k to 400k rows), and the SVD loop itself when a Gram matrix is ill-conditioned (a near-collinear basis) or a solve fails.

    Returns the coefficient vector, or ``None`` on a degenerate / non-finite solve (the caller then falls back to the OLS result)."""
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it
    B64 = np.ascontiguousarray(B, dtype=np.float64)
    # Intentional float64: same precision as the design block
    y64 = np.ascontiguousarray(y, dtype=np.float64)
    if B64.ndim != 2 or B64.shape[0] != y64.shape[0] or B64.shape[0] < B64.shape[1]:
        return None
    rw = None
    if row_weight is not None:
        # Intentional float64: row weights enter the normal equations, same precision as the SVD loop
        rw = np.ascontiguousarray(row_weight, dtype=np.float64).reshape(-1)
        if rw.shape[0] != y64.shape[0]:
            rw = None
    fitted = _huber_irls_normal(B64, y64, rw)
    if fitted is _FALLBACK:
        return _huber_irls_lstsq_svd(B, y, row_weight=row_weight)
    return fitted  # type: ignore[return-value]


def fit_basis_coef_robust(B: np.ndarray, y: np.ndarray, x_operand: np.ndarray, *, row_weight: np.ndarray | None = None) -> tuple:
    """Dispatcher: fit warp coefficients ``c`` for ``y ~ B c`` robustly IFF the
    operand column ``x_operand`` is heavy-tailed / outlier-contaminated and the robust
    warp-fit gate is on; otherwise the byte-identical OLS solve.

    Returns ``(coef, robust_used: bool, winsor_bounds)`` where ``winsor_bounds`` is the
    MAD-anchored ``(lo, hi)`` of the operand when the robust path fired (stored in the
    recipe for leak-safe replay / provenance) or ``None`` on the OLS path. ``coef`` is
    ``None`` only if BOTH solvers fail.

    Gate rationale: ``_detect_heavy_tail`` is the SAME spike-contamination predicate
    the axis-normalisation path uses, so robust fitting fires exactly where the axis
    scale was already deemed corrupted - a clean (lognormal-but-smooth, Gaussian,
    uniform) column does NOT trip it, so its warp is fit by the identical OLS call and
    is byte-identical to legacy."""
    use_robust = _robust_warp_fit_enabled() and _detect_heavy_tail(np.asarray(x_operand))
    if use_robust:
        from ._hermite_robust_ktc import huber_irls_auto

        coef = huber_irls_auto(B, y, row_weight)
        if coef is not None:
            return coef, True, _robust_lo_hi(np.asarray(x_operand))
    # Clean column, gate off, or robust solve failed -> legacy OLS (byte-identical).
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it
    Bw = B if row_weight is None else B * np.asarray(row_weight, dtype=np.float64).reshape(-1)[:, None]
    # Intentional float64: least-squares solve (normal equations / IRLS) kept f64 for conditioning; the robust-fit gate depends on it
    yw = y if row_weight is None else y * np.asarray(row_weight, dtype=np.float64).reshape(-1)
    return _ols_lstsq(Bw, yw), False, None
