"""Extra-basis univariate FE: B-spline + (adaptive / chirp) Fourier columns.

Complementary to the orthogonal-polynomial univariate path: each source column
can emit cubic B-spline basis columns (sharp local threshold rules) and Fourier
sin/cos columns (periodic / chirp patterns), with an optional held-out-validated
adaptive-frequency + quadratic-argument-chirp detector. The shared univariate
scaffolding (``_dedup_collinear_source_cols``, ``score_features_by_mi_uplift``)
lives in the parent module ``_orthogonal_univariate_fe`` and is lazy-imported
in-body to avoid a cycle.
"""

from __future__ import annotations

from ._fourier_block_host import sincos_legs
import logging
from typing import Any, Optional, Sequence

import numpy as np
from .._fe_frame_ops import fe_frame_from_columns
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd

from mlframe.utils.log_throttle import log_throttle

from .._doc_attach import set_doc
from ._orth_extra_basis_fe_generate_doc import GENERATE_EXTRA_BASIS_FEATURES_DOC

logger = logging.getLogger(__name__)

__all__ = [
    "generate_extra_basis_features",
    "hybrid_orth_extra_basis_fe_with_recipes",
]

# Backlog #13: ``"wavelet"`` adds the Haar / localized
# multiresolution basis alongside the global Fourier + fixed-knot spline. Its
# legs are held-out-scale-selected in ``_wavelet_basis_fe`` and emitted here so
# the extra-basis path (``fe_hybrid_orth_enable`` / ``extra_bases``) can route
# them through the same MI-uplift gate. The standalone default-on stage
# (``fe_wavelet_enable``) reuses the same generator + recipe builder.
_EXTRA_BASIS_KINDS = ("spline", "fourier", "wavelet")

from ._orth_extra_basis_fe import (
    _ADAPTIVE_FE_RAW_USABILITY_CAP,
    _chirp_axis,
    _detect_fourier_freqs_for_col,
    _fit_chirp_warp_for_col,
    _fit_fourier_for_col,
    _fit_spline_for_col,
    _heldout_smooth_r2,
    _heldout_smooth_r2_fast,
    _heldout_smooth_r2_prep,
    _is_int_as_cat_axis,
)
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
from .._oom_retry import oom_resilient, reraise_oom

if TYPE_CHECKING:
    from ..engineered_recipes import EngineeredRecipe


def _std_vs(v: np.ndarray, thr: float) -> float:
    """A stand-in for ``float(np.std(v))`` that compares with ``thr`` exactly as the std does, at the cost of one min / max pass in the common case.

    For n values ``std >= range / sqrt(2 n)``, so when that bound clears ``2 * thr`` the std surely exceeds ``thr`` and a large value is returned; otherwise,
    and for a non-finite range, the std itself (a zero range is not shortcut: ``np.std`` of a constant float32 column carries a rounding residue, 9.5e-7 for 100
    values of 3.3, which the callers' threshold sees). The sin / cos / power legs of a real column have a range near 2, so the std is rarely computed."""
    n = v.size
    if n == 0:
        return float(np.std(v))
    rng = float(np.max(v)) - float(np.min(v))
    if not np.isfinite(rng):  # an infinite value gives a NaN std, a NaN value a NaN range: the std decides
        return float(np.std(v))
    if rng / np.sqrt(2.0 * n) > 2.0 * thr:
        return float("inf")
    return float(np.std(v))


def _adaptive_fe_ok_for_col(x, col, y_adapt, y_adapt_prep, fourier_adaptive, fourier_chirp, adaptive_allowed, r2=None) -> bool:
    """Whether the adaptive Fourier/chirp detector may run on one column: the raw column must not already be a strong smooth predictor of y, and it must be within the column cap."""
    if y_adapt is None or not (fourier_adaptive or fourier_chirp):
        return True
    _r2 = r2 if r2 is not None else _heldout_smooth_r2_fast(x, y_adapt_prep) if y_adapt_prep is not None else _heldout_smooth_r2(x, y_adapt)
    if not _r2 < _ADAPTIVE_FE_RAW_USABILITY_CAP:
        return False
    return adaptive_allowed is None or col in adaptive_allowed


def _emit_spline_legs(x, col, spline_knots, out_cols, meta) -> None:
    """Emit the cubic B-spline basis columns of one column; a failing fit is logged and that column's spline legs are skipped."""
    from mlframe.feature_selection.filters.engineered_recipes.shared import bspline_basis_values as _bspline_basis_values  # local import

    try:
        knots, lo, hi, n_basis = _fit_spline_for_col(x, spline_knots)
        span = max(hi - lo, 1e-12)
        z = np.clip((x - lo) / span, 0.0, 1.0)
        for i in range(n_basis):
            vals = _bspline_basis_values(z, knots, i, degree=3)
            # Skip near-constant columns - the boundary cubic
            # B-splines occasionally collapse to ~0 on quantile-
            # placed knots when ties pile at the edge.
            if _std_vs(vals, 1e-12) <= 1e-12:
                continue
            name = f"{col}__sp{i}"
            out_cols[name] = vals
            meta[name] = {
                "basis": "spline",
                "src": col,
                "knots": knots,
                "idx": i,
                "lo": float(lo),
                "hi": float(hi),
            }
    except Exception as exc:
        log_throttle(
            logger,
            "extra_basis_spline_raised",
            logging.WARNING,
            "generate_extra_basis_features: spline on col=%r raised " "%r; skipping spline for that column.",
            col,
            exc,
        )


@set_doc(GENERATE_EXTRA_BASIS_FEATURES_DOC)
@fe_timed("extra_basis")
def generate_extra_basis_features(
    X: pd.DataFrame,
    *,
    cols: Optional[Sequence[str]] = None,
    extra_bases: Sequence[str] = ("spline", "fourier"),
    fourier_freqs: Sequence[float] = (1.0, 2.0),
    fourier_powers: Sequence[int] = (1, 2),
    spline_knots: int = 5,
    dedup_collinear_sources: bool = True,
    dedup_corr_threshold: float = 0.999,
    y: Optional[np.ndarray] = None,
    fourier_adaptive: bool = False,
    fourier_adaptive_min_val_corr: float = 0.15,
    fourier_chirp: bool = False,
    fourier_chirp_min_val_corr: float = 0.15,
    max_adaptive_cols: Optional[int] = None,
) -> tuple[pd.DataFrame, dict]:
    """Emit the requested extra-basis columns per source column plus the fit metadata needed to build recipes; the full documentation is attached by ``set_doc``."""
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    extra_bases = tuple(b for b in extra_bases if b in _EXTRA_BASIS_KINDS)
    if not extra_bases:
        return pd.DataFrame(index=X.index), {}
    if dedup_collinear_sources:
        from . import _dedup_collinear_source_cols

        cols = _dedup_collinear_source_cols(
            X,
            list(cols),
            corr_threshold=dedup_corr_threshold,
        )
    out_cols: dict = {}
    meta: dict = {}
    fourier_freqs = tuple(float(f) for f in fourier_freqs)
    spline_knots = max(2, int(spline_knots))
    # Adaptive-frequency detection runs only when requested AND y is supplied.
    # The y array is coerced to float once here (Pearson on y is all the
    # phase-invariant periodogram needs); detection is gated per-column below.
    _y_adapt = None
    _y_adapt_prep = None
    if (fourier_adaptive or fourier_chirp) and y is not None:
        _y_adapt = np.asarray(y, dtype=_crit_np_dtype()).ravel()
        if _y_adapt.size != len(X) or not np.all(np.isfinite(_y_adapt)):
            _y_adapt = None
        else:
            # Hoist the y-only (x-independent) pieces of the per-column auto-gate ONCE for this fixed
            # _y_adapt (cProfile-driven,: _heldout_smooth_r2 cost 4.6s/50 calls - same train/val
            # split + val-side sums recomputed every column despite depending only on y). None on degenerate
            # y -> the loop below falls back to the exact original per-column function unchanged.
            _y_adapt_prep = _heldout_smooth_r2_prep(_y_adapt)
    # Coarse z-space frequency sweep grid for the adaptive detector. Covers a
    # wide period range (0.5 .. 8.0) at 0.5 stride; local refinement then
    # snaps to the true non-integer frequency. The set of frequencies the
    # detector may ADD is disjoint from the fixed grid by construction (a
    # fixed freq that already recovers the signal needs no adaptive twin).
    _adaptive_f_grid = adaptive_fourier_grid(len(X))  # 0.5 .. 16.0 at 0.5, then 1.0 steps up to a row-count-dependent top (see ``adaptive_fourier_grid``)
    # The CHIRP warp (u = sign(z)*z**2) concentrates a growing-frequency signal
    # at a HIGHER z-space frequency than the linear axis, so the chirp detector
    # sweeps a WIDER grid (0.5 .. 24.0). Phase-0: fast chirps land at u-space
    # peaks up to ~12 and the multitone deflation needs headroom above them.
    _chirp_f_grid = tuple(0.5 * k for k in range(1, 49))  # 0.5 .. 24.0
    from .._fe_deadline import fe_deadline_passed

    _adaptive_allowed = _adaptive_cols_by_relevance(X, cols, _y_adapt, max_adaptive_cols)
    _axis_fits, _axis_rng = _prefetch_axis_fits_for(X, cols, extra_bases, fourier_powers)
    _gate_cache, _pre_freqs = _prefetch_adaptive_fourier(
        X,
        cols,
        extra_bases,
        fourier_powers,
        _y_adapt,
        _y_adapt_prep,
        fourier_adaptive,
        fourier_chirp,
        _adaptive_allowed,
        _adaptive_f_grid,
        fourier_adaptive_min_val_corr,
        _axis_fits,
        _axis_rng,
    )
    _pre_chirp = _prefetch_chirp_fourier(X, cols, extra_bases, _y_adapt, _gate_cache, fourier_chirp, _chirp_f_grid, fourier_chirp_min_val_corr)

    leg_names: list = []  # fixed-grid Fourier legs registered by the scan, built together after it (``fill_fourier_legs``)
    leg_x: dict = {}

    from mlframe.feature_selection.filters._fast_host_ops import finite_any_all

    def _one_column(col):
        """The extra-basis columns of one source column as ``(out_cols, meta)`` (own dictionaries, so columns can be scanned together), ``None`` once the wall-clock budget has passed."""
        out_cols: dict = {}
        meta: dict = {}
        # Optional-enrichment wall-clock budget: stop the per-column extra-basis scan (spline / fourier / adaptive /
        # chirp + their pair-MI scoring) once MRMR.fit's deadline passes; return the partial output. No-op without a budget.
        if fe_deadline_passed():
            return None
        if col not in X.columns or not pd.api.types.is_numeric_dtype(X[col]):
            return {}, {}
        x = np.asarray(X[col].to_numpy(), dtype=_crit_np_dtype())  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
        any_finite, all_finite = finite_any_all(x)  # one compiled pass without the lock: the mask and its two reductions held it per column of the pool
        if not any_finite:
            return {}, {}
        if not all_finite:
            # A Fourier/spline/chirp basis over a NaN-containing column is unsound: the nanmean-imputed basis becomes a MISSINGNESS PROXY (its binned
            # MI ties / beats the genuine missingness-FE columns and displaces them from MRMR selection) AND the recipe replay does not impute
            # (transform() emits all-NaN). Skip; the missingness signal belongs to the dedicated missingness-FE family.
            # TODO(imputation): skipping the WHOLE column on a single NaN forfeits a genuine periodic/spline signal
            # whenever the column is only lightly missing. A proper fix is a fit-time imputation (e.g. median, or a
            # model-based fill) BAKED INTO the recipe so transform() replays the SAME fill - then the basis is a
            # genuine signal, not an all-NaN replay, and it no longer doubles as a missingness proxy (pair it with an
            # explicit missing-indicator column so the missingness signal still lands in its dedicated family). Until
            # then the conservative skip stays (correctness over coverage).
            return {}, {}
        # Auto-gate: only let the adaptive Fourier/chirp operators fire where the raw column is NOT already a strong smooth predictor of y (see _ADAPTIVE_FE_RAW_USABILITY_CAP).
        # Column-count cap on the expensive detector (see max_adaptive_cols): columns beyond it still get the cheap fixed-grid Fourier basis.
        _adaptive_fe_ok = (
            _gate_cache[col]
            if col in _gate_cache
            else _adaptive_fe_ok_for_col(x, col, _y_adapt, _y_adapt_prep, fourier_adaptive, fourier_chirp, _adaptive_allowed)
        )
        if "spline" in extra_bases:
            _emit_spline_legs(x, col, spline_knots, out_cols, meta)
        # Skip Fourier on integer-valued low-cardinality categorical group keys: sin/cos of an arbitrary label code (region 0..9)
        # is spurious periodicity that floods the support and displaces the genuinely useful grouped aggregates of that key.
        _fourier_extra_basis(
            extra_bases,
            x,
            fourier_powers,
            _y_adapt,
            _adaptive_fe_ok,
            _adaptive_f_grid,
            fourier_adaptive_min_val_corr,
            fourier_freqs,
            col,
            out_cols,
            meta,
            fourier_chirp,
            _chirp_f_grid,
            fourier_chirp_min_val_corr,
            _pre_freqs.get(col),
            _pre_chirp.get(col),
            leg_sink=leg_names,
            axis_fits=_axis_fits,
            axis_rng=_axis_rng,
        )
        if "fourier" in extra_bases:
            leg_x[col] = x
        # Backlog #13: Haar wavelet / localized multiresolution
        # legs. The per-column held-out scale-selection lives in the standalone
        # ``_wavelet_basis_fe`` module (candidate-count control via the noise-aware
        # held-out MAD floor + max_legs cap); here we only emit the selected legs
        # so the extra-basis MI-uplift gate can screen them like spline/Fourier.
        _wavelet_extra_basis(extra_bases, y, x, col, out_cols, meta)
        return out_cols, meta

    from .._edge_pool import map_on_edge_pool, until_first_none

    # The columns are independent (own detection, own legs): they are scanned on the edge-jobs pool and folded in column order, so the result is the serial one.
    results = map_on_edge_pool(_one_column, cols)
    for found in until_first_none(results):
        out_cols.update(found[0])
        meta.update(found[1])
    if leg_names:
        from ._extra_basis_legs_batch import fill_fourier_legs

        fill_fourier_legs(out_cols, meta, leg_names, leg_x)
    return fe_frame_from_columns(out_cols, X.index), meta


def _prefetch_axis_fits_for(X, cols, extra_bases, fourier_powers) -> "tuple[dict, dict]":
    """``({(column, power): (lo, span)}, {(column, power): max - min})`` of the Fourier axes of the all-finite numeric scanned columns, fitted together on the device when the swept verdict says so; two empty dicts otherwise.

    The finite test of a column is the device's (a column with a non-finite value gets no entry), not a host pass down the strided column; the range stands in for the host spread test of the scan.
    """
    if "fourier" not in extra_bases or len(cols) < 2:
        return {}, {}
    from ._fourier_axis_fit_gpu import use_device_axis_fit

    n = len(X)
    if not use_device_axis_fit(n, len(cols) * max(1, len(fourier_powers))):
        return {}, {}
    from ._fourier_axis_fit_gpu import prefetch_axis_fits

    columns = {}
    for col in cols:
        if col in X.columns and pd.api.types.is_numeric_dtype(X[col]):
            columns[col] = np.asarray(X[col].to_numpy(), dtype=_crit_np_dtype())
    ranges: dict = {}
    fits = prefetch_axis_fits(columns, tuple(int(p) for p in fourier_powers), _fit_fourier_for_col, ranges)
    return fits, ranges


def _spread_ok(v, rng, thr: float = 1e-12) -> bool:
    """``_std_vs(v, thr) > thr`` with the device's ``max - min`` ``rng`` (``None`` when unknown) settling the common case without a pass down the host column."""
    if rng is not None and rng / np.sqrt(2.0 * v.size) > 2.0 * thr:
        return True
    return _std_vs(v, thr) > thr


def _prefetch_heldout_r2_for(X, cols, y_adapt_prep) -> dict:
    """``{column: held-out cubic R^2}`` of the all-finite numeric scanned columns scored together on the device when the swept verdict says so; ``{}`` otherwise (each gate scores for itself)."""
    if y_adapt_prep is None or len(cols) < 2:
        return {}
    from ._heldout_gate_gpu import use_device_heldout_gate

    if not use_device_heldout_gate(len(X), len(cols)):
        return {}
    from ._heldout_gate_gpu import prefetch_heldout_r2
    from ._orth_extra_basis_fe import _heldout_smooth_r2_fast

    columns = {}
    for col in cols:
        if col in X.columns and pd.api.types.is_numeric_dtype(X[col]):
            x = np.asarray(X[col].to_numpy(), dtype=_crit_np_dtype())
            if np.isfinite(x).all():
                columns[col] = x
    return prefetch_heldout_r2(columns, y_adapt_prep, _heldout_smooth_r2_fast)


def _prefetch_adaptive_fourier(
    X,
    cols,
    extra_bases,
    fourier_powers,
    y_adapt,
    y_adapt_prep,
    fourier_adaptive,
    fourier_chirp,
    adaptive_allowed,
    f_grid,
    min_val_corr,
    axis_fits=None,
    axis_rng=None,
) -> "tuple[dict, dict]":
    """``(gate, freqs)``: the adaptive-Fourier gate of every scanned column and, when the batched device detector applies, the frequencies of all gated columns detected in one resident batch.

    The per-column device detector is a chain of about 100 launches and ten blocking reads per column; the columns are independent and share their row split, so the batch detector
    (``detect_fourier_freqs_batch``) runs the chain for all of them at once. Same inputs and the same arithmetic as the per-column call in :func:`_fourier_extra_basis`, so the lists are the same.
    ``freqs`` is empty (the columns detect for themselves) when the device mode is off, there is no target, or fewer than two columns qualify."""
    if y_adapt is None or "fourier" not in extra_bases or 1 not in [int(p) for p in fourier_powers] or not (fourier_adaptive or fourier_chirp):
        return {}, {}
    from .._edge_pool import map_on_edge_pool
    from ._fourier_detect_batch import detect_fourier_freqs_batch, device_batch_enabled

    def prepare(col):
        """``(col, gate, z)``: the column's gate and, when it passes it, the z-axis the detector reads; ``z`` is ``None`` for a column the main loop skips."""
        if col not in X.columns or not pd.api.types.is_numeric_dtype(X[col]):
            return col, None, None
        x = np.asarray(X[col].to_numpy(), dtype=_crit_np_dtype())
        rng = (axis_rng or {}).get((col, 1))  # known: the device found the column finite
        if rng is None and not np.isfinite(x).all():
            return col, None, None
        gate = _adaptive_fe_ok_for_col(x, col, y_adapt, y_adapt_prep, fourier_adaptive, fourier_chirp, adaptive_allowed, r2s.get(col))
        if not gate or not fourier_adaptive or _is_int_as_cat_axis(x) or not _spread_ok(x, rng):
            return col, gate, None
        lo_f, span_f = (axis_fits or {}).get((col, 1)) or _fit_fourier_for_col(x)
        return col, gate, (x - lo_f) / max(span_f, 1e-12)

    r2s = _prefetch_heldout_r2_for(X, cols, y_adapt_prep)
    prepared = map_on_edge_pool(prepare, list(cols))
    gate_cache = {col: gate for col, gate, _z in prepared if gate is not None}
    jobs = [(col, z) for col, _gate, z in prepared if z is not None]
    if len(jobs) < 2 or not device_batch_enabled():
        return gate_cache, {}
    found = detect_fourier_freqs_batch([(z, y_adapt, f_grid) for _c, z in jobs], min_val_corr=float(min_val_corr), min_rows=500, max_freqs=6)
    return gate_cache, {col: freqs for (col, _z), freqs in zip(jobs, found)}


def _adaptive_cols_by_relevance(X, cols, y, max_adaptive_cols):
    """Columns allowed to run the expensive adaptive/chirp detector under ``max_adaptive_cols``: the top ones by a cheap shape-agnostic dependence score
    (between-bin variance of y over 64 quantile bins of the column, on at most 50k rows), not the first ones by position. None = no restriction."""
    if max_adaptive_cols is None or y is None or len(cols) <= int(max_adaptive_cols):
        return None
    n = len(y)
    rows = np.arange(n) if n <= 50_000 else np.random.default_rng(0).choice(n, 50_000, replace=False)
    yy = np.asarray(y, dtype=_crit_np_dtype())[rows]
    yy = yy - yy.mean()
    from .._edge_pool import map_on_edge_pool

    # the columns are independent (a sort of 50k rows each: 5 s for 1000 columns on one thread), so they are scored on the edge-jobs pool and folded in column order
    scored = _device_relevance_scores(X, cols, rows, yy)
    if scored is None:
        scored = map_on_edge_pool(lambda c: _relevance_score(X, c, rows, yy), list(cols))
    scores = {c: score for c, score in zip(cols, scored) if score is not None}
    ranked = sorted(scores, key=lambda c: -scores[c])
    return set(ranked[: int(max_adaptive_cols)])


def _device_relevance_scores(X, cols, rows, yy) -> "list | None":
    """The scores of ``cols`` in column order (``None`` for a column the host skips), computed together on the device when the swept verdict says so; ``None`` when the host scores them."""
    if np.dtype(_crit_np_dtype()) != np.float32:
        return None
    from ._relevance_rank_gpu import relevance_scores, use_device_relevance

    if not use_device_relevance(len(rows), len(cols)):
        return None
    from .._edge_pool import map_on_edge_pool

    resident = _resident_relevance_scores(X, cols, rows, yy)
    if resident is not None:
        return resident

    def gather(c):
        """The column on ``rows``, or ``None`` for an absent, non-numeric or non-finite column (the host skips these)."""
        if c not in X.columns or not pd.api.types.is_numeric_dtype(X[c]):
            return None
        x = np.asarray(X[c].to_numpy(), dtype=np.float32)[rows]
        return x if np.isfinite(x).all() else None

    xs = map_on_edge_pool(gather, list(cols))
    live = [i for i, x in enumerate(xs) if x is not None]
    got = relevance_scores([xs[i] for i in live], yy) if live else np.empty(0)
    if got is None:
        return None
    out: list = [None] * len(xs)
    for i, v in zip(live, got):
        out[i] = float(v)
    return out


@oom_resilient
def _resident_relevance_scores(X, cols, rows, yy) -> "list | None":
    """:func:`_device_relevance_scores` for a frame whose columns the device store holds (a tagged copy of the fit's subsample): the rows are cut and the finiteness is read on the device, so no column is
    gathered or tested on the host; ``None`` when the store does not hold them (the host gather runs)."""
    try:
        import cupy as cp

        from .._fe_frame_device_store import frame_columns, frame_tags
        from ._relevance_rank_gpu import relevance_scores_resident

        names = [c for c in cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
        tags = frame_tags(X, names)
        if tags is None or not names:
            return None
        stored = frame_columns([X[c].to_numpy() for c in names], np.float32, tags)
        if stored is None:
            return None
        rows_d = cp.asarray(np.ascontiguousarray(rows, dtype=np.int64))
        from .._device_blocks import gather_rows

        cut = gather_rows(cp, stored, rows_d)
        got = relevance_scores_resident(list(cut), yy)
        if got is None:
            return None
        by_name = dict(zip(names, got))
        return [by_name.get(c) for c in cols]
    except Exception as exc:
        reraise_oom(exc)
        logger.warning("resident relevance scoring failed (%s: %s); the columns are gathered on the host", type(exc).__name__, exc)
        return None


def _relevance_score(X, c, rows, yy) -> "float | None":
    """The dependence score of column ``c`` for :func:`_adaptive_cols_by_relevance` (between-bin variance of ``yy`` over 64 quantile bins of the column at ``rows``), ``None`` for a column that is
    absent, not numeric or not finite on the sample."""
    if c not in X.columns or not pd.api.types.is_numeric_dtype(X[c]):
        return None
    x = np.asarray(X[c].to_numpy(), dtype=_crit_np_dtype())[rows]
    if not np.isfinite(x).all():
        return None
    from ._orth_extra_basis_fe_helpers import cached_stable_argsort

    order = cached_stable_argsort(x)  # shared with the held-out smoothness gate, which sorts the same column
    rank = np.empty(len(x), dtype=np.int64)
    rank[order] = np.arange(len(x))  # the inverse permutation is the rank vector (what a second argsort would return), in O(n)
    bins = np.minimum(rank * 64 // len(x), 63)
    cnt = np.bincount(bins, minlength=64)
    sm = np.bincount(bins, weights=yy, minlength=64)
    return float(np.sum(np.where(cnt > 0, sm * sm / np.maximum(cnt, 1), 0.0)))


def _prefetch_chirp_fourier(X, cols, extra_bases, y_adapt, gate_cache, fourier_chirp, chirp_f_grid, min_val_corr) -> dict:
    """``{col: chirp frequencies}`` of every gated column detected in one resident batch, the chirp-axis twin of :func:`_prefetch_adaptive_fourier` (same detector, held-out split and arithmetic as the
    per-column call in :func:`_emit_chirp_fourier_legs`, so the lists are the same). Empty (the columns detect for themselves) when the device mode is off, there is no target or fewer than two columns qualify.
    """
    if y_adapt is None or not fourier_chirp or "fourier" not in extra_bases:
        return {}
    from .._edge_pool import map_on_edge_pool
    from ._fourier_detect_batch import detect_fourier_freqs_batch, device_batch_enabled

    if not device_batch_enabled():
        return {}

    def prepare(col):
        """``(col, u_axis)`` for a column the chirp emitter would detect on, else ``(col, None)``: the same finiteness, gate and axis conditions as the emitter."""
        if col not in X.columns or not pd.api.types.is_numeric_dtype(X[col]) or not gate_cache.get(col):
            return col, None
        x = np.asarray(X[col].to_numpy(), dtype=_crit_np_dtype())
        if not np.isfinite(x).all() or _is_int_as_cat_axis(x):
            return col, None
        _c_mean, _c_std, _c_lo, _c_span = _fit_chirp_warp_for_col(x)
        if not (_c_span > 1e-12 and _c_std > 1e-12):
            return col, None
        u_axis = _chirp_axis(x, _c_mean, _c_std, _c_lo, _c_span)
        if not np.all(np.isfinite(u_axis)) or _std_vs(u_axis, 1e-12) <= 1e-12:
            return col, None
        return col, u_axis

    jobs = [(col, u) for col, u in map_on_edge_pool(prepare, list(cols)) if u is not None]
    if len(jobs) < 2:
        return {}
    found = detect_fourier_freqs_batch([(u, y_adapt, chirp_f_grid) for _c, u in jobs], min_val_corr=float(min_val_corr), min_rows=800, max_freqs=6)
    return {col: freqs for (col, _u), freqs in zip(jobs, found)}


def _emit_chirp_fourier_legs(x, col, y_adapt, adaptive_fe_ok, fourier_chirp, chirp_f_grid, fourier_chirp_min_val_corr, out_cols, meta, pre_freqs=None) -> None:
    """Emit the quadratic-warp (chirp axis) sin/cos legs of one column, detected by the same held-out multitone detector as the linear legs."""
    if fourier_chirp and y_adapt is not None and adaptive_fe_ok:
        _c_mean, _c_std, _c_lo, _c_span = _fit_chirp_warp_for_col(x)
        if _c_span > 1e-12 and _c_std > 1e-12:
            u_axis = _chirp_axis(x, _c_mean, _c_std, _c_lo, _c_span)
            if np.all(np.isfinite(u_axis)) and _std_vs(u_axis, 1e-12) > 1e-12:
                _chirp_freqs = (
                    list(pre_freqs)  # detected for all columns together beforehand (``_prefetch_chirp_fourier``)
                    if pre_freqs is not None
                    else _detect_fourier_freqs_for_col(
                        u_axis,
                        y_adapt,
                        f_grid=chirp_f_grid,
                        min_val_corr=float(fourier_chirp_min_val_corr),
                        min_rows=800,
                        max_freqs=6,
                    )
                )
                for _cf in _chirp_freqs:
                    sc_vals, cc_vals = sincos_legs(u_axis, _cf)
                    if _std_vs(sc_vals, 1e-12) > 1e-12:
                        name_qs = f"{col}__qsin{_cf:g}"
                        out_cols[name_qs] = sc_vals
                        meta[name_qs] = {
                            "basis": "fourier",
                            "src": col,
                            "kind": "sin",
                            "freq": float(_cf),
                            "arg": "quadratic",
                            "mean": float(_c_mean),
                            "std": float(_c_std),
                            "lo": float(_c_lo),
                            "span": float(_c_span),
                            "power": 1,
                            "adaptive": True,
                        }
                    if _std_vs(cc_vals, 1e-12) > 1e-12:
                        name_qc = f"{col}__qcos{_cf:g}"
                        out_cols[name_qc] = cc_vals
                        meta[name_qc] = {
                            "basis": "fourier",
                            "src": col,
                            "kind": "cos",
                            "freq": float(_cf),
                            "arg": "quadratic",
                            "mean": float(_c_mean),
                            "std": float(_c_std),
                            "lo": float(_c_lo),
                            "span": float(_c_span),
                            "power": 1,
                            "adaptive": True,
                        }


def adaptive_fourier_grid(n_rows: int) -> tuple:
    """Coarse z-space frequency grid of the adaptive Fourier detector: 0.5 steps up to 16 cycles over the column's range, then 1.0 steps up to ``clip(n_rows / 250, 16, 64)``.

    The detector can only lock a peak the grid reaches: a 20-cycle signal on 14000 rows went undetected with the old 16-cycle top (the fit then rebuilt it from a digit feature, held-out AUC 0.70 against 0.97 for the sine itself).
    The top grows with the rows because a faster oscillation needs more samples per cycle to pass the held-out gate; the refinement around the coarse peak (+-0.25 at 0.05) is unchanged.
    """
    top = int(min(64, max(16, n_rows // 250)))
    return tuple(0.5 * k for k in range(1, 33)) + tuple(float(f) for f in range(17, top + 1))


def _power_axis_usable(rng, n: int, xp) -> bool:
    """Whether the powered column of a Fourier candidate has a usable axis: with the device's ``rng`` (the column is known finite, ``rng`` its spread) only a spread that rounds to nothing needs the host spread test;
    without it the column must be finite and not constant. ``xp()`` builds the powered column when it is read."""
    if rng is None:
        return bool(np.all(np.isfinite(xp())) and _std_vs(xp(), 1e-12) > 1e-12)
    return not (rng / np.sqrt(2.0 * n) <= 2e-12 and _std_vs(xp(), 1e-12) <= 1e-12)


def _fourier_leg_meta(col, kind: str, freq: float, lo: float, span: float, power: int, adaptive: bool) -> dict:
    """The recipe metadata of one Fourier leg."""
    return {"basis": "fourier", "src": col, "kind": kind, "freq": float(freq), "lo": float(lo), "span": float(span), "power": power, "adaptive": adaptive}


def _emit_fourier_freq_legs(col, pfx: str, freq: float, z, lo: float, span: float, power: int, adaptive: bool, leg_sink, out_cols, meta) -> None:
    """The sin / cos legs of one frequency of a column: with ``leg_sink`` both are registered as ``None`` placeholders (their names appended to it) for ``fill_fourier_legs``, else they are built from the
    unit axis ``z()`` and a leg that is constant is left out."""
    if leg_sink is not None:
        for kind in ("sin", "cos"):
            name = f"{col}__{pfx}{kind}{freq:g}"
            out_cols[name] = None
            meta[name] = _fourier_leg_meta(col, kind, freq, lo, span, power, adaptive)
            leg_sink.append(name)
        return
    s_vals, c_vals = sincos_legs(z(), freq)
    for kind, vals in (("sin", s_vals), ("cos", c_vals)):
        if _std_vs(vals, 1e-12) > 1e-12:
            name = f"{col}__{pfx}{kind}{freq:g}"
            out_cols[name] = vals
            meta[name] = _fourier_leg_meta(col, kind, freq, lo, span, power, adaptive)


def _fourier_extra_basis(
    extra_bases,
    x,
    fourier_powers,
    _y_adapt,
    _adaptive_fe_ok,
    _adaptive_f_grid,
    fourier_adaptive_min_val_corr,
    fourier_freqs,
    col,
    out_cols,
    meta,
    fourier_chirp,
    _chirp_f_grid,
    fourier_chirp_min_val_corr,
    pre_freqs=None,
    pre_chirp_freqs=None,
    leg_sink=None,
    axis_fits=None,
    axis_rng=None,
):
    """Build the Fourier extra-basis candidates of one column; with ``leg_sink`` (a list) the fixed-grid legs are registered as ``None`` placeholders and their names appended to it,
    to be built for all columns together by ``fill_fourier_legs``."""
    if "fourier" in extra_bases and not _is_int_as_cat_axis(x):
        try:
            # POWER-ARGUMENT Fourier: build the Fourier on x**p for
            # p in fourier_powers, as a SELF-CONTAINED replayable recipe (raw x ->
            # x**p -> Fourier; 1-deep, no nesting). p=2 captures even-argument
            # CHIRPS like ``sin(a**2)`` (freq~1 on the a**2 argument reproduces it
            # exactly) that a Fourier on the linear argument cannot. p=1 keeps the
            # original ``{col}__sin{freq}`` name (back-compat with prior recipes).
            for pwr in fourier_powers:
                _p = int(pwr)
                _rng = (axis_rng or {}).get((col, _p))  # known: the device found the powered column finite, with this spread
                _fit = (axis_fits or {}).get((col, _p))
                _held: dict = {}

                def _xp(_held=_held, _p=_p):
                    """The powered column, built once and only where its values are read (a known column of the sink path never needs it)."""
                    if "v" not in _held:
                        _held["v"] = x if _p == 1 else np.power(x, _p)
                    return _held["v"]

                if not _power_axis_usable(_rng, x.size, _xp):
                    continue
                lo_f, span_f = _fit or _fit_fourier_for_col(_xp())

                def _z(_xp=_xp, lo=lo_f, span=span_f):
                    """The unit axis of the powered column (built where a detector or the host legs read it)."""
                    return (_xp() - lo) / max(span, 1e-12)

                _pfx = "" if _p == 1 else f"p{_p}"
                # ADAPTIVE-FREQUENCY: for the linear argument
                # (power==1) detect the column's dominant z-space frequency
                # from a coarse sweep + local refine, held-out validated.
                # The detected freq is ADDED to this column's freq set and
                # its sin/cos meta is tagged adaptive=True so MRMR protects
                # it past screening. Disjoint-by-detection from the fixed
                # grid: a fixed freq that already recovers the signal makes
                # the periodogram peak land near it, so the detector's
                # held-out gate is satisfied by the fixed twin too - but
                # we still tag/add the refined freq because the fixed grid
                # cannot express a non-integer period.
                _adaptive_freqs: list[float] = []
                if _p == 1 and pre_freqs is not None:
                    _adaptive_freqs = list(pre_freqs)  # detected for all columns together beforehand (``_prefetch_adaptive_fourier``)
                elif _p == 1 and _y_adapt is not None and _adaptive_fe_ok:
                    # max_freqs=6: a multitone superposition (3-4 genuine
                    # tones) needs enough sin/cos pairs to SPAN the signal
                    # subspace after the per-iteration deflation leaves a
                    # residual - 4 pairs recovered the 3-tone gate-A signal
                    # at OOS R^2 ~0.95 but 6 pairs lift it to ~0.985, a far
                    # safer margin above the 0.9 bar. Each extra freq still
                    # passes the held-out 0.30 floor, so noise never inflates
                    # the count (a pure-noise column stops at the first peak).
                    _adaptive_freqs = _detect_fourier_freqs_for_col(
                        _z(),
                        _y_adapt,
                        f_grid=_adaptive_f_grid,
                        min_val_corr=float(fourier_adaptive_min_val_corr),
                        min_rows=500,
                        max_freqs=6,
                    )
                _freqs_for_col = list(fourier_freqs)
                _adaptive_set: set[float] = set()
                for _af in _adaptive_freqs:
                    if not any(abs(_af - f) < 1e-9 for f in _freqs_for_col):
                        _freqs_for_col.append(_af)
                        _adaptive_set.add(_af)
                for freq in _freqs_for_col:
                    _emit_fourier_freq_legs(col, _pfx, freq, _z, lo_f, span_f, _p, freq in _adaptive_set, leg_sink, out_cols, meta)
            # ADAPTIVE-CHIRP: a SECOND argument-warp alongside
            # the linear-adaptive path above. The chirp axis u = sign(z)*z**2
            # (z standardised on the column) makes a growing-frequency
            # oscillation ``y ~ sin(2*pi*f*z**2)`` STATIONARY in u, so the
            # SAME held-out-validated multitone detector locks its frequency
            # and the emitted sin/cos on u reconstruct it - which a Fourier
            # on the linear argument cannot (Phase-0: linear R^2 0.07-0.53 vs
            # chirp 0.88 on a fast chirp). Emitted legs carry arg="quadratic"
            # (the warp the recipe replays) + adaptive=True (so MRMR protects
            # them past the screen, exactly like the linear adaptive legs).
            # Disjoint by name (``__qsin``/``__qcos``) from the linear legs;
            # additive (on a plain linear target the chirp legs are harmless,
            # Ridge regularises them to ~0). N-gated identically (>= 800 rows
            # inside the detector); a pure-noise column admits none.
            _emit_chirp_fourier_legs(
                x, col, _y_adapt, _adaptive_fe_ok, fourier_chirp, _chirp_f_grid, fourier_chirp_min_val_corr, out_cols, meta, pre_chirp_freqs
            )
        except Exception as exc:
            log_throttle(
                logger,
                "extra_basis_fourier_raised",
                logging.WARNING,
                "generate_extra_basis_features: fourier on col=%r raised " "%r; skipping fourier for that column.",
                col,
                exc,
            )


def _wavelet_extra_basis(extra_bases, y, x, col, out_cols, meta):
    """Build the wavelet extra-basis candidates when requested."""
    if "wavelet" in extra_bases and y is not None:
        try:
            from mlframe.feature_selection.filters._wavelet_basis_fe import (
                _dyadic_haar_leg,
                _select_wavelet_legs,
            )

            _yv = np.asarray(y).ravel()
            if _yv.size == x.size:
                xf = x[np.isfinite(x)]
                _w_lo = float(xf.min())
                _w_hi = float(xf.max())
                _w_span = max(_w_hi - _w_lo, 1e-12)
                _w_legs = _select_wavelet_legs(x, _yv, _w_lo, _w_span)
                if _w_legs:
                    _w_z = np.clip((x - _w_lo) / _w_span, 0.0, 1.0)
                    for _wj, _wk in _w_legs:
                        _w_leg = _dyadic_haar_leg(_w_z, _wj, _wk)
                        if _std_vs(_w_leg, 1e-12) <= 1e-12:
                            continue
                        name = f"{col}__haar_j{_wj}k{_wk}"
                        out_cols[name] = _w_leg
                        meta[name] = {
                            "basis": "wavelet",
                            "src": col,
                            "j": int(_wj),
                            "k": int(_wk),
                            "lo": float(_w_lo),
                            "span": float(_w_span),
                        }
        except Exception as exc:
            log_throttle(
                logger,
                "extra_basis_wavelet_raised",
                logging.WARNING,
                "generate_extra_basis_features: wavelet on col=%r raised " "%r; skipping wavelet for that column.",
                col,
                exc,
            )


def _build_recipe_from_meta(name: str, meta_entry: dict):
    """Materialise an ``EngineeredRecipe`` from one ``generate_extra_basis_features``
    meta entry. Returns None for unknown basis kinds (defensive)."""
    from ..engineered_recipes import (
        build_orth_fourier_recipe,
        build_orth_spline_recipe,
    )

    basis = meta_entry["basis"]
    if basis == "spline":
        return build_orth_spline_recipe(
            name=name,
            src_name=str(meta_entry["src"]),
            knots=np.asarray(meta_entry["knots"], dtype=_crit_np_dtype()),
            idx=int(meta_entry["idx"]),
            lo=float(meta_entry["lo"]),
            hi=float(meta_entry["hi"]),
        )
    if basis == "wavelet":
        # Backlog #13: Haar wavelet leg recipe (orth_wavelet).
        from .._wavelet_basis_fe_recipes import build_orth_wavelet_recipe

        return build_orth_wavelet_recipe(
            name=name,
            src_name=str(meta_entry["src"]),
            j=int(meta_entry["j"]),
            k=int(meta_entry["k"]),
            lo=float(meta_entry["lo"]),
            span=float(meta_entry["span"]),
        )
    if basis == "fourier":
        return build_orth_fourier_recipe(
            name=name,
            src_name=str(meta_entry["src"]),
            kind=str(meta_entry["kind"]),
            freq=float(meta_entry["freq"]),
            lo=float(meta_entry["lo"]),
            span=float(meta_entry["span"]),
            power=int(meta_entry.get("power", 1)),
            adaptive=bool(meta_entry.get("adaptive", False)),
            arg=str(meta_entry.get("arg", "linear")),
            mean=(None if meta_entry.get("mean") is None else float(meta_entry["mean"])),
            std=(None if meta_entry.get("std") is None else float(meta_entry["std"])),
        )
    return None


def _extra_basis_peak_bytes(X: "pd.DataFrame", y: Any = None, *, cols: Any = None, subsample_n: int = 0, **_ignored: Any) -> int:
    # Intentional float64: basis evaluation of the generated columns
    """Bytes the extra-basis family keeps alive at its peak: its legs for every scanned column on the decision rows (about 17 legs a column, float32 and float64 mixed, about 14 times a float64 column of the decision rows)."""
    n_rows = int(subsample_n) if isinstance(subsample_n, int) and 0 < subsample_n < len(X) else len(X)
    n_cols = len(cols) if cols is not None else int(X.shape[1])
    return n_rows * n_cols * 8 * 14


# Rejected (2026-11-21): decorating the family below with ``@reserves_host_block_budget(_extra_basis_peak_bytes)`` made the 100000 x 1000 fit slower (278-289 s against 247 s) and dropped selected column 4 ([2] against [2, 4]).
def hybrid_orth_extra_basis_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    extra_bases: Sequence[str] = ("spline", "fourier"),
    fourier_freqs: Sequence[float] = (1.0, 2.0),
    fourier_powers: Sequence[int] = (1, 2),
    spline_knots: int = 5,
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
    fourier_adaptive: bool = False,
    fourier_adaptive_min_val_corr: float = 0.15,
    fourier_chirp: bool = False,
    fourier_chirp_min_val_corr: float = 0.15,
    subsample_n: int = 0,
    subsample_seed: int = 42,
    max_adaptive_cols: Optional[int] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Layer 32 hybrid: spline + Fourier univariate basis FE + MI-greedy
    selection. Mirrors :func:`hybrid_orth_mi_fe_with_recipes` for the
    polynomial path but emits extra-basis columns (B-spline, Fourier)
    instead. Returns (X_augmented, scores, recipes).

    SUBSAMPLED DECISION. When ``subsample_n`` > 0 and the frame is
    larger, BOTH the expensive adaptive-frequency DETECTION and the MI ranking run
    on a seeded row SUBSAMPLE (the pair-search pattern), and the winning columns are
    REPLAYED at full n via ``apply_recipe`` (the recipe carries the detected
    frequency + axis params). This removes the ~n/subsample redundant rows from the
    periodogram detector (the dominant orth-FE CPU cost) and the plug-in-MI sweep,
    and aligns the family with the pair-search + univariate orth-FE. Default 0 =
    legacy full-data decision (byte-for-byte unchanged).

    The selection rule is the same TWO-GATE chain as the polynomial path:
    relative uplift >= min_uplift AND engineered_mi >= max(legacy floor,
    noise-aware floor). See :func:`hybrid_orth_mi_fe` for the rationale.

    ``fourier_adaptive`` (default False) forwards to
    :func:`generate_extra_basis_features` - when True, each source column's
    dominant z-space frequency is detected (held-out validated) and added to
    its Fourier set, with the emitted sin/cos recipes tagged ``adaptive=True``.

    ``fourier_chirp`` (default False) likewise forwards the ADAPTIVE-CHIRP path:
    the same held-out detector run on the quadratic-argument warp
    ``u = sign(z)*z**2``, emitting ``__qsin``/``__qcos`` legs tagged
    ``arg="quadratic"`` + ``adaptive=True`` (force-admitted past the uplift gate
    and MRMR-protected identically to the linear adaptive legs).
    """
    _full_n = len(X)
    _do_sub = isinstance(subsample_n, int) and 0 < subsample_n < _full_n
    if _do_sub:
        _sub_idx = np.sort(
            np.random.default_rng(int(subsample_seed)).choice(
                _full_n,
                size=int(subsample_n),
                replace=False,
            )
        )
        _Xd = X.iloc[_sub_idx].reset_index(drop=True)
        _yd = np.asarray(y)[_sub_idx]
    else:
        _Xd, _yd = X, y
    # DECISION (adaptive-frequency detection + MI ranking) on the (subsampled) fit frame.
    engineered, meta = generate_extra_basis_features(
        _Xd,
        cols=cols,
        extra_bases=extra_bases,
        fourier_freqs=fourier_freqs,
        fourier_powers=fourier_powers,
        spline_knots=spline_knots,
        y=_yd,
        fourier_adaptive=fourier_adaptive,
        fourier_adaptive_min_val_corr=fourier_adaptive_min_val_corr,
        fourier_chirp=fourier_chirp,
        fourier_chirp_min_val_corr=fourier_chirp_min_val_corr,
        max_adaptive_cols=max_adaptive_cols,
    )
    if engineered.empty:
        empty_scores = pd.DataFrame(
            columns=[
                "engineered_col",
                "source_col",
                "baseline_mi",
                "engineered_mi",
                "uplift",
            ]
        )
        return X, empty_scores, []
    from . import score_features_by_mi_uplift

    raw_X = _Xd[[c for c in (cols or _Xd.columns) if c in _Xd.columns and pd.api.types.is_numeric_dtype(_Xd[c])]]
    # Pass the per-column fit ``meta`` so the ENGINEERED extra-basis matrix is rebuilt DEVICE-BORN from the
    # resident raw operands (SF1c :311 collapse) instead of the host matrix uploading; None-safe host fallback.
    scores = score_features_by_mi_uplift(raw_X, engineered, _yd, nbins=nbins, meta=meta)
    from . import _target_entropy_nats, hybrid_abs_mi_floor

    abs_floor = hybrid_abs_mi_floor(scores, min_abs_mi_frac, _target_entropy_nats(_yd))
    qualified = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] >= abs_floor)]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    # FORCE-ADMIT adaptive Fourier columns: a single adaptive sin OR cos has a
    # LOW marginal |corr| / MI for a phase-shifted oscillation (the phase is
    # split between the two), so the per-column MI-uplift gate would drop them
    # even though the sin+cos PAIR recovers the signal. The adaptive detector
    # already validated the frequency on a held-out slice, so both legs are
    # admitted unconditionally here; the downstream MRMR adaptive-protection
    # block then keeps them past screening. Append in deterministic name order.
    _adaptive_names = [nm for nm, m in meta.items() if m.get("basis") == "fourier" and m.get("adaptive", False)]
    _keep_set = set(keep)
    for nm in _adaptive_names:
        if nm not in _keep_set and nm in engineered.columns:
            keep.append(nm)
            _keep_set.add(nm)
    recipes = []
    for name in keep:
        if name not in meta:
            continue
        r = _build_recipe_from_meta(name, meta[name])
        if r is not None:
            recipes.append(r)
    # OUTPUT at FULL n. Without subsampling ``engineered`` already holds full-n columns.
    # With subsampling, REPLAY each winner's recipe on the full X (the recipe carries the
    # detected frequency + axis params) so the appended columns are full length - output
    # equals a full-data fit GIVEN the same winners. A winner without a replayable recipe is
    # dropped (it could not be reproduced at transform time anyway).
    if _do_sub:
        from ..engineered_recipes import apply_recipe

        _full_cols: dict = {}
        for r in recipes:
            try:
                _full_cols[r.name] = np.asarray(apply_recipe(r, X))
            except Exception:  # noqa: PERF203 - per-iteration fault isolation is intentional, not a hoisting candidate
                log_throttle(logger, "extra_basis_subsample_replay_failed", logging.WARNING, "extra-basis subsample replay failed for %r; dropping.", r.name)
        X_aug = (
            pd.concat([X, fe_frame_from_columns(_full_cols, X.index)], axis=1) if _full_cols else X.copy(deep=False)
        )  # the replayed columns are full length: no consolidation copy
    else:
        X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores, recipes


def _detect_fourier_freq_for_col(
    z01: np.ndarray,
    y: np.ndarray,
    *,
    f_grid: Sequence[float],
    min_val_corr: float = 0.15,
    min_rows: int = 800,
) -> Optional[float]:
    """ADAPTIVE-FREQUENCY Fourier detector.

    The fixed Fourier univariate grid only covers z-space frequencies {1, 2}.
    An ARBITRARY-period oscillation (e.g. ``y = sin(3.7*x)``, ``sin(5.3*x)``)
    lands at a non-integer z-space frequency and is missed by the fixed grid
    (recovered at |corr| 0.02-0.23). This detector sweeps a coarse z-space
    frequency grid, locally refines around the peak, and returns the dominant
    frequency ONLY when a held-out validation slice confirms it - otherwise
    None (no adaptive column emitted).

    Method
    ------
    * Deterministic stride train/val split: ``val = arange(n) % 3 == 0`` (a
      third held out, no RNG so the recipe replays identically). The frequency
      is RANKED on train rows and CONFIRMED on the held-out val rows - a
      chance frequency that fits a train slice but not the held-out slice is
      rejected. This is the n-gated false-positive guard: a naive default-on
      version regressed 9 tests because at small n a chance frequency clears
      the gate. We require ``n >= min_rows`` (default 800) AND val-slice
      confirmation.
    * Rank ``f_grid`` by PERIODOGRAM POWER ``corr(sin)^2 + corr(cos)^2`` on the
      TRAIN rows (phase-invariant: a single sin or cos alone has low |corr| for
      a phase-shifted signal, so we must score the sin+cos pair jointly).
    * Local-refine ``+-0.25`` at ``0.05`` step around the coarse peak (still on
      train).
    * KEEP the refined freq only if ``sqrt(val-slice periodogram power) >=
      max(min_val_corr, 0.30)`` (the held-out effective |corr| of the sin+cos
      support clears the floor). Otherwise return None.

    Before the search, y is POLYNOMIAL-DETRENDED (cubic in z, train-fit /
    val-applied) so a monotone / smooth trend cannot masquerade as a low
    frequency; the 0.30 robust floor then rejects finite-sample chance peaks.
    See :func:`_detect_fourier_freqs_for_col` for the full rationale.

    ``z01`` is the SAME ``z = (x - lo) / span`` in [0, 1] that the Fourier
    emitter uses, so the detected frequency drops straight into the emitter's
    ``fourier_freqs`` for that column. ``y`` may be discrete or continuous;
    Pearson on y is fine because we only need a phase-invariant linear-usability
    score, not MI.

    Returns the SINGLE dominant validated frequency (or None). The multitone
    superposition case is handled by :func:`_detect_fourier_freqs_for_col`,
    which this delegates to (taking the first detected peak) - so the coarse-
    sweep + local-refine + held-out-gate contract is shared verbatim.
    """
    from ._orth_extra_basis_fe import _detect_fourier_freqs_for_col

    freqs = _detect_fourier_freqs_for_col(
        z01,
        y,
        f_grid=f_grid,
        min_val_corr=min_val_corr,
        min_rows=min_rows,
        max_freqs=1,
    )
    return float(freqs[0]) if freqs else None
