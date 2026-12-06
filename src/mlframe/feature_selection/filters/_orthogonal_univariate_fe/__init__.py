"""Univariate orthogonal-polynomial FE + MI-greedy selector for MRMR.

Three pieces:

1. ``generate_univariate_basis_features`` - for each source column, fit the
   per-basis preprocess (z-score for Hermite, min-max for Legendre/Chebyshev,
   non-negative shift for Laguerre), then emit ``He_n(z)`` / ``L_n(z)`` /
   ``T_n(z)`` / ``L^Lag_n(z)`` for n in ``degrees`` as new columns. Basis is
   auto-routed per column via ``basis_route_by_moments`` when ``basis='auto'``.

2. ``score_features_by_mi_uplift`` - batch-score each emitted column against
   y via the existing ``_plugin_mi_classif_batch_njit`` path (or sklearn KSG
   for regression-mode y). Returns ranked DataFrame with raw-column baseline,
   emitted MI, and ``uplift = MI / baseline_MI``.

3. ``hybrid_orth_mi_fe`` - pipeline: (a) generate univariate basis features
   for the user-selected source columns, (b) rank by MI uplift, (c) emit the
   top-K winners. Optionally appends user-requested pairwise outer products
   ``He_a(x_i) * He_b(x_j)`` for the strongest single-column winners.

Why this lives outside of polynom_pair_fe:

* polynom_pair_fe is a PAIR optimisation (learns coef_a, coef_b together via
  CMA-ES on a 2-arg bin_func), excellent for discovering interaction signal
  but expensive (~1000 optimisation steps per pair) and gated by
  ``fe_smart_polynom_iters > 0``. The univariate path is O(p * max_degree)
  evaluations + one MI ranking pass - 100-1000x cheaper - and complements
  the pair optimiser for single-feature non-linearities (y = sign(He_2(x_i)))
  that the pair path never explores.

* The hybrid is the user-requested combination: orthogonal-polynomial basis
  expansion FIRST (cheap, covers most low-degree non-linearities), MI-greedy
  ranking SECOND (filters to the actually-useful ones). Result feeds straight
  back into MRMR's standard relevance/redundancy gates as ordinary numeric
  columns.

``hybrid_orth_mi_fe_with_recipes`` is the default-on production entry point (``fe_univariate_basis_enable`` defaults to ``True``; see the "UNIVARIATE-BASIS FE - DEFAULT ON" call site in
``_mrmr_fit_impl/_fit_impl_core.py``); the standalone ``hybrid_orth_mi_fe`` (without the ``_with_recipes`` / transform-replay machinery) is a separate, directly callable utility for use outside MRMR.fit.
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fe_frame_ops import fe_column_is_numeric
from .._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS, source_of_engineered_name
from .._fe_frame_device_store import ROWS_ATTR, frame_fits, register_matrix
from .._fe_frame_ops import fe_frame_from_columns
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._relative_uplift import relative_uplift

from ..hermite_fe import basis_route_by_moments, polyeval_dispatch
from ..hermite_fe.shared import eval_basis_cell, is_nonpoly
from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES as _POLY_BASES
from ._orth_mi_backends import (
    _MI_BACKEND,
    _mi_classif_batch,
    mi_classif_batch_chunked,
    _mi_classif_batch_numba,
    _mi_classif_batch_sklearn,
    _select_mi_backend,
)
from ._orth_abs_floor import hybrid_abs_mi_floor
from ._orth_leaf_helpers import _source_from_engineered_name, _target_entropy_nats
from ._orth_scoring_memo import (
    orth_scoring_memo_scope,
    cached_raw_mi_baseline,
    cached_dense_finite_corr_matrix,
)
from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger(__name__)

__all__ = [
    "generate_univariate_basis_features",
    "basis_route_by_signal",
    "score_features_by_mi_uplift",
    "hybrid_orth_mi_fe",
    "generate_pair_cross_basis_features",
    "score_pair_cross_basis_by_mi_uplift",
    "hybrid_orth_mi_pair_fe",
    # Layer 23: recipe-aware entry points wired into MRMR.fit auto-pipeline.
    "hybrid_orth_mi_fe_with_recipes",
    "hybrid_orth_mi_pair_fe_with_recipes",
    # Layer 32: spline + Fourier extra-basis FE.
    "generate_extra_basis_features",
    "hybrid_orth_extra_basis_fe_with_recipes",
    # Cross-family fit-scoped scoring memo (raw-MI baseline + dense corr matrix).
    "orth_scoring_memo_scope",
    "cached_raw_mi_baseline",
    "cached_dense_finite_corr_matrix",
]

_BASIS_CODE = {"hermite": "He", "legendre": "L", "chebyshev": "T", "laguerre": "LL"}


def _evaluate_basis_column(
    x: np.ndarray,
    basis: str,
    degree: int,
    *,
    aux_for_fit: Optional[np.ndarray] = None,
    preprocess_params: Optional[dict] = None,
    return_params: bool = False,
):
    """Preprocess x to the basis domain, then evaluate the single basis function
    of given degree via a one-hot coefficient vector. Returns shape (n,) - or
    ``(values, params)`` when ``return_params=True``.

    The preprocess ``fit`` functions return a (z, params) tuple where z is the
    domain-mapped values - reuse z directly rather than calling apply with the
    untyped params dict (which can vary per basis: zscore -> mean/std; minmax
    -> lo/hi; shift -> lo).

    Layer 80 - ``aux_for_fit``: optional auxiliary x values to
    concatenate with ``x`` BEFORE the basis preprocess fits its params. Used
    by the semi-supervised FE wrapper (``fe_semi_supervised_enable``) to
    fit z-score / min-max / shift params on a labeled + unlabeled pool while
    still emitting basis values only for the labeled rows. y is never read
    here, so no leakage is introduced. When ``aux_for_fit=None`` (default)
    the legacy bit-exact path runs.

    2026-06-03 (audit cluster-aggregate-6) - ``preprocess_params`` / ``return_-
    params``: persist-and-replay the fit-time preprocess. With ``preprocess_-
    params`` set, the basis preprocess is APPLIED with the stored params instead
    of refit on ``x`` - so a recipe replayed on drifted test data maps a given
    row to the same engineered value as at fit. With ``return_params=True`` the
    fit path also returns the params it computed so the caller can persist them.
    """
    # Intentional float64: the numba fit/apply kernels unify their array dtypes, so a float32 operand next to float64 params fails typing
    basis_info = _POLY_BASES[basis]
    fit_fn = basis_info["fit"]
    if preprocess_params is not None:
        # REPLAY: apply the stored fit-time params; never refit on test x.
        apply_fn = basis_info["apply"]
        z = apply_fn(np.asarray(x, dtype=np.float64), preprocess_params)  # Intentional float64: fit/replay bit-identity contract (basis axis)
        params = preprocess_params
    elif aux_for_fit is not None and len(aux_for_fit) > 0:
        # Build params from the concatenated pool, then apply to ``x`` only.
        aux = np.asarray(aux_for_fit, dtype=np.float64)  # Intentional float64: fit/replay bit-identity contract (basis axis)
        finite_aux = aux[np.isfinite(aux)]
        if finite_aux.size > 0:
            pool = np.concatenate([np.asarray(x, dtype=np.float64), finite_aux])  # Intentional float64: fit/replay bit-identity contract (basis axis)
            _z_pool, params = fit_fn(pool)
            apply_fn = basis_info["apply"]
            z = apply_fn(np.asarray(x, dtype=np.float64), params)  # Intentional float64: fit/replay bit-identity contract (basis axis)
        else:
            z, params = fit_fn(x)
    else:
        z, params = fit_fn(x)
    z = np.ascontiguousarray(z, dtype=np.float64)  # Intentional float64: fit/replay bit-identity contract (basis axis)
    # The degree-th basis function of the axis: the one-hot polynomial for He / L / T / L^Lag, the single-function cell for fourier / rbf / sigmoid / pade.
    out = eval_basis_cell(basis, z, degree, params)
    return (out, params) if return_params else out

# Carved out to _orth_dedup.py (monolith-split, LOC budget); re-exported here so the
# package-facade name `_dedup_collinear_source_cols` and all internal callers keep working.
from ._orth_dedup import _dedup_collinear_source_cols

def evaluable_bases() -> tuple:
    """The registered bases that have a cell evaluator: the four orthogonal polynomials and fourier / rbf / sigmoid / pade (``hermite_fe._nonpoly_cells``).

    Before the cells existed the last four had a fit but no entry in ``polyeval_dispatch``, so every column and degree raised ``KeyError`` that the router swallowed; they are candidates now."""
    from mlframe.feature_selection.filters.hermite_fe.shared import NJIT_FUNCS as _NJIT_FUNCS

    return tuple(b for b in _POLY_BASES if b in _NJIT_FUNCS or is_nonpoly(b))


def basis_route_by_signal(
    x: np.ndarray,
    y: np.ndarray,
    *,
    degrees: Sequence[int] = (2, 3),
    candidate_bases: Optional[Sequence[str]] = None,
    aux_for_fit: Optional[np.ndarray] = None,
) -> str:
    """Signal-adaptive orthogonal-polynomial basis routing.

    Choose the basis whose best low-degree expansion is most LINEARLY usable for
    ``y`` (max ``|Pearson corr|`` over ``degrees``). The legacy
    ``basis_route_by_moments`` picks the basis from the marginal distribution of
    ``x`` ALONE (skew / kurtosis / spread), which mis-routes whenever the target's
    best linearising basis is not x's distributional "home" basis: a heavy-tailed
    or skewed x whose target is a clean polynomial is far better linearised by the
    z-scored Hermite expansion than by the moment-preferred Chebyshev / Laguerre.

    Bench (benchmarks/bench_basis_routing equivalent, 2026-06-03, 30 cases x 3
    seeds): moment-routing picked the signal-best basis in only 19/30 (63%); mean
    |corr| gap +0.128, max +0.80. Catastrophic moment mis-routes fixed - heavy-
    tailed cubic 0.17->0.93, gamma cubic 0.43->0.92, lognormal-square 0.68->0.92.

    Routing by linear usability (|corr|) rather than raw MI is deliberate: MI is
    monotone-invariant and would pick a basis whose feature is informative but NOT
    linearly usable by the shallow downstream the FE feeds (the project's
    MI-vs-linear-usability principle). The chosen basis is fixed into the
    EngineeredRecipe at fit time and replayed deterministically at transform time
    (no y needed at transform -> leakage-free). Falls back to
    ``basis_route_by_moments`` when y is degenerate / size-mismatched / too small.
    """
    if candidate_bases is None:
        candidate_bases = evaluable_bases()
    x = np.asarray(x, dtype=_crit_np_dtype())
    yv = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    if x.size < 30 or yv.size != x.size or not np.isfinite(yv).all() or float(np.std(yv)) < 1e-12:
        return basis_route_by_moments(x)
    best_basis = None
    best_corr = -1.0
    y_centred = yv.astype(np.float64) - float(yv.astype(np.float64).mean())  # Intentional float64: Pearson sums in double precision
    y_norm = float(np.sqrt(y_centred @ y_centred))
    _route_no_aux = aux_for_fit is None or length_of(aux_for_fit) == 0
    # MEMO SCOPE: all 4 candidate bases' preprocess fits run _detect_heavy_tail on the SAME x
    # (the verdict depends on x's values, not the basis), so memoise it for this routing sweep -> 4 sort-based
    # median+MAD probes collapse to 1 (byte-identical; the memo caches a deterministic boolean, id-keyed +
    # identity-verified, cleared at scope exit). Covers both the host and the GPU-resident orth-FE routing.
    from mlframe.feature_selection.filters.hermite_fe.shared import heavy_tail_memo_scope
    with heavy_tail_memo_scope():
        for basis in candidate_bases:
            bcorr = 0.0
            # FIT-ONCE per basis: z depends on (x, basis) not degree, so fit the
            # preprocess (incl the robust heavy-tail np.median axis) ONCE and evaluate both degrees
            # on the cached z - byte-identical to the per-degree _evaluate_basis_column, halving the
            # routing-probe medians (4 bases x 2 degrees = 8 fits -> 4). Aux-pool path stays per-degree.
            _zc = None
            if _route_no_aux:
                try:
                    _zf, _pf = _POLY_BASES[basis]["fit"](x)
                    _zc = np.ascontiguousarray(_zf, dtype=_crit_np_dtype())
                except Exception as e:
                    log_throttle(logger, "orth_basis_fit_failed_route", logging.WARNING, "basis fit for %r failed: %s", basis, e)
                    _zc = None
            for d in degrees:
                try:
                    if _zc is not None:
                        v = eval_basis_cell(basis, _zc, int(d), _pf)
                    else:
                        v = _evaluate_basis_column(x, basis, int(d), aux_for_fit=aux_for_fit)
                except Exception as e:  # nosec B112 - swallow converted to debug-log, non-fatal by design
                    logger.debug("suppressed: %s", e)
                    continue
                v = np.asarray(v, dtype=_crit_np_dtype())
                if v.size != yv.size or not np.all(np.isfinite(v)) or float(np.std(v)) < 1e-12:
                    continue
                c = _abs_pearson(v, y_centred, y_norm)
                if np.isfinite(c) and c > bcorr:
                    bcorr = c
            if bcorr > best_corr:
                best_corr = bcorr
                best_basis = basis
    if best_basis is None:
        return basis_route_by_moments(x)
    return best_basis

def _abs_pearson(v: np.ndarray, y_centred: np.ndarray, y_norm: float) -> float:
    """``abs(np.corrcoef(v, y)[0, 1])`` against a target already centred (``y_centred``) with its norm, without the 2 x 2 covariance matrix ``np.corrcoef`` builds per call."""
    vc = v.astype(np.float64)  # Intentional float64: Pearson sums in double precision
    vc -= vc.mean()
    return abs(float(vc @ y_centred) / (float(np.sqrt(vc @ vc)) * y_norm))


def _choose_univariate_basis(x: np.ndarray, y: Optional[np.ndarray], basis: str, basis_routing: str, degrees: Sequence[int], aux_col: Optional[np.ndarray]) -> str:
    """Basis for one source column: the pinned ``basis``, or under ``'auto'`` the signal-adaptive / moment-fingerprint route."""
    if basis == "auto":
        # signal-adaptive routing (route by which basis best
        # LINEARISES y) beats moment-routing on both linear and tree OOS
        # recovery (bench: corr-routing linear R^2 0.919 vs MI 0.769, tree
        # 0.852 vs 0.829; moment-routing mis-routed 11/30 cases, catastrophic
        # on heavy-tailed / skewed x). Requires y; falls back to moment
        # routing when y is unavailable (standalone callers) or degenerate.
        if basis_routing == "signal" and y is not None:
            return basis_route_by_signal(
                x, np.asarray(y), degrees=degrees, aux_for_fit=aux_col,
            )
        elif aux_col is not None and len(aux_col) > 0:
            aux_finite = aux_col[np.isfinite(aux_col)]
            if aux_finite.size > 0:
                return basis_route_by_moments(np.concatenate([x, aux_finite]))
            else:
                return basis_route_by_moments(x)
        else:
            return basis_route_by_moments(x)
    else:
        return basis


from ._orth_basis_memo import (  # basis memo moved to _orth_basis_memo
    _BASIS_MEMO,
    _BASIS_MEMO_LOCK,
    _BASIS_MEMO_MAX_BYTES,
    _BASIS_MEMO_MAX_ENTRIES,
    _basis_memo_key,
    _release_basis_memo,
)
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

_BASIS_INFLIGHT: "dict[tuple, list]" = {}  # content key -> [per-key build lock, waiters]; guarded by _BASIS_MEMO_LOCK


def _copy_on_write_active() -> bool:
    """Whether pandas copy-on-write is in force (always from pandas 3, an option before)."""
    try:
        if int(str(pd.__version__).split(".")[0]) >= 3:
            return True
        return bool(pd.options.mode.copy_on_write is True)
    except Exception as exc:  # an unreadable version or option: the safe answer is a deep copy
        log_throttle(logger, "orth_univariate.copy_on_write_unreadable", logging.WARNING, "pandas copy-on-write probe failed, assuming a deep copy: %s", exc)
        return False


@fe_timed("univariate_basis")  # was on _copy_on_write_active (a probe), so the basis build itself went untimed
def generate_univariate_basis_features(
    X: pd.DataFrame,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    dedup_collinear_sources: bool = True,
    dedup_corr_threshold: float = 0.999,
    y: Optional[np.ndarray] = None,
    basis_routing: str = "signal",
) -> pd.DataFrame:
    """:func:`_generate_univariate_basis_features_impl` with a content-keyed memo: the families of one fit ask for the same expansion of the same columns (17 calls, 4 distinct inputs in a 100000-row every-family fit).

    A hit returns a deep copy re-indexed to the caller's frame, so a caller that edits its result cannot corrupt the stored one."""
    key = _basis_memo_key(X, cols, degrees, basis, dedup_collinear_sources, dedup_corr_threshold, y, basis_routing)
    if key is None:
        return _generate_and_store_basis(X, None, cols, degrees, basis, dedup_collinear_sources, dedup_corr_threshold, y, basis_routing)
    out = _basis_memo_hit(key, X)
    if out is not None:
        return out
    from ._orth_scoring_memo import orth_shared_memo_enabled

    if not orth_shared_memo_enabled():
        return _generate_and_store_basis(X, key, cols, degrees, basis, dedup_collinear_sources, dedup_corr_threshold, y, basis_routing)
    # In-flight guard: the concurrent variant lanes ask for the same expansion at about the same time; the first builds it, the others wait on its per-key
    # lock and then read the memo, instead of each building the pool.
    with _BASIS_MEMO_LOCK:
        entry = _BASIS_INFLIGHT.get(key)
        if entry is None:
            entry = _BASIS_INFLIGHT[key] = [threading.Lock(), 0]
        entry[1] += 1
    try:
        with entry[0]:
            out = _basis_memo_hit(key, X)
            if out is not None:
                return out
            return _generate_and_store_basis(X, key, cols, degrees, basis, dedup_collinear_sources, dedup_corr_threshold, y, basis_routing)
    finally:
        with _BASIS_MEMO_LOCK:
            entry[1] -= 1
            if entry[1] == 0 and _BASIS_INFLIGHT.get(key) is entry:
                del _BASIS_INFLIGHT[key]


def _basis_memo_hit(key: tuple, X: pd.DataFrame) -> "pd.DataFrame | None":
    """The memoised expansion of ``key`` re-indexed to ``X``, or ``None``."""
    with _BASIS_MEMO_LOCK:
        hit = _BASIS_MEMO.get(key)
        # Under copy-on-write (pandas 3, or the option on) a shallow copy shares the blocks until a caller writes to one, which then copies that block alone: the hit costs no memory and cannot corrupt
        # the stored columns. Without it a shallow copy would share writable blocks, so the deep copy stays (PLAN-10: 687 MB of deep copies at 100000 x 1000).
        out = hit.copy(deep=not _copy_on_write_active()) if hit is not None else None
    if out is not None:
        out.index = X.index
    return out


def _generate_and_store_basis(
    X: pd.DataFrame, key: "tuple | None", cols: Any, degrees: Any, basis: str, dedup_collinear_sources: bool, dedup_corr_threshold: float, y: Any, basis_routing: str,
) -> pd.DataFrame:
    """Build the expansion and remember it under ``key`` (when hashable and within the memo's size bound)."""
    result = _generate_univariate_basis_features_impl(
        X, cols=cols, degrees=degrees, basis=basis, dedup_collinear_sources=dedup_collinear_sources, dedup_corr_threshold=dedup_corr_threshold, y=y, basis_routing=basis_routing,
    )
    if key is not None and isinstance(result, pd.DataFrame):
        from .._feature_engineering_mem_budget import host_share_bytes

        size = int(result.memory_usage(index=False).sum())
        memo_cap = host_share_bytes(_BASIS_MEMO_MAX_BYTES, 0.1)  # the cap, or a tenth of the RAM free now when that is less
        if size <= memo_cap:
            with _BASIS_MEMO_LOCK:
                while _BASIS_MEMO and (len(_BASIS_MEMO) >= _BASIS_MEMO_MAX_ENTRIES or sum(int(d.memory_usage(index=False).sum()) for d in _BASIS_MEMO.values()) + size > memo_cap):
                    _BASIS_MEMO.pop(next(iter(_BASIS_MEMO)), None)  # evict-ok: a miss regenerates the basis columns
                _BASIS_MEMO.setdefault(key, result.copy(deep=not _copy_on_write_active()))  # shallow under copy-on-write: the stored and the returned frame share blocks until one is written, then that block alone is copied
    return result


def _basis_source_cols(X: pd.DataFrame, cols: Any, dedup_collinear_sources: bool, dedup_corr_threshold: float) -> list:
    """The numeric source columns of the basis FE (all numeric columns when ``cols`` is None), collinear duplicates dropped when asked."""
    if cols is None:
        cols = [c for c in X.columns if fe_column_is_numeric(X, c)]
    else:
        # Explicit columns are filtered the same way ("non-numeric are silently skipped"): the triplet stage passes the caller's column list, which may hold a string key.
        cols = [c for c in cols if fe_column_is_numeric(X, c)]
    if dedup_collinear_sources:
        cols = _dedup_collinear_source_cols(X, list(cols), corr_threshold=dedup_corr_threshold)
    return list(cols)


def _fit_basis_once(x: np.ndarray, chosen_basis: str, aux_col: Any) -> tuple:
    """``(z, params)`` of the basis preprocess fitted once on ``x`` (double precision, the replay precision), or ``(None, None)`` when the aux pool is in play (its fit concatenates the pool per degree) or the fit raised."""
    if aux_col is not None and length_of(aux_col) != 0:
        return None, None
    try:
        z_fit, p_fit = _POLY_BASES[chosen_basis]["fit"](x)
        return np.ascontiguousarray(z_fit, dtype=np.float64), p_fit  # Intentional float64: fit/replay bit-identity contract (basis axis)
    except Exception as e:
        log_throttle(logger, "orth_basis_fit_failed_gen", logging.WARNING, "basis fit for %r failed: %s", chosen_basis, e)
        return None, None


def _generate_univariate_basis_features_impl(
    X: pd.DataFrame,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    dedup_collinear_sources: bool = True,
    dedup_corr_threshold: float = 0.999,
    y: Optional[np.ndarray] = None,
    basis_routing: str = "signal",
) -> pd.DataFrame:
    """For each column in cols, emit ``basis_n(x)`` columns for n in degrees.

    Parameters
    ----------
    X : DataFrame
        Source frame. Only numeric columns are processed; non-numeric are
        silently skipped.
    cols : sequence of column names, optional
        Columns to expand. None = all numeric columns.
    degrees : sequence of int
        Polynomial degrees to emit. degree=1 is the identity-after-preprocess
        and rarely uplifts MI, so the default starts at 2.
    basis : {'auto', 'hermite', 'legendre', 'chebyshev', 'laguerre'}
        'auto' routes per column via the moment fingerprint at
        ``basis_route_by_moments`` (skew>1.5 + one-sided -> laguerre; near-
        Gaussian -> hermite; bounded -> chebyshev; else chebyshev).
    dedup_collinear_sources : bool, default True
        When True, drop near-duplicate source columns (Pearson |corr| >=
        ``dedup_corr_threshold`` against an already-kept source) BEFORE
        basis enumeration. Defaults ON because the alternative emits N
        copies of the same basis column for N collinear sources and
        downstream MRMR cannot distinguish them (Layer 27 incident).

    Returns
    -------
    DataFrame of new columns named ``"{col}__{basis_code}{degree}"`` (e.g.
    ``"x1__He2"``, ``"x2__T3"``).
    """
    _cols_auto = cols is None
    cols = _basis_source_cols(X, cols, dedup_collinear_sources, dedup_corr_threshold)
    # Layer 80: semi-supervised unlabeled-pool augmentation. When
    # ``fe_semi_supervised_enable`` is active inside MRMR.fit, the wrapper
    # pushes a {col_name -> unlabeled_values} mapping into a thread-local; the
    # mapping is consumed HERE so the per-column basis preprocess (z-score /
    # min-max / shift) fits on the bigger pool while engineered values are
    # still emitted only for labeled rows. y is never inspected here, so the
    # augmentation is leakage-free by construction.
    from .._semi_supervised_fe import get_unlabeled_pool as _get_unlabeled_pool
    _aux_pool = _get_unlabeled_pool()
    code = _BASIS_CODE
    out_cols: dict = {}
    from .._fe_deadline import fe_deadline_passed
    from .._univariate_route_device import route_columns_on_device

    # The routing of all eligible columns in one device pass when the signal router applies (a column it cannot route is decided by the host router below).
    _cells_on_device = os.environ.get("MLFRAME_UNIVARIATE_CELLS_DEVICE", "1").strip() != "0"
    # the cells of the device-routed columns are built on the device too (float32; selection-equivalent to the host cells, see ``build_cells_on_device``), from the block that routed them
    _device_cells: dict = {}
    _device_basis = (
        route_columns_on_device(X, cols, y, degrees, _cols_auto, _aux_pool, cells_sink=_device_cells if _cells_on_device else None, code=_BASIS_CODE)
        if (basis == "auto" and basis_routing == "signal")
        else {}
    )
    from .._univariate_route_device import build_cells_on_device

    _unbuilt = {c: b for c, b in _device_basis.items() if c not in _device_cells}
    if _unbuilt and _cells_on_device:
        _device_cells.update(build_cells_on_device(X, _unbuilt, degrees, _BASIS_CODE))
    def _one_column(col):
        """The cells of one column (``{}`` when it is skipped, ``None`` once the fit deadline has passed); a column reads only its own data, so columns may run on the pool."""
        cells: dict = {}
        if col in _device_cells:
            return dict(_device_cells[col])
        # Optional-enrichment wall-clock budget: stop the per-column basis scan once MRMR.fit's deadline passes and return
        # whatever was engineered so far (the core selection still produces a usable partial). No-op when no budget is set.
        if fe_deadline_passed():
            return None
        # BUG FIX (test_layer23::test_replay_matches_fit_time_values): the fit axis must have the replay's precision (float64), NOT
        # _crit_np_dtype()'s f32 relaxation. The basis-preprocess params computed from ``x`` here get frozen
        # into an EngineeredRecipe and replayed at transform() time by
        # engineered_recipes._orth_basis_recipes._eval_orth_basis_column, which unconditionally casts its
        # column to float64 before applying them. An f32-computed fit axis drifts ~1e-6 abs / ~1e-4 rel from
        # the f64 replay axis on ~80%+ of rows (confirmed empirically: same mean/std, different z-score
        # arithmetic precision) - affects EVERY hybrid-orth column, independent of row-subsampling. The f32
        # relaxation stays for the separate MI-uplift SCORING casts in ``score_features_by_mi_uplift`` (a
        # ranking decision, not a persisted value) - only this closed-form VALUE materialisation must match
        # replay bit-for-bit.
        x = np.asarray(X[col].to_numpy(), dtype=np.float64)  # Intentional float64: fit/replay bit-identity contract (basis axis)
        # Skip orthogonal-polynomial expansion on integer-valued low-cardinality categorical group keys: T_n / He_n of an
        # arbitrary label code (region 0..9) is spurious - it fits the label->target mapping, floods the candidate pool, and
        # displaces the genuinely useful grouped aggregates of that key. Continuous / high-card columns keep the expansion. The
        # skip applies ONLY when ``cols`` was auto-detected (the default-on MRMR scan over every column): an EXPLICIT caller-
        # provided ``cols`` is trusted as-is, because a 3-level ORDINAL integer (a binned threshold) is a legitimate basis-FE
        # axis the caller asked for - only the auto scan over arbitrary group-key labels needs protecting.
        if _cols_auto and _is_int_as_cat_axis(x):
            return {}
        finite_mask = np.isfinite(x)
        if not finite_mask.all():
            # An orthogonal-polynomial basis over a NaN-containing column is unsound: the recipe replay path does NOT impute (NaN in -> NaN out, so
            # transform() emits an all-NaN engineered column), and fit-time the nanmean-imputed basis becomes a MISSINGNESS PROXY whose binned MI ties /
            # beats the genuine missingness-FE columns (is_missing__/missingness_pattern), displacing them from MRMR selection. Skip the column; the
            # missingness signal belongs to the dedicated missingness-FE family, not to a non-replayable mean-imputed polynomial.
            return {}
        aux_col = None
        if _aux_pool is not None and col in _aux_pool:
            aux_col = _aux_pool[col]
        # For auto-routing, fit the moment fingerprint on the SAME pool so
        # train and unlabeled augmentation agree on basis selection.
        # ONE heavy-tail memo scope per column (cProfile-driven): basis_route_by_signal already
        # memoizes the robust heavy-tail detect over its 4-basis probe, but the FIT-ONCE build below re-detected
        # the same np.median/MAD on the identical column OUTSIDE that scope - the dominant post-subsample
        # np.median caller (154 -> ~77 detects on F2). Wrapping route + build in one nesting-safe scope makes the
        # build an identity-verified cache hit on the routing detect (collision-proof: the memo returns a cached
        # verdict only when the stored array IS x). Cleared at column exit, so no cross-column ref retention.
        from mlframe.feature_selection.filters.hermite_fe.shared import heavy_tail_memo_scope
        with heavy_tail_memo_scope():
            chosen_basis = _device_basis.get(col)
            if not chosen_basis:
                chosen_basis = _choose_univariate_basis(x, y, basis, basis_routing, degrees, aux_col)
            if chosen_basis not in _POLY_BASES:
                log_throttle(
                    logger, "univariate_basis_unknown_basis", logging.WARNING,
                    "generate_univariate_basis_features: unknown basis %r for col %r; skipping", chosen_basis, col,
                )
                return {}
            # FIT-ONCE-PER-COLUMN: the basis preprocess ``z`` + params depend ONLY on
            # (x, basis), NOT on degree - the degree only swaps the one-hot coefficient. Re-fitting it
            # inside the degrees loop recomputed the robust heavy-tail axis (np.median/MAD) once per
            # degree, the dominant np.median caller in the post-subsample CPU tail. Fit ``z`` ONCE here
            # and evaluate each degree via polyeval_dispatch on the cached ``z`` - BYTE-IDENTICAL to the
            # per-degree _evaluate_basis_column (same fit_fn(x) -> same z -> same polyeval). The rare
            # aux-pool path keeps the per-degree call (its fit concatenates the pool; left untouched).
            _z_cached, _p_fit = _fit_basis_once(x, chosen_basis, aux_col)
        for d in degrees:
            try:
                if _z_cached is not None:
                    vals = np.asarray(eval_basis_cell(chosen_basis, _z_cached, int(d), _p_fit)).astype(_crit_np_dtype(), copy=False)  # one rounding to the output dtype, as the replay's cast
                else:
                    vals = _evaluate_basis_column(
                        x, chosen_basis, int(d), aux_for_fit=aux_col,
                    )
                cells[f"{col}__{code.get(chosen_basis, chosen_basis)}{d}"] = vals
            except Exception as exc:  # noqa: PERF203 - per-iteration fault isolation is intentional, not a hoisting candidate
                log_throttle(
                    logger, "univariate_basis_eval_raised", logging.WARNING,
                    "generate_univariate_basis_features: basis=%r degree=%d on col=%r raised %r; skipping", chosen_basis, d, col, exc,
                )
                continue
        return cells

    _run_columns_with_heavy_tail_flags(X, cols, [c for c in cols if c not in _device_cells and not (_aux_pool is not None and c in _aux_pool)], _one_column, out_cols)
    return fe_frame_from_columns(out_cols, X.index)


_HEAVY_TAIL_BLOCK_BYTES = 64 * 1024 * 1024


def _run_columns_with_heavy_tail_flags(X: Any, cols: list, flag_cols: list, one_column: Any, out_cols: dict) -> None:
    """Run ``one_column`` over ``cols`` on the edge pool into ``out_cols``, with the heavy-tail verdicts of ``flag_cols`` computed in batches first and dropped afterwards."""
    from .._edge_pool import map_on_edge_pool, until_first_none
    from mlframe.feature_selection.filters.hermite_fe.shared import clear_heavy_tail_flags

    _prefill_heavy_tail_flags(X, flag_cols)
    try:
        for found in until_first_none(map_on_edge_pool(one_column, cols)):
            out_cols.update(found)
    finally:
        clear_heavy_tail_flags()


def _prefill_heavy_tail_flags(X: Any, cols: list) -> None:
    """The heavy-tail verdict of every column the host will route, in device batches bounded in bytes: the per-column median and MAD pass costs 20 ms at 100000 rows, the batch 3 ms."""
    from mlframe.feature_selection.filters.hermite_fe.shared import heavy_tail_flag_seen, precompute_heavy_tail_flags

    if len(cols) < 4:
        return
    n = len(X)
    per_block = max(4, _HEAVY_TAIL_BLOCK_BYTES // max(1, 8 * n))
    for i in range(0, len(cols), per_block):
        part = cols[i : i + per_block]
        block = [np.asarray(X[c].to_numpy(), dtype=np.float64) for c in part]  # Intentional float64: the key is the dtype the per-column call sees
        finite = [bool(np.isfinite(b).all()) for b in block]
        kept = [b for b, ok in zip(block, finite) if ok]
        native = [X[c].to_numpy() for c, ok in zip(part, finite) if ok]
        kept_names = [c for c, ok in zip(part, finite) if ok]
        rows_tag = getattr(X, "attrs", {}).get(ROWS_ATTR)
        # columns whose flag an earlier sweep of this process computed are restored by the precompute without going up: only the new ones are uploaded
        fresh = [j for j, b in enumerate(kept) if not heavy_tail_flag_seen(b)]
        tags = None if rows_tag is None else [(rows_tag, str(kept_names[j])) for j in fresh]
        stack = _fresh_device_stack([native[j] for j in fresh], tags, frame_fits(len(X), len(cols))) if fresh else None
        if stack is not None and len(fresh) < len(kept):
            known = set(fresh)
            precompute_heavy_tail_flags([kept[j] for j in fresh], device_stack=stack)
            precompute_heavy_tail_flags([b for j, b in enumerate(kept) if j not in known])
        else:
            precompute_heavy_tail_flags(kept, device_stack=stack)


def _fresh_device_stack(native: list, tags: "list | None" = None, use_store: bool = True) -> Any:
    """The ``(k, n)`` double-precision device matrix of the columns: the stored device copies of the frame's own columns, else one float32 block upload (float32 widens exactly), widened on the device; None when neither applies. ``tags`` key the columns by the rows signature and the column name (see ``frame_columns``)."""
    try:
        import cupy as cp

        from .._fe_frame_device_store import frame_columns

        dev = frame_columns(native, None, tags) if use_store else None
        if dev is not None and len(dev) == len(native):
            return cp.stack(dev).astype(cp.float64)  # Intentional float64: the host cast is float64, widening is exact
        if all(c.dtype == np.float32 for c in native):
            return cp.asarray(np.stack(native)).astype(cp.float64)  # Intentional float64: the flags see the host cast's values for half the upload bytes
    except Exception as exc:  # no device or no numpy view of the frame: the block is uploaded as before
        logger.debug("heavy-tail prefill: device block not built (%s: %s)", type(exc).__name__, exc)
    return None


# Carved out to _orth_gpu_resident.py (monolith-split, LOC budget); re-exported here so the
# package-facade names and all internal callers keep working.
from ._orth_gpu_resident import _raise_if_vram_insufficient, _gpu_build_and_score_univariate

def score_features_by_mi_uplift(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    nbins: int = 10,
    meta: dict | None = None,
) -> pd.DataFrame:
    """Score each engineered column by MI uplift vs its raw source column.

    Parameters
    ----------
    raw_X : DataFrame
        Original source columns.
    engineered_X : DataFrame
        Output of ``generate_univariate_basis_features``. Column names must
        carry the ``"{source}__{basis_code}{degree}"`` suffix so the source
        baseline can be looked up.
    y : array-like (n,)
        Target. Must be discrete (binary or multiclass int codes); for
        continuous y, bin via ``pd.qcut`` first.
    nbins : int
        Quantile bins for column binning before MI computation.

    Returns
    -------
    DataFrame with columns ``[engineered_col, source_col, baseline_mi,
    engineered_mi, uplift]`` sorted by ``uplift`` descending.
    """
    from .._orthogonal_shared import coerce_y_classif

    y_arr = coerce_y_classif(y)
    raw_cols = list(raw_X.columns)
    from .._fe_usability_signal import _crit_np_dtype
    raw_np = raw_X.to_numpy(dtype=_crit_np_dtype())  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); scale-robust MI
    register_matrix(raw_np, raw_X, raw_cols)
    # SF1a class-B :311 collapse: the RAW baseline matrix is the fit-constant raw columns verbatim;
    # under STRICT it already routes through the resident plug-in but re-uploads fresh at _orth_mi_backends:311.
    # Ride the resident-operand cache so it uploads ONCE. Same percentile-edge resident estimator the host STRICT
    # path uses -> byte-identical per-column raw MI -> byte-identical uplift baseline. None on cupy failure /
    # non-strict -> the EXACT host scorer (byte-identical default path untouched).
    from .._resident_raw_mi import resident_raw_baseline_mi

    raw_mi = resident_raw_baseline_mi(raw_np, y_arr, ("uplift_raw_baseline", tuple(raw_cols)), nbins=nbins)
    if raw_mi is None:
        raw_mi = _mi_classif_batch(raw_np, y_arr, nbins=nbins)
    raw_mi = np.asarray(raw_mi, dtype=np.float64)  # Intentional float64: raw-MI statistic input
    raw_mi_map = dict(zip(raw_cols, raw_mi.tolist()))
    # SF1b/1c class-A/C :311 collapse: when EVERY engineered column is a poly leg (He/T/L/LL), the
    # engineered matrix is rebuilt DEVICE-BORN from the resident raw operands and scored through the SAME resident
    # plug-in MI (no host materialise/upload) - the uplift RATIO stays internally consistent (numerator + baseline
    # on the SAME estimator). EXTRA-BASIS columns (spline/Fourier/chirp/wavelet) are not GPU-ported -> the helper
    # returns None and the engineered matrix stays on the host chunked scorer (SF1c irreducible born-fresh transient).
    # ENGINEERED-matrix MI, device-born when possible so the host matrix never uploads at _orth_mi_backends:311.
    # ``meta`` (supplied by the EXTRA-BASIS caller) carries per-column fit params (freq/knots/lo/span/mean/std),
    # so the extra-basis families (spline/Fourier/chirp/wavelet) rebuild ON device from the resident raw operands
    # (SF1c all-device). Without meta (the poly-univariate caller) the poly-leg twin rebuilds from the names.
    # Either device path returns None (STRICT off / non-poly / unrecognised basis / cupy fault) -> the exact host
    # chunked scorer (bit-identical, bounds peak RAM). BOTH engineered + raw baseline use the SAME resident
    # estimator so the uplift RATIO stays internally consistent.
    if meta is not None:
        from ._extra_basis_resident import extra_basis_eng_mi_resident

        eng_mi = extra_basis_eng_mi_resident(raw_X, engineered_X, y_arr, meta, nbins=nbins)
    else:
        from ._uplift_univariate_resident import uplift_univariate_eng_mi_resident

        eng_mi = uplift_univariate_eng_mi_resident(raw_X, engineered_X, y_arr, nbins=nbins)
    if eng_mi is None:
        # Column-chunked MI scoring -> bit-identical, bounds peak RAM at scale (see mi_classif_batch_chunked).
        eng_mi = mi_classif_batch_chunked(engineered_X, y_arr, nbins=nbins)
    eng_mi = np.asarray(eng_mi, dtype=np.float64)  # Intentional float64: engineered-MI statistic input
    rows = []
    _raw_cols_set = frozenset(raw_cols)  # O(1)-lookup fast path for _source_from_engineered_name, built ONCE
    for j, eng_name in enumerate(engineered_X.columns):
        # D1: recover the true source via longest raw-prefix match, not a blind
        # first-``"__"`` split (which mis-stems one-hot sources like ``"city__NY"``).
        source = _source_from_engineered_name(eng_name, _raw_cols_set)
        baseline = float(raw_mi_map.get(source, 0.0))
        emi = float(eng_mi[j])
        uplift = relative_uplift(emi, baseline)
        rows.append({
            "engineered_col": eng_name,
            "source_col": source,
            "baseline_mi": baseline,
            "engineered_mi": emi,
            "uplift": uplift,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("uplift", ascending=False).reset_index(drop=True)
    return df


def hybrid_orth_mi_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hybrid pipeline: univariate orthogonal-polynomial expansion + MI-greedy
    selection.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with the selected top-K MI-uplifted basis columns
            appended. Index preserved.
        scores : the full ranking DataFrame (winners + rejects), useful for
            debugging which transforms uplifted vs which didn't.

    The selection rule is ``uplift >= min_uplift`` then top-K by uplift. A
    basis column with engineered_MI < its source baseline never enters the
    output even if it makes the top-K - the uplift gate dominates.

    Example
    -------
    >>> rng = np.random.default_rng(0)
    >>> n = 2000
    >>> x1 = rng.standard_normal(n)
    >>> x2 = rng.uniform(-1, 1, n)
    >>> X = pd.DataFrame({"x1": x1, "x2": x2})
    >>> y = (x1 ** 2 + x2 ** 3 > 1.0).astype(int)  # He_2(x1) + L_3(x2) signal
    >>> X_aug, scores = hybrid_orth_mi_fe(X, y, degrees=(2, 3))
    >>> # X_aug now has x1__He2 and x2__L3 appended (assuming uplift > 1.05)
    """
    if cols is not None:
        # An explicit column list may hold a non-numeric key (the triplet stage passes the caller's list); both builders below read the values as floats, so keep the numeric columns only.
        cols = [c for c in cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    # MATRIX-NATIVE resident path (Piece 3, gated default-off): build the candidate matrix ON the device + score plug-in MI resident (no H2D). Falls back to the
    # host build/scoring on any failure or when off. STRICT: under MLFRAME_FE_GPU_STRICT this device-born build is FORCED even when the
    # MLFRAME_FE_GPU_RESIDENT_BASIS_MI opt-out turned it off - the STRICT mandate is "every selection- equivalent GPU twin runs on the device", and the
    # orth-univariate basis build IS one (already default-on, parity-validated). Without this, STRICT + that opt-out would host-materialise the (n,
    # cols*bases*degrees) expansion and upload it at _orth_mi_backends._mi_classif_batch:311; with it the operands upload once and the basis is evaluated
    # on-device (line 311 is never reached for THIS family). Scope note: the orth-uni hybrid is NOT the dominant :311 H2D site - a full-fit byte-audit
    # (F2 300k strict) attributes ~78% of the :311 upload to the conditional-gate _gate_grid_mi (host-built tau-grid (n, k<=527) matrices, which
    # have NO device operand/basis handoff and whose residency was separately bench-rejected, see _conditional_gate_fe.cheap_row_argmax_scan). This edit closes
    # only the narrow STRICT+opt-out orth-uni residual; it is selection-equivalent and wall-neutral. Any GPU failure resets _gpu_eng -> host fallback.
    _gpu_eng = None  # (eng_matrix_cupy, names) when the GPU path produced candidates
    try:
        from .._gpu_resident_fe import fe_gpu_resident_basis_mi_enabled, _cuda_present
        from .._fe_gpu_strict import fe_gpu_strict_enabled
        _p_cols = len(cols) if cols else int(X.shape[1])
        # The GPU-resident twin
        # (_gpu_build_and_score_univariate) never consults get_unlabeled_pool(), unlike the host builder
        # (generate_univariate_basis_features) a few lines below, which fits each column's basis-preprocess
        # params on the labeled+unlabeled POOL whenever fe_semi_supervised_enable=True. Silently using the
        # GPU path in that case would freeze different (labeled-only) basis-preprocess params purely based
        # on whether GPU residency happened to engage for this fit - no error, no test catches it. Bail to
        # the host path (which DOES thread the aux pool through) whenever a non-empty pool is active, rather
        # than porting the aux-pool augmentation into the GPU kernel (cheaper, zero correctness risk).
        from .._semi_supervised_fe import get_unlabeled_pool as _get_unlabeled_pool_gate
        _aux_pool_active = bool(_get_unlabeled_pool_gate())
        if (fe_gpu_resident_basis_mi_enabled() or fe_gpu_strict_enabled(n=int(X.shape[0]), p=_p_cols)) and _cuda_present() and not _aux_pool_active:
            _g_mat, _g_names, scores = _gpu_build_and_score_univariate(X, cols, degrees, basis, y, nbins)
            if _g_mat is None:
                return X, scores
            _gpu_eng = (_g_mat, _g_names)
    except Exception:
        logger.warning("hybrid_orth_mi_fe: GPU resident basis-MI path failed; host fallback", exc_info=True)
        _gpu_eng = None
    if _gpu_eng is None:
        engineered = generate_univariate_basis_features(X, cols=cols, degrees=degrees, basis=basis, y=y)
        if engineered.empty:
            return X, pd.DataFrame(columns=["engineered_col", "source_col", "baseline_mi", "engineered_mi", "uplift"])
        raw_X = X[[c for c in (cols or X.columns) if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]]
        scores = score_features_by_mi_uplift(raw_X, engineered, y, nbins=nbins)
    # Two-gate selection:
    # 1. relative: uplift >= min_uplift (default 1.05 = require 5% MI gain vs raw source)
    # 2. absolute: engineered_mi >= max(
    #        min_abs_mi_frac * max(raw_baseline_mi),    # legacy floor
    #        mean(raw_baseline_mi) + 3 * std(raw_baseline_mi),  # noise-aware floor
    #    )
    # Layer 27 incident: on all-noise frames every raw col has
    # MI in a tight band around the noise floor and ``0.1 * max_raw`` is
    # itself in that band - so ANY engineered_mi clears the floor and the
    # top-K fills with FPs. The noise-aware ``mean + 3*std`` reference is
    # statistical: a column drawn from the same noise distribution will
    # exceed it only on extreme tail, knocking the false-positive rate
    # below 5% per slot. On real-signal frames the max raw_baseline_mi is
    # multiple std above the mean, so the legacy floor dominates and
    # selection is unchanged.
    abs_floor = hybrid_abs_mi_floor(scores, min_abs_mi_frac, _target_entropy_nats(y))
    qualified = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] >= abs_floor)]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    if _gpu_eng is None:
        # No winners: a new frame object is all the caller needs, since every later write adds a NEW column. A deep copy
        # here duplicated the whole input just to hand it back unchanged.
        X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    else:
        # GPU resident path: D2H ONLY the winning columns from the device candidate matrix.
        import cupy as cp
        _g_mat, _g_names = _gpu_eng
        _idx = {nm: i for i, nm in enumerate(_g_names)}
        if hasattr(_g_mat, "host_column"):  # a blocked build kept the scores only: the winners are re-evaluated one by one
            _cols_host = {k: _g_mat.host_column(k) for k in keep if k in _g_mat}
        else:
            _cols_host = {k: cp.asnumpy(_g_mat[:, _idx[k]]) for k in keep if k in _idx}
        X_aug = pd.concat([X, pd.DataFrame(_cols_host, index=X.index, copy=False)], axis=1) if _cols_host else X.copy(deep=False)
    return X_aug, scores

# ---------------------------------------------------------------------------
# Layer 23: recipe-emitting wrappers
# ---------------------------------------------------------------------------
#
# The vanilla ``hybrid_orth_mi_fe`` / ``hybrid_orth_mi_pair_fe`` return a
# DataFrame + scores. For MRMR.fit auto-wiring we ALSO need ``EngineeredRecipe``
# objects so that ``MRMR.transform`` can replay each appended column on test
# data deterministically (no y reference - the recipe carries only basis +
# degree per source column). The wrappers below re-derive the per-col basis
# the same way ``generate_univariate_basis_features`` did, build one recipe
# per appended column, and return them alongside the existing outputs.

def hybrid_orth_mi_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
    subsample_n: int = 0,
    subsample_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_fe` but additionally returns a list of
    ``EngineeredRecipe`` objects - one per appended univariate column -
    so that ``MRMR.transform`` can recompute each engineered column on
    test data without re-running the MI ranking.

    SUBSAMPLED DECISION. When ``subsample_n`` > 0 and the frame is
    larger, the basis-selection DECISION (MI ranking / uplift gate) is made on a
    seeded row SUBSAMPLE - the SAME pattern the pair-search FE
    (``check_prospective_fe_pairs``) uses - and the chosen engineered columns are
    then REBUILT at FULL n via the basis evaluator (the recipe loop already
    recomputes each winner's full-column values to freeze its preprocess params, so
    the OUTPUT is byte-identical to a full-data fit GIVEN the same winners). This
    removes the ~n/subsample_n redundant rows from the (CPU-heavy) orth-FE MI sweep
    and aligns it with the pair-search so both families decide on the same data.
    Default 0 = legacy full-data decision (byte-for-byte unchanged).

    Returns
    -------
    (X_augmented, scores, recipes)
    """
    from ..engineered_recipes import build_orth_univariate_recipe
    _full_n = len(X)
    _do_sub = isinstance(subsample_n, int) and 0 < subsample_n < _full_n
    if _do_sub:
        _sub_idx = np.sort(
            np.random.default_rng(int(subsample_seed)).choice(
                _full_n, size=int(subsample_n), replace=False,
            )
        )
        _X_fit = X.iloc[_sub_idx].reset_index(drop=True)
        _y_fit = np.asarray(y)[_sub_idx]
    else:
        _X_fit, _y_fit = X, y
    # DECISION on the (possibly subsampled) fit frame.
    X_aug_fit, scores = hybrid_orth_mi_fe(
        _X_fit, _y_fit, cols=cols, degrees=degrees, basis=basis,
        top_k=top_k, min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac, nbins=nbins,
    )
    appended = [c for c in X_aug_fit.columns if c not in _X_fit.columns]
    # D1: the authoritative raw-source set for un-stemming engineered names. frozenset ->
    # _source_from_engineered_name's O(1)-lookup fast path (was an O(R) scan repeated per appended name).
    _raw_src_cols = frozenset(_X_fit.columns)
    recipes = []
    # When subsampling, accumulate the FULL-n engineered columns (rebuilt from full
    # X[src] in the recipe loop below) so X_aug carries full-n output, not the
    # subsample-sized X_aug_fit.
    _full_eng_cols: dict = {}
    for name in appended:
        # Re-derive (src, degree, basis) from the appended frame: src is the
        # prefix before ``__``; basis/degree are encoded in the suffix. Cross-
        # check by also routing the source column via the same auto rule we
        # used at fit time so the recipe replays identically.
        src = _source_from_engineered_name(name, _raw_src_cols)
        # suffix = everything after the recovered ``"{src}__"`` (NOT the first ``"__"``, which
        # would mis-split a one-hot source ``"city__NY__He2"`` -> src="city", suffix="NY__He2").
        suffix = name[len(src) + 2 :] if name.startswith(src + "__") else name.split("__", 1)[1]
        # _BASIS_CODE = {"hermite":"He","legendre":"L","chebyshev":"T","laguerre":"LL"}
        # Order longest-first to avoid 'L' matching the start of 'LL'.
        code_to_basis = CODE_TO_BASIS
        chosen_basis = None
        chosen_degree = None
        for code in BASIS_NAME_CODES:
            if suffix.startswith(code):
                rest = suffix[len(code) :]
                if rest.isdigit():
                    chosen_basis = code_to_basis[code]
                    chosen_degree = int(rest)
                    break
        if chosen_basis is None or chosen_degree is None:
            log_throttle(
                logger, "univariate_basis_recipe_cannot_parse_basis_degree", logging.WARNING,
                "hybrid_orth_mi_fe_with_recipes: cannot parse basis/degree " "from column name %r; skipping recipe build.",
                name,
            )
            continue
        # BUG2 FIX: freeze the fit-time basis-preprocess params into
        # the recipe so transform() replays byte-exactly on any row-slice. ``X`` is
        # the FULL fit frame, and the fit path preprocessed via ``fit_fn(full_col)``,
        # so recomputing the params from the same full column here reproduces the
        # exact train-time axis (mean/std / lo-hi / shift). Without this, replay
        # refits the axis from the transform slice and the z-score drifts by ~1e-3,
        # which the downstream quantiser turns into a |delta|=1 bin drift on a nested
        # ``a__He2`` sub-operand (the BUG2 replay-determinism regression).
        _pp = None
        try:
            # float64 (not _crit_np_dtype()'s f32 relaxation): match the transform()-time replay axis, which
            # _orth_basis_recipes._eval_orth_basis_column casts to float64 unconditionally - see the fit-time
            # column-extraction fix above for the full rationale.
            _col_full = np.asarray(X[src].values, dtype=np.float64)  # Intentional float64: fit/replay bit-identity contract (basis axis)
            if _do_sub and not np.isfinite(_col_full).all():
                # the subsample was finite but the full column is not: the axis fit on it would be NaN, so the winner is dropped as the generator drops a non-finite column
                log_throttle(
                    logger, "univariate_basis_subsample_nonfinite_full_column", logging.WARNING,
                    "hybrid_orth_mi_fe_with_recipes: column %r is finite on the decision subsample but not on the full frame; dropping %r", src, name,
                )
                continue
            _vals_full, _pp = _evaluate_basis_column(
                _col_full, chosen_basis, int(chosen_degree), return_params=True,
            )
            # The full-column evaluation IS the full-n engineered output for this
            # winner - reuse it (the subsampled DECISION only chose basis/degree;
            # given that, the values equal a full-data fit, so the OUTPUT is exact).
            if _do_sub:
                _full_eng_cols[name] = np.asarray(_vals_full)
        except Exception as e:
            log_throttle(logger, "orth_prewarp_replay_fallback", logging.WARNING, "prewarp-replay full-data fit path failed, falling back to legacy refit-at-replay: %s", e)
            _pp = None  # best-effort: fall back to legacy refit-at-replay path
        recipes.append(build_orth_univariate_recipe(
            name=name, src_name=src,
            basis=chosen_basis, degree=chosen_degree,
            preprocess_params=_pp,
        ))
    # Build the augmented frame at FULL n. Without subsampling X_aug_fit is already
    # full-n; with subsampling, append the full-n engineered columns rebuilt above
    # (any winner whose full-column rebuild raised is dropped here AND has no recipe).
    if _do_sub:
        if _full_eng_cols:
            X_aug = pd.concat(
                [X, pd.DataFrame(_full_eng_cols, index=X.index, copy=False)], axis=1,
            )
        else:
            X_aug = X.copy(deep=False)
    else:
        X_aug = X_aug_fit
    return X_aug, scores, recipes

from ._orth_pair_cross_fe import (
    _pair_eng_col_name,
    generate_pair_cross_basis_features,
    hybrid_orth_mi_pair_fe,
    hybrid_orth_mi_pair_fe_with_recipes,
    score_pair_cross_basis_by_mi_uplift,
)
from ._orth_extra_basis_fe import (
    _ADAPTIVE_FE_RAW_USABILITY_CAP,
    _EXTRA_BASIS_KINDS,
    _FOURIER_INT_AS_CAT_MAX_CARD,
    _build_recipe_from_meta,
    _chirp_axis,
    _detect_fourier_freq_for_col,
    _detect_fourier_freqs_for_col,
    _fit_chirp_warp_for_col,
    _fit_fourier_for_col,
    _fit_spline_for_col,
    _heldout_smooth_r2,
    _is_int_as_cat_axis,
    generate_extra_basis_features,
    hybrid_orth_extra_basis_fe_with_recipes,
)
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._lazy_host_codes import length_of
if TYPE_CHECKING:
    from ..engineered_recipes import EngineeredRecipe

# ---------------------------------------------------------------------------
# Layer 56: TRI-PRODUCT cross-basis FE lives in sibling module
# ``_orthogonal_triplet_fe`` (parent module size budget). Re-exporting here
# would create a circular import (triplet sibling needs ``_evaluate_basis_column``
# / ``_mi_classif_batch`` / ``_BASIS_CODE`` from THIS module at import time).
# Callers import the four triplet entry points directly:
#
#   from mlframe.feature_selection.filters._orthogonal_triplet_fe import (
#       generate_triplet_cross_basis_features,
#       score_triplet_cross_basis_by_mi_uplift,
#       hybrid_orth_mi_triplet_fe,
#       hybrid_orth_mi_triplet_fe_with_recipes,
#   )
# ---------------------------------------------------------------------------
