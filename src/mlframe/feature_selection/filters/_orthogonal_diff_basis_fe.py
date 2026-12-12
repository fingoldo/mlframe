"""Layer 59: DIFF-BASIS FE for highly-correlated source pairs.

Why this layer
--------------

For tightly-correlated source pairs (e.g. ``price_today`` and ``price_yesterday``,
correlation 0.99) the marginal of either column is dominated by the shared
trend; what survives after subtracting the trend is the *residual* signal -
exactly what a basis expansion ``He_n(x_i - x_j)`` can lift out. Layer 21
(univariate) and Layer 27 (collinear-dedup) both DROP one of the two
collinear sources before any basis is evaluated, so the residual signal is
gone before MI ranking sees it. Pair-cross-basis (Layer 25's
``orth_pair_cross``) covers ``He_a(x_i) * He_b(x_j)`` - multiplicative
interaction, NOT the additive residual.

Layer 59 fills that gap with a dedicated diff path: for every pair (i, j)
whose absolute Pearson correlation clears ``pair_corr_threshold``, compute
``d = X[i] - X[j]``, evaluate ``basis_d(preprocess(d))`` for each requested
degree, and feed the resulting columns through the same MI uplift + MAD
floor gates as Layer 21/58.

Combinatorial budget
--------------------

Auto-pair detection uses one bulk ``np.corrcoef`` call on the dense numeric
block (mirrors :func:`_dedup_collinear_source_cols` from
``_orthogonal_univariate_fe``), so the auto-pair step is O(p^2) Python-level
but one C call. At p=200 that's 200*199/2 = ~20k pairs scanned in ~50 ms;
typically only a handful clear the 0.7 threshold. Per surviving pair we emit
``len(degrees)`` candidates and run ONE batch MI call across the whole pool.

Recipe replay
-------------

Each emitted column is backed by an ``orth_diff_basis`` recipe whose
``extra`` carries ``{basis, degree, pre_transform}``. ``src_names`` is the
ordered tuple ``(col_a, col_b)``; the diff is ALWAYS computed as
``X[col_a] - X[col_b]`` so test-time replay reads the SAME orientation as
fit time. ``pre_transform`` defaults to ``"raw"`` so legacy code paths stay
byte-identical.

NOT wired into ``MRMR.fit`` by default - opt-in via
``fe_hybrid_orth_diff_basis_enable=True``.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

from ._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS

import logging
from typing import Any, Optional

from collections.abc import Sequence

import numpy as np
from ._fe_frame_ops import fe_frame_from_columns
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES as _POLY_BASES
from ._orthogonal_shared import coerce_y_classif
from ._numba_utils_fe_kernels import _pair_diff_njit  # noqa: F401 -- re-exported for callers of this module
from ._orthogonal_univariate_fe import (
    _evaluate_basis_column,
    _mi_classif_batch,
    _BASIS_CODE,
    cached_raw_mi_baseline,
    cached_dense_finite_corr_matrix,
)
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "detect_correlated_pairs",
    "generate_diff_basis_features",
    "hybrid_orth_mi_diff_basis_fe",
    "hybrid_orth_mi_diff_basis_fe_with_recipes",
    "parse_diff_basis_col_name",
]


def _diff_col_name(col_a: str, col_b: str, basis: str, degree: int) -> str:
    """Stable engineered column name for a diff-basis column. The prefix
    ``diff_`` is used so the recipe parser can detect the kind directly
    from the name and so the name visually distinguishes diff columns
    from Layer 21 univariate ones (``{col}__He2``).
    """
    code = _BASIS_CODE.get(basis, basis)
    return f"diff_{col_a}_{col_b}__{code}{int(degree)}"


def parse_diff_basis_col_name(name: str) -> Optional[tuple[str, str, str, int]]:
    """Inverse of :func:`_diff_col_name`. Returns ``(col_a, col_b, basis,
    degree)`` or ``None`` if ``name`` is not a diff-basis column name.

    The parser handles only the canonical naming convention; recipes
    carry the authoritative metadata in ``extra`` so callers that need
    bit-exact replay should NOT depend on name parsing.
    """
    if not name.startswith("diff_") or "__" not in name:
        return None
    body, suffix = name.split("__", 1)
    # body starts with "diff_"; strip prefix.
    body = body[len("diff_") :]
    # ``body`` is ``"{col_a}_{col_b}"`` but col names may themselves contain
    # underscores. We can't unambiguously split here, so the recipe
    # ``src_names`` tuple is the canonical source - this helper is best-
    # effort and used only for diagnostics / lookup keys.
    if "_" not in body:
        return None
    code_to_basis = CODE_TO_BASIS
    for code in BASIS_NAME_CODES:
        if suffix.startswith(code):
            deg_str = suffix[len(code) :]
            if deg_str.isdigit():
                # Split body on the LAST underscore - if col names contain
                # underscores the split may be wrong; recipe metadata is the
                # authoritative source.
                col_a, col_b = body.rsplit("_", 1)
                return (col_a, col_b, code_to_basis[code], int(deg_str))
    return None


def detect_correlated_pairs(
    X: pd.DataFrame,
    cols: Optional[Sequence[str]] = None,
    *,
    corr_threshold: float = 0.7,
    max_pairs: int = 200,
) -> list[tuple[str, str, float]]:
    """Identify all (col_a, col_b) pairs whose |Pearson corr| >= threshold.

    Bulk implementation: stacks the dense numeric block once and calls
    ``np.corrcoef`` ONCE; per-pair Python overhead is then O(K) where K is
    the number of surviving pairs. Constant / all-NaN columns are silently
    excluded (no correlation defined).

    Pairs are returned sorted by absolute correlation descending and
    truncated to ``max_pairs`` so an adversarially-collinear frame can't
    explode the downstream candidate pool. The pair ordering puts the
    column with the LARGER name (lexicographically) first only when the
    correlation tie cannot be broken; primary sort is on correlation
    magnitude so the strongest residual signals are tried first.

    Parameters
    ----------
    X : DataFrame
        Source frame.
    cols : sequence of column names, optional
        Restrict the scan. None = all numeric columns.
    corr_threshold : float, default 0.7
        Minimum absolute Pearson correlation. Below this the diff is
        typically dominated by independent noise; the basis expansion
        adds rows of garbage.
    max_pairs : int, default 200
        Cap on the returned pair count to bound the downstream MI batch
        size. Sorted by |corr| descending so the strongest pairs survive.

    Returns
    -------
    list of ``(col_a, col_b, abs_corr)`` tuples, sorted by ``abs_corr``
    descending.
    """
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cols = [c for c in cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    if len(cols) < 2:
        return []
    from ._fe_usability_signal import _crit_np_dtype

    _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
    # Fit-scoped memo (cached_dense_finite_corr_matrix): a no-op passthrough outside an active
    # orth_scoring_memo_scope() (byte-for-byte the same dense-build + np.corrcoef this loop used to do
    # inline); inside a scope, shares the O(p^2*n) matrix with
    # _orthogonal_cluster_basis_fe._discover_clusters (same NaN-fill + corrcoef recipe over the same
    # column universe).
    dense_names, abs_corr = cached_dense_finite_corr_matrix(X, cols, dtype=_dt, exact_above=corr_threshold)
    if len(dense_names) < 2 or abs_corr.size == 0:
        return []
    p = len(dense_names)
    # one vectorised pass over the upper triangle (row-major, the order of the former double loop); ``< 1 - 1e-12`` guards against literal duplicates (corr = 1.0) where the diff is identically
    # zero, the basis_d(0) value is also a constant and would be dropped downstream
    iu, ju = np.triu_indices(p, 1)
    # Intentional float64: the correlation is read in double for the 1 - 1e-12 duplicate guard
    c_tri = np.asarray(abs_corr, dtype=np.float64)[
        iu, ju
    ]  # Intentional float64: the correlation threshold comparison of the former loop (float(abs_corr[i, j]))
    keep = np.isfinite(c_tri) & (c_tri >= corr_threshold) & (c_tri < 1.0 - 1e-12)
    out: list[tuple[str, str, float]] = [(dense_names[i], dense_names[j], c) for i, j, c in zip(iu[keep].tolist(), ju[keep].tolist(), c_tri[keep].tolist())]
    out.sort(key=lambda t: t[2], reverse=True)
    if len(out) > int(max_pairs):
        out = out[: int(max_pairs)]
    return out


def _diff_winners_output(index: pd.Index, winners: list, cand_values: list) -> tuple[pd.DataFrame, dict]:
    """Materialise the winning diff-basis columns and their replay meta."""
    out_cols: dict = {}
    meta: dict = {}
    for info in winners:
        name = str(info["engineered_col"])
        vals = cand_values[int(info["values_idx"])]
        out_cols[name] = vals
        meta[name] = {
            "col_a": info["col_a"],
            "col_b": info["col_b"],
            "basis": info["basis"],
            "degree": int(info["degree"]),
            "pair_corr": float(info["pair_corr"]),
            "engineered_mi": float(info["engineered_mi"]),
            "baseline_mi": float(info["baseline_mi"]),
            "uplift": float(info["uplift"]),
            "basis_params": info.get("basis_params"),
        }
    return fe_frame_from_columns(out_cols, index), meta


def _diff_survivors(
    cand_cols: list,
    cand_meta: list,
    eng_mi: np.ndarray,
    raw_mi_map: dict,
    pair_corr_map: dict,
    basis: str,
    min_abs_mi_frac: float,
    min_uplift: float,
) -> list:
    """Uplift gate (vs the BEST source baseline) plus the noise-aware absolute floor; returns the surviving candidates."""
    # ---- Step 5: uplift gate (vs BEST source baseline) + noise-aware
    # absolute floor + global top-K.
    raw_baselines = np.asarray(list(raw_mi_map.values()), dtype=_crit_np_dtype())
    max_raw_baseline = float(raw_baselines.max()) if raw_baselines.size else 0.0
    legacy_floor = float(min_abs_mi_frac) * max_raw_baseline
    n_baselines = int(raw_baselines.size)
    # Mirror Layer 21's adaptive sigma so an all-noise frame trips the MAD
    # floor while a small-p signal frame still emits winners.
    sigma_thresh = max(
        5.0,
        float(np.sqrt(2.0 * np.log(max(2.0, 2.0 * max(n_baselines, 1)))) + 1.5),
    )
    if n_baselines >= 16:
        med = float(np.median(raw_baselines))
        mad = float(np.median(np.abs(raw_baselines - med)))
        noise_floor = med + sigma_thresh * 1.4826 * mad
    else:
        noise_floor = 0.0
    abs_floor = max(legacy_floor, noise_floor)

    survivors: list[dict] = []
    for j, (col_a, col_b, deg, basis_params_d) in enumerate(cand_meta):
        emi = float(eng_mi[j])
        if not np.isfinite(emi):
            continue
        baseline_a = float(raw_mi_map.get(col_a, 0.0))
        baseline_b = float(raw_mi_map.get(col_b, 0.0))
        baseline = max(baseline_a, baseline_b)
        uplift = relative_uplift(emi, baseline)
        if uplift < float(min_uplift):
            continue
        if emi < abs_floor:
            continue
        survivors.append(
            {
                "engineered_col": cand_cols[j],
                "values_idx": j,
                "col_a": col_a,
                "col_b": col_b,
                "basis": str(basis),
                "degree": int(deg),
                "engineered_mi": emi,
                "baseline_mi": baseline,
                "uplift": float(uplift),
                "pair_corr": float(pair_corr_map.get((col_a, col_b), 0.0)),
                "basis_params": basis_params_d,
            }
        )
    return survivors


def _pair_cells_batched(diff: np.ndarray, basis: str, degrees: tuple) -> Optional[tuple[list, dict]]:
    """``(cells, params)`` of every degree of one pair from one fit and one batched evaluation, or None when a degree has no batched cell or the fit raises."""
    from ._orthogonal_diff_basis_fe_ktc import batched_cells_auto

    try:
        z, params = _POLY_BASES[basis]["fit"](diff)
        cells = batched_cells_auto(diff, z, basis, degrees)
    except Exception as exc:  # the per-degree path answers
        log_throttle(logger, "diff_basis.batched_cells_failed", logging.WARNING, "diff-basis batched cells unavailable (%r); per-degree path", exc)
        return None
    if cells is None:
        return None
    return list(cells), params


def _pair_cells_legacy(diff: np.ndarray, basis: str, degrees: tuple, col_a: str, col_b: str) -> list:
    """``[(degree, values, params)]`` of the degrees that evaluate, one fit per degree; a failing degree is logged and skipped."""
    out = []
    for d in degrees:
        try:
            # return_params=True: capture the fit-time params where the diff and the basis are both in hand, so the recipe build does not refit
            vals, basis_params_d = _evaluate_basis_column(diff, basis, int(d), return_params=True)
        except Exception as exc:
            log_throttle(
                logger,
                "diff_basis_eval_raised",
                logging.WARNING,
                "generate_diff_basis_features: basis=%r degree=%d on pair (%r, %r) raised %r; skipping cell.",
                basis,
                d,
                col_a,
                col_b,
                exc,
            )
            continue
        out.append((int(d), vals, dict(basis_params_d) if basis_params_d is not None else None))
    return out


def _pair_cells(diff: np.ndarray, basis: str, degrees: tuple, col_a: str, col_b: str) -> list:
    """``[(degree, values, params)]`` of one pair: the batched evaluation when every degree has a cell, else the per-degree path."""
    batched = _pair_cells_batched(diff, basis, degrees)
    if batched is None:
        return _pair_cells_legacy(diff, basis, degrees, col_a, col_b)
    cells, params = batched
    return [(int(d), v, dict(params) if params is not None else None) for d, v in zip(degrees, cells)]


def _enumerate_diff_cells(X: pd.DataFrame, pairs_norm: list, degrees: tuple, basis: str, _dt: type) -> tuple[list, list, list]:
    """Enumerate (pair, degree) cells; returns ``(cand_cols, cand_values, cand_meta)`` with ``cand_meta`` = ``(col_a, col_b, degree, basis_params)``."""
    from ._orthogonal_diff_basis_fe_ktc import pair_diff_auto

    cand_cols: list[str] = []
    cand_values: list[np.ndarray] = []
    cand_meta: list[tuple[str, str, int, Optional[dict]]] = []  # (col_a, col_b, degree, basis_params)

    for col_a, col_b in pairs_norm:
        x_a: np.ndarray = np.asarray(X[col_a].to_numpy(), dtype=_dt)
        x_b: np.ndarray = np.asarray(X[col_b].to_numpy(), dtype=_dt)
        diff = pair_diff_auto(x_a, x_b)
        if float(np.std(diff)) <= 1e-12:
            # Constant diff (identical sources after fill) - no signal.
            continue
        for d, vals, params in _pair_cells(diff, basis, degrees, col_a, col_b):
            if not np.isfinite(vals).all():
                continue
            if float(np.std(vals)) <= 1e-12:
                continue
            cand_cols.append(_diff_col_name(col_a, col_b, basis, d))
            cand_values.append(vals)
            cand_meta.append((col_a, col_b, d, params))
    return cand_cols, cand_values, cand_meta


def _pair_source_baselines(X: pd.DataFrame, pairs_norm: list, y_arr: np.ndarray, nbins: int) -> dict:
    """Raw MI baselines for every column touched by a pair: ``{column: MI(column; y)}``."""
    # ---- Step 2: raw baselines for every column touched by a pair.
    touched = sorted({c for pair in pairs_norm for c in pair})
    raw_mat = X[touched].to_numpy(dtype=_crit_np_dtype(), copy=False)
    # NaN-safe fill mirrors fit-side basis evaluation.
    finite = np.isfinite(raw_mat)
    if not finite.all():
        col_means = np.where(
            finite.any(axis=0),
            np.where(finite, raw_mat, 0.0).sum(axis=0) / np.maximum(finite.sum(axis=0), 1),
            0.0,
        )
        raw_mat = np.where(finite, raw_mat, col_means[None, :])
    # Fit-scoped memo: no-op passthrough outside an active orth_scoring_memo_scope() (byte-for-byte the
    # same _mi_classif_batch call on this already NaN-mean-filled matrix); inside a scope, shares
    # per-column MI with sibling opt-in layers requesting the same (content, dtype) column.
    raw_mi_map = cached_raw_mi_baseline(touched, raw_mat, y_arr, nbins=nbins)
    return raw_mi_map


@fe_timed("diff_basis")
def generate_diff_basis_features(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    pairs: Optional[Sequence[tuple[str, str]]] = None,
    cols: Optional[Sequence[str]] = None,
    basis: str = "hermite",
    degrees: Sequence[int] = (1, 2, 3),
    pair_corr_threshold: float = 0.7,
    max_pairs: int = 200,
    top_k: int = 3,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """For each (col_a, col_b) pair, emit ``basis_d(preprocess(X[a] - X[b]))``
    columns for each degree, rank by MI uplift against the BETTER of the two
    source baselines, gate by ``min_uplift`` + a noise-aware absolute floor,
    and return the global top-K winners.

    Parameters
    ----------
    X : DataFrame
        Source frame. Non-numeric columns are silently ignored.
    y : array-like (n,)
        Discrete (binary or small-cardinality int codes) target. Continuous
        targets must be binned by the caller (the MRMR wiring uses qcut).
    pairs : sequence of (col_a, col_b) tuples, optional
        Explicit pair list. When None, pairs are auto-detected via
        :func:`detect_correlated_pairs` using ``pair_corr_threshold`` and
        the optional ``cols`` filter.
    cols : sequence of column names, optional
        Restrict the auto-pair scan. Ignored when ``pairs`` is non-None.
    basis : {'hermite', 'legendre', 'chebyshev', 'laguerre'}
        Polynomial family. ``hermite`` (default) is the right choice for
        residual signals - ``He_1`` is the diff itself and ``He_2`` /
        ``He_3`` lift quadratic / cubic residuals.
    degrees : sequence of int
        Polynomial degrees per pair. Defaults to ``(1, 2, 3)``; ``He_1``
        is included because ``diff_a_b__He1`` IS the standardised diff
        (most common residual-signal case) and is far cheaper to compute
        than ``He_2``.
    pair_corr_threshold : float, default 0.7
        Forwarded to :func:`detect_correlated_pairs` when ``pairs`` is None.
    top_k : int, default 3
        Global top-K winners across all (pair, degree) cells.
    min_uplift : float, default 1.05
        Per-(pair, degree) gate: skip if engineered MI does not reach
        ``min_uplift * max(MI(col_a; y), MI(col_b; y))``. Comparing
        against the BEST source baseline is the right standard: we only
        want to keep the diff column when it beats BOTH original sources.
    min_abs_mi_frac : float, default 0.1
        Absolute MI floor as a fraction of the largest baseline MI.
        Mirrors Layer 21's two-gate noise control.
    nbins : int, default 10
        Quantile bins for MI estimation.

    Returns
    -------
    (engineered_X, meta)
        engineered_X : DataFrame of new columns (one per top-K winner)
            with names from :func:`_diff_col_name`.
        meta : dict mapping each emitted column name to a dict carrying
            ``{"col_a", "col_b", "basis", "degree", "pair_corr",
            "uplift", "engineered_mi", "baseline_mi"}`` for recipe
            replay and diagnostics.
    """
    # Value-construction dtype (feeds x_a/x_b -> diff -> the emitted engineered column, not just
    # an MI score): always float64, matching _apply_orth_diff_basis's hardcoded replay dtype - a
    # relaxed f32 cast here reproduces the fit/replay drift bug fixed in
    # _orthogonal_univariate_fe/__init__.py. Hoisted so _dt is bound on every branch.
    # Intentional float64: must match _apply_orth_diff_basis replay dtype, which is hardcoded float64
    _dt = np.float64
    if basis not in _POLY_BASES:
        raise ValueError(f"generate_diff_basis_features: unknown basis {basis!r}; " f"expected one of {sorted(_POLY_BASES.keys())}.")
    degrees = tuple(int(d) for d in degrees)
    if not degrees:
        return pd.DataFrame(index=X.index), {}
    # ---- Step 1: resolve the pair list (explicit or auto-detected).
    pair_corr_map, pairs_norm = _resolve_pairs_and_corr(pairs, X, cols, pair_corr_threshold, max_pairs, _dt)
    if not pairs_norm:
        return pd.DataFrame(index=X.index), {}

    y_arr = coerce_y_classif(y)
    raw_mi_map = _pair_source_baselines(X, pairs_norm, y_arr, nbins)

    # the cells are differenced, fitted, built and scored on the device when it applies (the winners are then replayed from their params on the host);
    # otherwise the host enumeration runs
    from ._orthogonal_diff_basis_device import DiffReplayValues, diff_basis_cells_on_device

    cand_values: Any
    on_device = diff_basis_cells_on_device(X, pairs_norm, degrees, basis, y_arr, nbins)
    if on_device is not None:
        cand_cols, cand_meta, eng_mi = on_device
        cand_values = DiffReplayValues(X, cand_meta, basis)
        if not cand_cols:
            return pd.DataFrame(index=X.index), {}
    else:
        cand_cols, cand_values, cand_meta = _enumerate_diff_cells(X, pairs_norm, degrees, basis, _dt)
        if not cand_cols:
            return pd.DataFrame(index=X.index), {}
        # ---- Step 4: ONE batch MI call across every candidate.
        cand_mat = stack_columns(cand_values).astype(_crit_np_dtype(), copy=False)
        eng_mi = _mi_classif_batch(cand_mat, y_arr, nbins=nbins)

    survivors = _diff_survivors(cand_cols, cand_meta, eng_mi, raw_mi_map, pair_corr_map, basis, min_abs_mi_frac, min_uplift)

    survivors.sort(key=lambda d: d["uplift"], reverse=True)
    winners = survivors[: int(top_k)]

    return _diff_winners_output(X.index, winners, cand_values)


def _resolve_pairs_and_corr(pairs, X, cols, pair_corr_threshold, max_pairs, _dt):
    """Step 1: the pair list (the explicit one, or the auto-detected correlated pairs) and the pair -> correlation map."""
    if pairs is None:
        detected = detect_correlated_pairs(
            X,
            cols,
            corr_threshold=pair_corr_threshold,
            max_pairs=max_pairs,
        )
        pair_corr_map = {(a, b): c for (a, b, c) in detected}
        pairs_norm = [(a, b) for (a, b, _) in detected]
    else:
        pairs_norm = []
        pair_corr_map = {}
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError(f"generate_diff_basis_features: every entry in ``pairs`` " f"must be a 2-tuple; got {pair!r}.")
            a, b = pair
            if a not in X.columns or b not in X.columns:
                log_throttle(
                    logger,
                    "diff_basis_pair_missing_column",
                    logging.WARNING,
                    "generate_diff_basis_features: pair (%r, %r) skipped; " "column missing from X.",
                    a,
                    b,
                )
                continue
            if not (pd.api.types.is_numeric_dtype(X[a]) and pd.api.types.is_numeric_dtype(X[b])):
                log_throttle(
                    logger,
                    "diff_basis_pair_non_numeric_dtype",
                    logging.WARNING,
                    "generate_diff_basis_features: pair (%r, %r) skipped; " "non-numeric dtype.",
                    a,
                    b,
                )
                continue
            pairs_norm.append((a, b))
            # Compute correlation for diagnostics; not gating an explicit pair. Reuses the
            # already-float64 `_dt` hoisted above (do not reassign it here - it's still in
            # scope for the Step 3 candidate-value loop below).
            arr_a = np.asarray(X[a].to_numpy(), dtype=_dt)
            arr_b = np.asarray(X[b].to_numpy(), dtype=_dt)
            mask = np.isfinite(arr_a) & np.isfinite(arr_b)
            if mask.sum() >= 8 and float(arr_a[mask].std()) > 1e-12 and float(arr_b[mask].std()) > 1e-12:
                pair_corr_map[(a, b)] = float(abs(np.corrcoef(arr_a[mask], arr_b[mask])[0, 1]))
            else:
                pair_corr_map[(a, b)] = 0.0
    return pair_corr_map, pairs_norm


def hybrid_orth_mi_diff_basis_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    pairs: Optional[Sequence[tuple[str, str]]] = None,
    cols: Optional[Sequence[str]] = None,
    basis: str = "hermite",
    degrees: Sequence[int] = (1, 2, 3),
    pair_corr_threshold: float = 0.7,
    max_pairs: int = 200,
    top_k: int = 3,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end diff-basis hybrid: auto-detect pairs (when ``pairs`` is
    None), evaluate basis expansions of the residual, rank by MI uplift,
    return augmented frame + tidy scores DataFrame.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with surviving top-K columns appended.
        scores : DataFrame with columns ``[engineered_col, col_a, col_b,
            basis, degree, pair_corr, baseline_mi, engineered_mi, uplift]``
            ordered by ``uplift`` descending.
    """
    engineered, meta = generate_diff_basis_features(
        X,
        y,
        pairs=pairs,
        cols=cols,
        basis=basis,
        degrees=degrees,
        pair_corr_threshold=pair_corr_threshold,
        max_pairs=max_pairs,
        top_k=top_k,
        min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        nbins=nbins,
    )
    if engineered.empty:
        scores_empty = pd.DataFrame(
            columns=[
                "engineered_col",
                "col_a",
                "col_b",
                "basis",
                "degree",
                "pair_corr",
                "baseline_mi",
                "engineered_mi",
                "uplift",
            ]
        )
        return X, scores_empty
    rows = []
    for name, info in meta.items():
        rows.append(
            {
                "engineered_col": name,
                "col_a": info["col_a"],
                "col_b": info["col_b"],
                "basis": info["basis"],
                "degree": info["degree"],
                "pair_corr": info["pair_corr"],
                "baseline_mi": info["baseline_mi"],
                "engineered_mi": info["engineered_mi"],
                "uplift": info["uplift"],
                "basis_params": info.get("basis_params"),
            }
        )
    scores = pd.DataFrame(rows)
    if not scores.empty:
        scores = scores.sort_values("uplift", ascending=False).reset_index(drop=True)
    keep = list(engineered.columns)
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores


def hybrid_orth_mi_diff_basis_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    pairs: Optional[Sequence[tuple[str, str]]] = None,
    cols: Optional[Sequence[str]] = None,
    basis: str = "hermite",
    degrees: Sequence[int] = (1, 2, 3),
    pair_corr_threshold: float = 0.7,
    max_pairs: int = 200,
    top_k: int = 3,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_diff_basis_fe` but additionally returns
    a list of ``EngineeredRecipe`` objects (kind ``"orth_diff_basis"``) so
    ``MRMR.transform`` can replay each appended column on test data without
    re-running the MI scan.

    Returns
    -------
    (X_augmented, scores, recipes)
    """
    from .engineered_recipes import build_orth_diff_basis_recipe

    X_aug, scores = hybrid_orth_mi_diff_basis_fe(
        X,
        y,
        pairs=pairs,
        cols=cols,
        basis=basis,
        degrees=degrees,
        pair_corr_threshold=pair_corr_threshold,
        max_pairs=max_pairs,
        top_k=top_k,
        min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        nbins=nbins,
    )
    appended = [c for c in X_aug.columns if c not in X.columns]
    if not appended:
        return X_aug, scores, []
    from ._fe_frame_ops import rows_by_engineered_col

    name_to_row = rows_by_engineered_col(scores, appended)
    recipes = []
    for name in appended:
        row = name_to_row.get(name)
        if row is None:
            log_throttle(
                logger,
                "diff_basis_recipe_appended_col_missing_from_scores",
                logging.WARNING,
                "hybrid_orth_mi_diff_basis_fe_with_recipes: appended column " "%r missing from scores; skipping recipe.",
                name,
            )
            continue
        _ca, _cb = str(row["col_a"]), str(row["col_b"])
        _basis_d, _degree_d = str(row["basis"]), int(row["degree"])
        # REPLAY-FIDELITY FIX: freeze the diff's fit-time basis-preprocess params so
        # transform() replays the axis byte-exactly (no slice-vs-full refit drift).
        # generate_diff_basis_features's candidate-enumeration loop now calls
        # _evaluate_basis_column(..., return_params=True) itself and threads the result through
        # meta/scores - reuse it here instead of rebuilding ``x_a - x_b`` and re-evaluating the basis
        # a second time. Fall back to the old rebuild-and-refit path only if a row predates that field
        # (defensive; e.g. a legacy caller-supplied ``scores`` frame).
        _pp_d = row.get("basis_params") if hasattr(row, "get") else None
        if _pp_d is None:
            try:
                # Value-construction (recovers the basis preprocess params for legacy recipes
                # predating `return_params=True`): always float64, matching the fresh-path's own
                # dtype and _apply_orth_diff_basis's hardcoded replay dtype.
                _va = np.asarray(X[_ca], dtype=np.float64)  # Intentional float64: the diff axis must match the float64 fit-time axis
                _vb = np.asarray(X[_cb], dtype=np.float64)  # Intentional float64: the diff axis must match the float64 fit-time axis
                _fa = np.isfinite(_va)
                if not _fa.all():
                    _va = np.where(_fa, _va, float(np.nanmean(_va[_fa])) if _fa.any() else 0.0)
                _fb = np.isfinite(_vb)
                if not _fb.all():
                    _vb = np.where(_fb, _vb, float(np.nanmean(_vb[_fb])) if _fb.any() else 0.0)
                _, _pp_d = _evaluate_basis_column(_va - _vb, _basis_d, _degree_d, return_params=True)
            except Exception as e:
                log_throttle(
                    logger,
                    "diff_basis_freeze_params_failed",
                    logging.WARNING,
                    "hybrid_orth_mi_diff_basis_fe_with_recipes: could not freeze preprocess params for %r (%r); replay refits the axis.",
                    name,
                    e,
                )
        recipes.append(
            build_orth_diff_basis_recipe(
                name=name,
                col_a=_ca,
                col_b=_cb,
                basis=_basis_d,
                degree=_degree_d,
                preprocess_params=_pp_d,
            )
        )
    return X_aug, scores, recipes


def _apply_orth_diff_basis(recipe, X) -> np.ndarray:
    """Replay a diff-basis column. Lazy-imported by the recipes dispatcher
    so the recipes module stays under its size budget.

    Stateless given (col_a, col_b, basis, degree, pre_transform); no y
    reference is captured at fit time. The diff is ALWAYS ``X[col_a] -
    X[col_b]`` so train/test orientation parity holds.
    """
    from mlframe.feature_selection.filters.engineered_recipes.shared import extract_column as _extract_column, eval_orth_basis_column as _eval_orth_basis_column

    if len(recipe.src_names) != 2:
        raise ValueError(f"orth_diff_basis recipe '{recipe.name}' must have exactly 2 " f"src_names; got {len(recipe.src_names)}")
    for key in ("basis", "degree"):
        if key not in recipe.extra:
            raise KeyError(f"orth_diff_basis recipe '{recipe.name}' missing '{key}' " f"in extra. Re-fit MRMR to regenerate.")
    col_a, col_b = recipe.src_names
    basis = str(recipe.extra["basis"])
    degree = int(recipe.extra["degree"])
    pre_transform = str(recipe.extra.get("pre_transform", "raw"))
    vals_a = np.asarray(_extract_column(X, col_a), dtype=np.float64)  # Intentional float64: replay must match the float64 fit-time diff axis
    vals_b = np.asarray(_extract_column(X, col_b), dtype=np.float64)  # Intentional float64: replay must match the float64 fit-time diff axis
    # NaN-safe mean-fill mirrors the fit-time pipeline so train/test parity
    # holds row-by-row even when the test frame has different NaN positions.
    finite_a = np.isfinite(vals_a)
    if not finite_a.all():
        fill_a = float(np.nanmean(vals_a[finite_a])) if finite_a.any() else 0.0
        vals_a = np.where(finite_a, vals_a, fill_a)
    finite_b = np.isfinite(vals_b)
    if not finite_b.all():
        fill_b = float(np.nanmean(vals_b[finite_b])) if finite_b.any() else 0.0
        vals_b = np.where(finite_b, vals_b, fill_b)
    diff = vals_a - vals_b
    # REPLAY-FIDELITY FIX: frozen fit-time basis-preprocess params (mirrors the pair/
    # triplet/quad fix); without them _eval_orth_basis_column refits the z-score/min-max of the diff
    # from apply-time rows -> slice-replay corruption. None (legacy pickles) -> refit path, byte-identical.
    pp = recipe.extra.get("preprocess_params")
    return _eval_orth_basis_column(diff, basis, degree, pre_transform=pre_transform, preprocess_params=pp)
