"""Layer 57: ADAPTIVE PER-COLUMN DEGREE selection for the orthogonal-polynomial univariate FE path.

Why this layer
--------------

The Layer 21 ``generate_univariate_basis_features`` emits EVERY degree in ``degrees`` for EVERY source column. With ``degrees=(1..6)`` and p=200 sources that is
1200 candidate columns dumped into the MI-uplift ranker.

In practice each source column has at most ONE optimal polynomial degree (He_2 for a squared detector, He_4 for a quartic step, etc.); the OTHER five degrees
are nuisance candidates that pollute the candidate pool and inflate the multiple-testing burden of the noise-aware abs floor in
:func:`hybrid_orth_mi_fe`.

Layer 57 picks the best degree PER source column up-front: compute MI for each (col, degree) cell, retain only the argmax degree per column, and SKIP the column
entirely if even the best degree does not beat the raw baseline by ``min_uplift``. Output:

* fewer candidate columns (1 per surviving source vs degree_count per col),
* the SAME ``orth_univariate`` recipe kind - replay is unchanged, only the (basis, degree) value is the per-column argmax instead of a fixed
  sweep,
* a much smaller multiple-testing footprint at the abs-floor stage.

Recipe replay
-------------

Each appended column is backed by the existing ``build_orth_univariate_recipe(basis=<chosen>, degree=<chosen>)``. No new recipe kind. ``MRMR.transform`` replays
the column deterministically from X alone, no y reference.
"""

from __future__ import annotations


import logging
from collections.abc import Iterator
from typing import Any, Optional
from collections.abc import Sequence

import numpy as np
from mlframe._finite import all_finite
from ._fe_frame_ops import fe_frame_from_columns
import pandas as pd

from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES as _POLY_BASES
from ._orthogonal_shared import coerce_y_classif, fit_axis_column as _fit_axis_column
from ._orthogonal_univariate_fe import (
    _evaluate_basis_column,
    _mi_classif_batch,
    _BASIS_CODE,
    _dedup_collinear_source_cols,
    basis_route_by_signal,
    cached_raw_mi_baseline,
)
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

# Below this baseline MI a source is treated as carrying no signal, so the uplift ratio is suppressed (it would otherwise explode) and an absolute MI floor is
# required instead - the same guard JMIM applies (Layer 21/65+).
_BASELINE_EPS = 1e-6
_ABS_MI_FLOOR = 1e-3
_SIGNIFICANCE_ALPHA = 0.05
"""Family-wise level of the significance gate: a source's best degree must have an MI whose G-test p-value, Bonferroni-corrected over every (source, degree) scanned, is below it."""


def _significant_sources(meta: dict, n_rows: int, nbins: int, n_classes: int, n_tests: int) -> dict:
    """The entries of ``meta`` whose best-degree MI is significant: ``chi2.sf(2 n MI, (nbins - 1)(classes - 1))`` times ``n_tests`` below ``_SIGNIFICANCE_ALPHA``.

    The uplift gate alone compares the best of several degrees with one raw MI, both noise on an uninformative source: the maximum clears 1.05 times the raw value on most
    noise sources (7502 of 10000 at 100000 x 10000, about 360 of 1000 at 100000 x 1000), and each became an appended column. The G-test bounds the chance that any noise
    source's best degree passes; a real dependence at the decision rows clears it by orders of magnitude."""
    from ._analytic_mi_null import analytic_mi_null_batch

    names = list(meta)
    if not names:
        return meta
    emi = np.asarray([meta[nm]["engineered_mi"] for nm in names], dtype=np.float64)  # Intentional float64: the MI values the G statistic scales by the row count
    _, p = analytic_mi_null_batch(emi, int(n_rows), np.full(len(names), int(nbins)), int(n_classes))
    return {nm: meta[nm] for nm, pv in zip(names, p.tolist()) if pv * max(1, int(n_tests)) < _SIGNIFICANCE_ALPHA}

__all__ = [
    "generate_adaptive_degree_basis_features",
    "hybrid_orth_mi_adaptive_degree_fe",
    "hybrid_orth_mi_adaptive_degree_fe_with_recipes",
]


def _gate_best_degree_per_source(
    cand_to_source: list, cand_cols: list, cand_values: list, eng_mi: np.ndarray, raw_mi_map: dict, min_uplift: float, *, build_values: bool = True
) -> tuple[dict, dict]:
    """Pick the MI-argmax degree per source and apply the uplift / absolute-floor gate; returns ``(out_cols, meta)``.

    ``build_values=False`` leaves the value of every surviving column ``None``: a caller that rebuilds the emitted values itself (on the double precision axis a recipe freezes) does not pay for a host build of each winner that it then discards.
    """
    # ---- Step 4: per-source argmax + uplift gate Group candidates by source, pick the MI argmax per source, then gate by ``engineered_mi / baseline_mi >=
    # min_uplift``.
    best_per_source: dict[str, dict] = {}
    for j, (src, deg, chosen_basis) in enumerate(cand_to_source):
        emi = float(eng_mi[j])
        if not np.isfinite(emi):
            continue
        cur = best_per_source.get(src)
        if cur is None or emi > cur["engineered_mi"]:
            best_per_source[src] = {
                "src": src,
                "basis": chosen_basis,
                "degree": deg,
                "engineered_mi": emi,
                "engineered_col": cand_cols[j],
                "values_idx": j,
            }

    out_cols: dict = {}
    meta: dict = {}
    min_uplift_f = float(min_uplift)
    for src, info in best_per_source.items():
        baseline = float(raw_mi_map.get(src, 0.0))
        emi = float(info["engineered_mi"])
        # Near-zero baseline makes the uplift ratio explode (a tiny noise baseline divides a tiny emi into a huge ratio that passes the gate despite no real signal).
        # Mirror the JMIM guard: when the baseline is below eps, suppress the ratio and require an absolute MI floor instead.
        if baseline < _BASELINE_EPS:
            uplift = 0.0
            if emi < _ABS_MI_FLOOR:
                continue
        else:
            uplift = emi / baseline
            if uplift < min_uplift_f:
                continue
        name = str(info["engineered_col"])
        vals = cand_values[int(info["values_idx"])] if build_values else None
        out_cols[name] = vals
        meta[name] = {
            "src": src,
            "basis": str(info["basis"]),
            "degree": int(info["degree"]),
            "uplift": float(uplift),
            "engineered_mi": emi,
            "baseline_mi": baseline,
        }
    return out_cols, meta


def _iter_degree_cells(
    X: pd.DataFrame, cols: list, y_arr: np.ndarray, degree_range: tuple, basis: str, _dt: type
) -> "Iterator[tuple[str, np.ndarray, tuple[str, int, str]]]":
    """Yield ``(name, values, (src, degree, basis))`` of every usable (column, degree) cell in the host order (unusable cells are skipped)."""
    # ---- Step 2: build the (col, degree) candidate matrix in one shot Generate every basis_d(c) value column, route per-col basis once. Naming carries the SOURCE
    # plus a degree marker so we can recover the argmax per source after the batch MI call.
    code = _BASIS_CODE
    for col in cols:
        x: np.ndarray = np.asarray(X[col].to_numpy(), dtype=_dt)  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
        finite_mask = np.isfinite(x)
        if not finite_mask.all():
            fill = float(np.nanmean(x[finite_mask])) if finite_mask.any() else 0.0
            x = np.where(finite_mask, x, fill)
        # signal-adaptive routing (route by which basis best linearises
        # y, max best-degree |corr|) - mirrors the default Layer-21/58 routers;
        # beats moment routing on heavy-tailed/skewed x (bench: OOS-linear 0.92 vs 0.77). Falls back to moment routing without a usable y.
        chosen_basis = basis_route_by_signal(x, y_arr, degrees=degree_range) if basis == "auto" else basis
        if chosen_basis not in _POLY_BASES:
            log_throttle(
                logger,
                "adaptive_degree_unknown_basis",
                logging.WARNING,
                "generate_adaptive_degree_basis_features: unknown basis %r " "for col %r; skipping",
                chosen_basis,
                col,
            )
            continue
        for d in degree_range:
            try:
                vals = _evaluate_basis_column(x, chosen_basis, int(d))
            except Exception as exc:
                log_throttle(
                    logger,
                    "adaptive_degree_eval_raised",
                    logging.WARNING,
                    "generate_adaptive_degree_basis_features: basis=%r " "degree=%d on col=%r raised %r; skipping",
                    chosen_basis,
                    d,
                    col,
                    exc,
                )
                continue
            # Reject constant / non-finite candidates outright - they carry zero MI and pollute downstream argmax tie-breaks.
            if not all_finite(vals):
                continue
            if float(np.std(vals)) <= 1e-12:
                continue
            yield f"{col}__{code.get(chosen_basis, chosen_basis)}{int(d)}", vals, (col, int(d), chosen_basis)


def _build_degree_candidates(X: pd.DataFrame, cols: list, y_arr: np.ndarray, degree_range: tuple, basis: str, _dt: type) -> tuple[list, list, list]:
    """Evaluate every (column, degree) cell; returns ``(cand_cols, cand_values, cand_to_source)`` where ``cand_to_source`` holds ``(src, degree, basis)``."""
    cand_cols: list[str] = []
    cand_values: list[np.ndarray] = []
    cand_to_source: list[tuple[str, int, str]] = []  # (src, degree, basis)
    for name, vals, cell in _iter_degree_cells(X, cols, y_arr, degree_range, basis, _dt):
        cand_cols.append(name)
        cand_values.append(vals)
        cand_to_source.append(cell)
    return cand_cols, cand_values, cand_to_source


def _build_degree_candidate_matrix(
    X: pd.DataFrame, cols: list, y_arr: np.ndarray, degree_range: tuple, basis: str, _dt: type
) -> "tuple[list, np.ndarray, list]":
    """The lean twin of :func:`_build_degree_candidates` + ``stack_columns(...).astype(criterion dtype)``: ``(cand_cols, cand_mat, cand_to_source)`` with ``cand_mat`` the ``(n, k)`` criterion-dtype matrix.

    The list of double vectors, their double stack and the cast copy were about 20 bytes a cell (1.4 GB retained by this family at 500000 x 1000); here each source column's cells go to a criterion-dtype
    block as they are built and the blocks are written into the matrix tile by tile, so the cost is the matrix plus one block."""
    from ._fe_usability_signal import _crit_np_dtype
    from ._numba_utils import rows_to_columns_into

    crit = _crit_np_dtype()
    n = len(X)
    cand_cols: list[str] = []
    cand_to_source: list[tuple[str, int, str]] = []
    blocks: list[np.ndarray] = []
    cur_src: "str | None" = None
    cur_rows: list[np.ndarray] = []

    def _flush() -> None:
        """Move the pending source's cells into one criterion-dtype block."""
        if cur_rows:
            blk = np.empty((len(cur_rows), n), dtype=crit)
            for i, v in enumerate(cur_rows):
                blk[i] = v
            blocks.append(blk)
            cur_rows.clear()

    for name, vals, cell in _iter_degree_cells(X, cols, y_arr, degree_range, basis, _dt):
        if cell[0] != cur_src:
            _flush()
            cur_src = cell[0]
        cur_rows.append(vals)
        cand_cols.append(name)
        cand_to_source.append(cell)
        if len(cur_rows) >= 64:
            _flush()
    _flush()
    cand_mat = np.empty((n, len(cand_cols)), dtype=crit)
    at = 0
    for i, blk in enumerate(blocks):
        rows_to_columns_into(blk, cand_mat, at)
        at += blk.shape[0]
        blocks[i] = blk[:0]  # release the block as soon as it is written
    return cand_cols, cand_mat, cand_to_source


@fe_timed("adaptive_degree_basis")
def generate_adaptive_degree_basis_features(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degree_range: Sequence[int] = (1, 2, 3, 4, 5, 6),
    basis: str = "auto",
    min_uplift: float = 1.05,
    nbins: int = 10,
    dedup_collinear_sources: bool = True,
    dedup_corr_threshold: float = 0.999,
) -> tuple[pd.DataFrame, dict]:
    """For each source column, evaluate every degree in ``degree_range``, keep ONLY the single best-MI degree (if it beats raw by ``min_uplift``), and emit one column
    per surviving source.

    Parameters
    ----------
    X : DataFrame
        Source frame. Non-numeric columns are silently skipped.
    y : array-like (n,)
        Target. Must be discrete (binary or small-cardinality int codes); the caller is responsible for binning continuous targets if needed.
    cols : sequence of column names, optional
        Columns to scan. None = all numeric columns of X.
    degree_range : sequence of int
        Polynomial degrees to consider for each column. The ``MI(basis_d(c); y)`` argmax over this sequence is the per-column chosen degree.
    basis : {'auto', 'hermite', 'legendre', 'chebyshev', 'laguerre'}
        ``auto`` routes per column via ``basis_route_by_moments``; an explicit string pins one basis for every column.
    min_uplift : float
        Skip a source entirely if its best-degree ``MI(basis_d(c); y)`` does not reach ``min_uplift * MI(c; y)``. Defaults to 1.05 (5% gain over raw baseline) -
        conservative; the column adds noise to the candidate pool otherwise. A surviving source must also pass the significance gate of :func:`_significant_sources`
        (its best-degree MI against the independence null, Bonferroni over every source and degree scanned).
    nbins : int
        Quantile bins for MI estimation. Forwarded to ``_mi_classif_batch``.
    dedup_collinear_sources : bool, default True
        Drop near-duplicate source columns BEFORE per-column scanning (mirrors :func:`generate_univariate_basis_features`).

    Returns
    -------
    (engineered_X, meta)
        engineered_X : DataFrame of new columns, one per surviving source,
            named ``"{col}__{basis_code}{chosen_degree}"`` so the existing
            recipe parser recovers (basis, degree) from the name.
        meta : dict mapping each emitted column name to a dict carrying
            ``{"src": str, "basis": str, "degree": int, "uplift": float,
            "engineered_mi": float, "baseline_mi": float}`` for recipe
            replay and diagnostics. Source columns that did NOT clear the
            uplift gate are absent from both outputs.
    """
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cols = [c for c in cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    if dedup_collinear_sources:
        cols = _dedup_collinear_source_cols(
            X,
            list(cols),
            corr_threshold=dedup_corr_threshold,
        )
    degree_range = tuple(int(d) for d in degree_range)
    if not cols or not degree_range:
        return pd.DataFrame(index=X.index), {}

    y_arr = coerce_y_classif(np.asarray(y))

    # ---- Step 1: raw baselines for the chosen sources (one batch MI call)
    raw_X = X[cols]
    from ._fe_usability_signal import _crit_np_dtype

    _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
    # Fit-scoped memo: no-op passthrough outside an active orth_scoring_memo_scope() (byte-for-byte the same _mi_classif_batch call); inside a scope, shares this raw
    # MI(x; y) batch with sibling opt-in layers (total-correlation / routing / cluster-basis / diff-basis / adaptive-arity).
    raw_mi_map = cached_raw_mi_baseline(cols, raw_X.to_numpy(dtype=_dt), y_arr, nbins=nbins)

    # The cells are built and scored on the device when it applies (only the winners are rebuilt on the host); otherwise the host enumeration runs.
    from ._orthogonal_adaptive_degree_device import LazyAdaptiveValues, adaptive_degree_cells_on_device

    cand_values: Any  # the host path builds a list of vectors, the device path a lazy sequence that rebuilds the winners
    on_device = adaptive_degree_cells_on_device(X, cols, y_arr, degree_range, basis, nbins)
    if on_device is not None:
        cand_cols, cand_to_source, eng_mi = on_device
        cand_values = LazyAdaptiveValues(X, cand_to_source, _dt)
        if not cand_cols:
            return pd.DataFrame(index=X.index), {}
    else:
        cand_cols, cand_mat, cand_to_source = _build_degree_candidate_matrix(X, cols, y_arr, degree_range, basis, _dt)
        if not cand_cols:
            return pd.DataFrame(index=X.index), {}
        cand_values = LazyAdaptiveValues(X, cand_to_source, _dt)  # the winners are rebuilt on the host when asked for, as on the device path

        # ---- Step 3: ONE batch MI call across all (col, degree) candidates
        eng_mi = _mi_classif_batch(cand_mat, y_arr, nbins=nbins)
        del cand_mat

    out_cols, meta = _gate_best_degree_per_source(
        cand_to_source, cand_cols, cand_values, eng_mi, raw_mi_map, min_uplift, build_values=False
    )  # the loop below builds every emitted value
    meta = _significant_sources(meta, len(y_arr), int(nbins), int(np.unique(y_arr).size), len(cols) * len(degree_range))
    out_cols = {nm: out_cols[nm] for nm in meta}

    # host build of one emitted column on the float64 axis the recipe freezes (the bases the device emission does not cover, and every column without a device)
    def _build(name):
        """``(values, preprocess params)`` of one emitted column; the params come back with the values, so the recipe builder freezes them without evaluating the column a second time."""
        info = meta[name]
        _x = _fit_axis_column(X, info["src"])
        try:
            return _evaluate_basis_column(_x, info["basis"], info["degree"], return_params=True)
        except Exception as exc:  # the column is still emitted; its recipe refits the axis at replay, as when the recipe builder's own freeze fails
            log_throttle(
                logger,
                "orthogonal_adaptive_degree_fe.hot_loop_warning",
                logging.WARNING,
                "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r",
                exc,
            )
            return _evaluate_basis_column(_x, info["basis"], info["degree"]), None

    from ._edge_pool import map_on_edge_pool

    # every column reads only its own source, so the columns are built side by side (361 columns of 100000 rows: 1.46 s one by one, 0.67 s on the pool, the same values)
    names = list(meta)
    # the orthogonal-polynomial columns are built on the device when it applies (params fitted there in one batch, values in the criterion dtype);
    # the other bases go to the pool
    from ._orthogonal_adaptive_degree_device import adaptive_degree_emit_on_device

    built = adaptive_degree_emit_on_device(X, [(nm, meta[nm]["src"], meta[nm]["basis"], int(meta[nm]["degree"])) for nm in names]) or {}
    rest = [nm for nm in names if nm not in built]
    built.update(zip(rest, map_on_edge_pool(_build, rest)))
    for name in names:
        vals, pp = built[name]
        out_cols[name] = vals
        meta[name]["preprocess_params"] = pp
    return fe_frame_from_columns(out_cols, X.index), meta


def hybrid_orth_mi_adaptive_degree_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degree_range: Sequence[int] = (1, 2, 3, 4, 5, 6),
    basis: str = "auto",
    min_uplift: float = 1.05,
    nbins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adaptive-degree hybrid: pick the best degree per source column, drop sources whose best degree fails the ``min_uplift`` gate, return the augmented frame plus a
    tidy scores DataFrame.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with surviving per-column best-degree columns
            appended in source-column iteration order. Index preserved.
        scores : DataFrame with columns
            ``[engineered_col, source_col, basis, degree, baseline_mi,
            engineered_mi, uplift]`` - one row per surviving source,
            ordered by ``uplift`` descending.
    """
    engineered, meta = generate_adaptive_degree_basis_features(
        X,
        y,
        cols=cols,
        degree_range=degree_range,
        basis=basis,
        min_uplift=min_uplift,
        nbins=nbins,
    )
    if engineered.empty:
        scores_empty = pd.DataFrame(
            columns=[
                "engineered_col",
                "source_col",
                "basis",
                "degree",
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
                "source_col": info["src"],
                "basis": info["basis"],
                "degree": info["degree"],
                "baseline_mi": info["baseline_mi"],
                "engineered_mi": info["engineered_mi"],
                "uplift": info["uplift"],
            }
        )
    scores = pd.DataFrame(rows)
    if not scores.empty:
        scores = scores.sort_values("uplift", ascending=False).reset_index(drop=True)
    # the fit-time basis-preprocess params of each emitted column, for the recipe builder (not a column: the scores frame keeps its documented shape)
    scores.attrs["preprocess_params"] = {name: info.get("preprocess_params") for name, info in meta.items()}
    keep = list(engineered.columns)
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores


def hybrid_orth_mi_adaptive_degree_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degree_range: Sequence[int] = (1, 2, 3, 4, 5, 6),
    basis: str = "auto",
    min_uplift: float = 1.05,
    nbins: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_adaptive_degree_fe` but additionally returns a list of ``EngineeredRecipe`` objects (kind ``orth_univariate``) - one per appended
    column - so ``MRMR.transform`` can replay each engineered column on test data without re-running the per-column MI scan.

    Returns
    -------
    (X_augmented, scores, recipes)
    """
    from .engineered_recipes import build_orth_univariate_recipe

    X_aug, scores = hybrid_orth_mi_adaptive_degree_fe(
        X,
        y,
        cols=cols,
        degree_range=degree_range,
        basis=basis,
        min_uplift=min_uplift,
        nbins=nbins,
    )
    appended = [c for c in X_aug.columns if c not in X.columns]
    if not appended:
        return X_aug, scores, []
    # The scores DataFrame already carries (basis, degree) per column; build one recipe per appended column from the scores rows.
    from ._fe_frame_ops import rows_by_engineered_col

    name_to_row = rows_by_engineered_col(scores, appended)
    recipes = []
    for name in appended:
        row = name_to_row.get(name)
        if row is None:
            log_throttle(
                logger,
                "adaptive_degree_recipe_appended_col_missing",
                logging.WARNING,
                "hybrid_orth_mi_adaptive_degree_fe_with_recipes: appended " "column %r missing from scores; skipping recipe.",
                name,
            )
            continue
        # freeze the fit-time basis-preprocess params (mirrors the canonical Layer-21 hybrid_orth_mi_fe_with_recipes fix); recomputing on the FULL fit-time source column
        # is safe/exact - it reproduces, not refits, the fit-time params.
        _pp = scores.attrs.get("preprocess_params", {}).get(name)  # frozen when the column was built
        try:
            if _pp is None:
                _col_full = _fit_axis_column(X, str(row["source_col"]))
                _, _pp = _evaluate_basis_column(_col_full, str(row["basis"]), int(row["degree"]), return_params=True)
        except Exception as exc:
            # Was a bare except with zero logging, silently reverting this column to the pre-B-17 refit-at-replay behaviour on any exception (including a genuine programming
            # bug), with no diagnostic trace.
            log_throttle(
                logger,
                "orthogonal_adaptive_degree_fe.hot_loop_warning",
                logging.WARNING,
                "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r",
                exc,
            )
            _pp = None
        recipes.append(
            build_orth_univariate_recipe(
                name=name,
                src_name=str(row["source_col"]),
                basis=str(row["basis"]),
                preprocess_params=_pp,
                degree=int(row["degree"]),
            )
        )
    return X_aug, scores, recipes
