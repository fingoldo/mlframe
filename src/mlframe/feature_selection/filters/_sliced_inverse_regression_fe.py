"""Sliced Inverse Regression (SIR) oblique-direction projection feature (mrmr_audit_2026-07-20
fe_expansion.md "Sliced Inverse Regression (SIR) oblique-direction projection feature").

Li (1991, "Sliced Inverse Regression for Dimension Reduction"): slice ``y`` into ``H`` bins,
compute the per-slice mean of ``X``, form the between-slice-mean covariance matrix
``M = Cov(E[X | slice])``, then solve the generalized eigenproblem ``Sigma^{-1} M v = lambda v``
(``Sigma`` = overall covariance of ``X``); the top eigenvector(s) ``v`` give the LINEAR COMBINATION direction(s) ``w.x`` along which ``y`` varies most - an
effective dimension-reduction direction, not restricted to any 2 or 3 named columns.

Why this catches a shape the catalog misses: ``y = 1{0.6*x1 + 0.5*x2 + 0.4*x3 + 0.3*x4 + 0.4*x5 > c}`` - a genuinely OBLIQUE (rotated) threshold spread thinly
across 5 correlated columns, where EVERY individual weight is too small for that column's marginal MI to clear the screening floor, and no
pairwise/triplet/quadruplet product of any 2-4 of the 5 columns reconstructs the linear combination (axis-aligned bases multiplied together cannot represent a
rotated hyperplane economically). SIR recovers the direction ``w = (0.6, 0.5, 0.4, 0.3, 0.4)`` directly as a single new feature ``w.x``, after which the
existing argmax/gate/threshold machinery (or a plain MI screen) picks it up trivially.
"""

from __future__ import annotations

from mlframe.feature_selection.filters._fast_host_ops import stack_columns

from typing import TYPE_CHECKING, Callable, Optional
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.linalg
from numba import get_num_threads

from ._fast_host_ops import dense_relabel
from ._mi_greedy_cmi_fe import _quantile_bin
import logging
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

__all__ = [
    "sir_direction_features",
    "engineered_name_sir_direction",
    "generate_sir_direction_features",
    "apply_sir_direction",
    "build_sir_direction_recipe",
    "hybrid_sir_direction_fe",
]


_NJIT_MAX_COLUMNS = 32  # widest matrix the njit moment passes serve (1M x 8: 105 ms against 244 ms); at 64 columns the two tie, BLAS wins beyond


def _dot_columns(Xc: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``Xc @ v`` for one direction ``v``, summed column by column in a fixed order: a BLAS matrix-vector product blocks its sums by the shape of the call, so the same row came out one ulp apart
    in a slice and in the whole frame, and the replay of a recipe on part of the rows was not the replay on all of them."""
    out = Xc[:, 0] * v[0]
    for j in range(1, Xc.shape[1]):
        out = out + Xc[:, j] * v[j]
    return np.asarray(out)


def _project(Xc: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``(n, k)`` projections of the centred columns on the columns of ``v``, one matrix-vector product per direction: the single-direction recipe replay is the same product, so fit and replay agree to the bit."""
    cols = [_dot_columns(Xc, np.ascontiguousarray(v[:, i])) for i in range(v.shape[1])]
    return stack_columns(cols) if cols else np.empty((Xc.shape[0], 0), dtype=Xc.dtype)


def _sir_moments_njit_form(X64: np.ndarray, slice_labels: np.ndarray, n_slices: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(x_mean, Sigma, M)`` of the double-precision columns ``X64`` by the parallel njit moment passes; ``slice_labels`` are the dense slice ids ``0 .. n_slices - 1``."""
    from ._numba_utils_fe_kernels import sir_moments_njit

    return sir_moments_njit(np.ascontiguousarray(X64), np.ascontiguousarray(slice_labels, dtype=np.int64), int(n_slices), 4 * get_num_threads())  # type: ignore[no-any-return]


def _sir_moments_blas_form(X64: np.ndarray, slice_labels: np.ndarray, n_slices: int) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """``(x_mean, Sigma, M)`` of the double-precision columns ``X64`` by BLAS products and one mean per slice."""
    n, p = X64.shape
    x_mean = X64.mean(axis=0)
    Xc = X64 - x_mean
    Sigma = (Xc.T @ Xc) / n
    # Between-slice-mean covariance M = sum_h (n_h/n) * (mean_h - x_mean) @ (mean_h - x_mean)^T.
    M = np.zeros((p, p), dtype=np.float64)  # Intentional float64: see above
    for s in range(int(n_slices)):
        mask = slice_labels == s
        n_h = int(mask.sum())
        if n_h < 1:
            continue
        slice_mean_dev = X64[mask].mean(axis=0) - x_mean
        M += (n_h / n) * np.outer(slice_mean_dev, slice_mean_dev)
    return x_mean, Sigma, M


def _sir_fit(X: np.ndarray, y: np.ndarray, n_slices: int, n_directions: int, caller: str) -> "Optional[tuple[np.ndarray, np.ndarray]]":
    """Frozen ``(x_mean, directions)`` of the top SIR eigendirections of ``X`` (``(n, p)``, finite) against ``y``, in the criterion dtype; ``None`` for degenerate input.

    The covariance, the between-slice covariance and the generalized eigenproblem are formed in double precision: a float32 ``Sigma`` of correlated columns cannot carry the
    ``1e-8`` trace-scaled ridge (below float32 resolution), so the solve ran on a matrix that was neither regularised nor accurate."""
    n, p = X.shape
    slice_ids = _quantile_bin(y, nbins=n_slices)
    uniq_slices, slice_labels = dense_relabel(slice_ids)
    if uniq_slices.size < 2:
        return None
    X64 = np.asarray(X, dtype=np.float64)  # Intentional float64: the generalized eigenproblem of a covariance needs double precision
    from ._sliced_inverse_regression_route_ktc import sir_moments_route

    if sir_moments_route(n, p) == "njit":
        x_mean, Sigma, M = _sir_moments_njit_form(X64, slice_labels, int(uniq_slices.size))
    else:
        x_mean, Sigma, M = _sir_moments_blas_form(X64, slice_labels, int(uniq_slices.size))
    # Ridge-stabilize Sigma so the generalized eigenproblem stays solvable even when X's columns are exactly collinear: a tiny trace-scaled shift that does not move a
    # well-conditioned Sigma's eigenvectors materially.
    trace = float(np.trace(Sigma))
    if trace <= 1e-12:
        return None
    Sigma_ridge = Sigma + (1e-8 * trace / p) * np.eye(p)
    try:
        eigvals, eigvecs = scipy.linalg.eigh(M, Sigma_ridge)
    except (scipy.linalg.LinAlgError, ValueError) as _exc:
        logger.warning("%s fell back to its default after %s", caller, type(_exc).__name__)
        return None
    # scipy.linalg.eigh returns ascending eigenvalues; SIR wants the LARGEST (most y-variation).
    order = np.argsort(eigvals)[::-1]
    k = min(int(n_directions), p)
    return x_mean.astype(_crit_np_dtype()), eigvecs[:, order[:k]].astype(_crit_np_dtype())


def sir_direction_features(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_slices: int = 10,
    n_directions: int = 2,
) -> np.ndarray:
    """Sliced Inverse Regression projection features: the top ``n_directions`` SIR eigenvectors' projections of ``X``, as new ``(n, n_directions)`` columns.

    Parameters
    ----------
    X : (n, p) array
        Candidate numeric columns to jointly project (correlated columns are exactly where SIR's oblique direction beats any per-column or product-of-per-column basis).
    y : (n,) array
        Continuous or discrete target; sliced into ``n_slices`` equi-frequency bins (reusing the existing ``_quantile_bin`` helper) regardless of whether it is a
        classification or regression target - SIR's own construction only needs a slicing, not a native classification/regression distinction.
    n_slices : int
        Number of equi-frequency slices of ``y``. Li (1991)'s own guidance: more slices resolve finer structure but each slice needs enough rows for a stable per-slice
        mean; the default 10 is the standard textbook choice.
    n_directions : int
        Number of top eigenvector directions to project onto and return as columns.

    Returns
    -------
    (n, n_directions) double array of projections ``X @ v_1, ..., X @ v_{n_directions}``. Degenerate input (n < 2, p < 1, fewer than 2 realized slices, or a
    singular/near-singular ``Sigma``) returns an ``(n, 0)`` array rather than raising - callers treat zero emitted directions as "nothing to add".
    """
    X = np.asarray(X, dtype=_crit_np_dtype())
    if X.ndim == 1:
        X = X[:, None]
    n, p = X.shape
    y = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    if n < 2 or p < 1 or y.size != n or n_directions < 1:
        return np.empty((n, 0), dtype=_crit_np_dtype())
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        return np.empty((n, 0), dtype=_crit_np_dtype())

    from ._sliced_inverse_regression_ktc import sir_fit_auto

    fitted = sir_fit_auto(X, y, n_slices, n_directions, "sir_direction_features")
    if fitted is None:
        return np.empty((n, 0), dtype=_crit_np_dtype())
    x_mean, top_dirs = fitted
    return np.asarray(_project(X - x_mean, top_dirs))


def engineered_name_sir_direction(cols: Sequence[str], idx: int) -> str:
    """Deterministic engineered-column name for the ``idx``-th SIR projection direction."""
    return "sir__" + "_".join(str(c) for c in cols) + f"__dir{idx}"


@fe_timed("sir_direction")
def generate_sir_direction_features(
    X: "pd.DataFrame", cols: Sequence[str], y: np.ndarray, *, n_slices: int = 10, n_directions: int = 2
) -> "tuple[pd.DataFrame, dict]":
    """Fit SIR over ``cols``: compute+freeze the between-slice-mean eigendirections ``v`` and the centering ``x_mean`` (both pure functions of X/y, frozen once at fit
    time), emit ``n_directions`` named projection columns. Returns ``(enc_df, payload)`` where ``payload`` carries the frozen ``x_mean``/``v`` arrays needed for
    leak-safe replay (``y`` itself is NOT stored - only its already-baked-in effect on the frozen direction vectors)."""
    cols = [c for c in cols if c in X.columns]
    if len(cols) < 1:
        return pd.DataFrame(index=X.index), {}
    X_cols = X[cols].to_numpy(dtype=_crit_np_dtype())
    n, p = X_cols.shape
    y_arr = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    if n < 2 or p < 1 or y_arr.size != n or not np.isfinite(X_cols).all() or not np.isfinite(y_arr).all():
        return pd.DataFrame(index=X.index), {}

    from ._sliced_inverse_regression_ktc import sir_fit_auto

    fitted = sir_fit_auto(X_cols, y_arr, n_slices, n_directions, "generate_sir_direction_features")
    if fitted is None:
        return pd.DataFrame(index=X.index), {}
    x_mean, top_dirs = fitted
    k = top_dirs.shape[1]
    Z = _project(X_cols - x_mean, top_dirs)
    names = [engineered_name_sir_direction(cols, i) for i in range(k)]
    enc = pd.DataFrame(Z, columns=names, index=X.index, copy=False)
    payload = {"cols": tuple(cols), "x_mean": x_mean.copy(), "v": top_dirs.copy()}
    return enc, payload


def apply_sir_direction(X_test: "pd.DataFrame", payload: dict) -> "pd.DataFrame":
    """Replay a fitted SIR block on new rows: project the raw source columns onto the frozen
    directions after centering with the frozen ``x_mean`` - reads only X, no ``y``."""
    cols = list(payload["cols"])
    missing = [c for c in cols if c not in X_test.columns]
    if missing:
        raise KeyError(f"apply_sir_direction: missing column(s) {missing} from X_test")
    X_cols = X_test[cols].to_numpy(dtype=_crit_np_dtype())
    Xc = X_cols - payload["x_mean"]
    Z = _project(Xc, payload["v"])
    names = [engineered_name_sir_direction(cols, i) for i in range(Z.shape[1])]
    return pd.DataFrame(Z, columns=names, index=X_test.index, copy=False)


def build_sir_direction_recipe(*, name: str, idx: int, cols: Sequence[str], x_mean: np.ndarray, v: np.ndarray) -> "EngineeredRecipe":
    """Frozen recipe for one SIR projection-direction column. Stores the centering ``x_mean`` + the single direction vector ``v[:, idx]``; replay reads only X, so
    transform() is leakage-free (the recipe never stores ``y``, only its already-baked-in effect on ``v``)."""
    from .engineered_recipes import EngineeredRecipe

    return EngineeredRecipe(
        name=name,
        kind="sir_direction",
        src_names=tuple(str(c) for c in cols),
        extra={"cols": tuple(str(c) for c in cols), "x_mean": np.asarray(x_mean).copy(), "v": np.asarray(v[:, idx]).copy()},  # dtypes as fitted, so replay equals the fit
    )


def _apply_sir_direction_recipe(recipe, X) -> np.ndarray:
    """Adapter consumed by ``engineered_recipes.apply_recipe`` for a single SIR direction column."""
    cols = list(recipe.extra["cols"])
    if isinstance(X, pd.DataFrame):
        X_cols = X[cols].to_numpy(dtype=_crit_np_dtype())
    else:
        try:
            import polars as _pl

            if isinstance(X, _pl.DataFrame):
                X_cols = X.select(cols).to_numpy().astype(_crit_np_dtype())
            else:
                X_cols = stack_columns([np.asarray(X[c], dtype=_crit_np_dtype()) for c in cols])
        except ImportError:
            X_cols = stack_columns([np.asarray(X[c], dtype=_crit_np_dtype()) for c in cols])
    Xc = X_cols - recipe.extra["x_mean"]
    return _dot_columns(Xc, np.asarray(recipe.extra["v"]))


def _beats_additive_fit(X: "pd.DataFrame", y: np.ndarray, enc_df: "pd.DataFrame", payload: dict, winners: "list[str]", reject_sink: Optional[Callable[..., None]]) -> "list[str]":
    """The ``winners`` whose MI with ``y`` exceeds the MI of the ADDITIVE fit of the direction's own source columns (a linear term and a natural cubic spline of each source, one least-squares fit).

    A direction is worth a column only when it expresses structure no sum of per-column terms of its sources can: a blend that merely re-states an additive law (``a**2 + 0.3*c`` seen through ``a`` and ``c``)
    takes the greedy's first pick on its marginal MI and leaves its own sources without conditional gain, so the raw columns that carry the law are lost. The two columns are scored by the same estimator on the
    same rows, both fitted in sample (the direction is fitted on y by SIR, the additive model by least squares), so no extra threshold is involved. A fit that cannot be formed keeps the direction.
    """
    from ._orthogonal_univariate_fe import _mi_classif_batch
    from ._target_transform_ll import _design
    from ._unified_fe_gate import _coerce_y_classes

    try:
        sources = X[list(payload["cols"])].to_numpy(dtype=np.float64)  # Intentional float64: least-squares design of the additive baseline
        y_num = np.asarray(y, dtype=np.float64).ravel()  # Intentional float64: least-squares target of the additive baseline
        if not (np.isfinite(sources).all() and np.isfinite(y_num).all()):
            return winners
        design = _design(sources, "spline")
        if design.shape[1] == 0:
            return winners
        coef = np.linalg.lstsq(np.column_stack([np.ones(design.shape[0]), design]), y_num, rcond=None)[0]
        fitted = np.column_stack([np.ones(design.shape[0]), design]) @ coef
        y_bin = _coerce_y_classes(y)
        block = np.column_stack([enc_df[winners].to_numpy(dtype=np.float64), fitted])  # Intentional float64: MI input block
        mi = np.asarray(_mi_classif_batch(block, y_bin, nbins=10), dtype=np.float64)  # Intentional float64: MI statistic vector
    except Exception as exc:  # an unusable baseline keeps the direction, as before the check
        logger.debug("SIR additive baseline unavailable (%s); keeping the directions", exc)
        return winners
    baseline = float(mi[-1])
    kept = []
    for j, name in enumerate(winners):
        if float(mi[j]) > baseline:
            kept.append(name)
        elif reject_sink is not None:
            try:
                reject_sink(
                    gate="sir_additive_baseline", candidate=str(name), operands=None, operator="sir_direction", observed=float(mi[j]), threshold=baseline,
                    reason="SIR direction does not beat the additive fit of its own source columns",
                )
            except Exception as exc:
                logger.debug("suppressed: %s", exc)
    return kept


def _fit_and_gate(X, cols, y, n_slices, n_directions, top_k, mi_gate, mi_gate_top_k, reject_sink) -> "tuple[pd.DataFrame, dict, list[str]]":
    """SIR directions over ``cols`` and the ones that pass the local MI gate and beat the additive fit of their sources: ``(enc_df, payload, winners)``."""
    enc_df, payload = generate_sir_direction_features(X, cols, y, n_slices=n_slices, n_directions=n_directions)
    if enc_df.empty or not payload:
        return enc_df, payload, []
    winners = list(enc_df.columns)
    if mi_gate:
        from ._unified_fe_gate import local_mi_gate

        _gate_top_k = int(mi_gate_top_k) if mi_gate_top_k is not None and mi_gate_top_k > 0 else int(top_k)
        winners = local_mi_gate(enc_df, y, raw_X=X, top_k=_gate_top_k, reject_sink=reject_sink)
    else:
        winners = winners[: int(top_k)]
    if winners:
        winners = _beats_additive_fit(X, y, enc_df, payload, winners, reject_sink)
    return enc_df, payload, winners


_LOADING_NOISE_SE = 3.0  # a source is kept when its standardised loading exceeds this many null standard errors (1/sqrt(n)) in some winning direction


def _sources_with_real_loadings(X: "pd.DataFrame", payload: dict, winners: "list[str]") -> "list[str]":
    """Source columns whose standardised loading (direction coefficient times the column's spread, the direction scaled to unit norm) exceeds
    ``_LOADING_NOISE_SE / sqrt(n)`` in at least one winning direction. Under no association a unit-norm loading has a standard error of about ``1/sqrt(n)``
    (larger for a weak direction, which only keeps more), so a pure-noise source lands below the bar: on five signals and three noise columns at n=2500 the
    noise loadings were 0.009-0.023 against a bar of 0.06 and the weakest signal's 0.29."""
    cols = list(payload["cols"])
    v = np.asarray(payload["v"], dtype=np.float64)  # Intentional float64: loadings statistic
    sd = X[cols].to_numpy(dtype=np.float64).std(axis=0)  # Intentional float64: loadings statistic
    n = len(X)
    keep = np.zeros(len(cols), dtype=bool)
    for name in winners:
        w = v[:, int(name.rsplit("dir", 1)[-1])] * sd
        norm = float(np.linalg.norm(w))
        if norm > 0.0:
            keep |= np.abs(w) / norm > _LOADING_NOISE_SE / np.sqrt(max(n, 1))
    return [c for c, k in zip(cols, keep) if k]


def hybrid_sir_direction_fe(
    X: "pd.DataFrame",
    y: np.ndarray,
    *,
    num_cols: Optional[Sequence[str]] = None,
    n_slices: int = 10,
    n_directions: int = 2,
    max_cols_for_block: int = 8,
    top_k: int = 2,
    mi_gate: bool = True,
    mi_gate_top_k: Optional[int] = None,
    random_state: int = 0,
    reject_sink: Optional[Callable[..., None]] = None,
) -> "tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame]":  # unused-ok: random_state: deterministic hybrid, uniform signature
    """End-to-end SIR oblique-direction block: bound the column pool by top raw-MI (the family's whole point is a joint OBLIQUE linear combination over many correlated
    columns, so the pool is capped, not combinatorially enumerated), fit the top ``n_directions`` SIR eigendirections over the bounded column set, MI-gate the
    emitted direction columns against the raw baseline, keep the top ``top_k``.

    Returns ``(X_aug, appended, recipes, enc_df)``. ``y`` is consumed only by the column-pool ranking + the SIR fit itself + the MI gate; recipes carry the frozen
    ``x_mean``/direction vector, never ``y``.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"hybrid_sir_direction_fe: X must be a pandas DataFrame; got {type(X).__name__}")
    if num_cols is None or len(num_cols) == 0:
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    else:
        num_cols = [c for c in num_cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    if len(num_cols) < 1:
        return X, [], [], pd.DataFrame()

    if y is not None:
        from ._extra_fe_families import _top_mi_num_cols  # lazy: break parent<->sibling cycle

        num_cols = _top_mi_num_cols(X, num_cols, y, max_cols_for_block)
    else:
        num_cols = list(num_cols)[: int(max_cols_for_block)]
    if len(num_cols) < 1 or y is None:
        return X, [], [], pd.DataFrame()

    enc_df, payload, winners = _fit_and_gate(X, num_cols, y, n_slices, n_directions, top_k, mi_gate, mi_gate_top_k, reject_sink)
    if winners:
        # The pool is the top raw-MI columns, so it carries noise columns whenever fewer real ones exist; their loadings are estimation noise. Refit on the sources
        # whose loading clears that noise so the direction does not carry (and is not named after) columns it does not use.
        kept_cols = _sources_with_real_loadings(X, payload, winners)
        if 0 < len(kept_cols) < len(payload["cols"]):
            enc_df, payload, winners = _fit_and_gate(X, kept_cols, y, n_slices, n_directions, top_k, mi_gate, mi_gate_top_k, reject_sink)
    if not winners:
        return X, [], [], pd.DataFrame()

    X_aug = pd.concat([X, enc_df[winners]], axis=1)
    recipes = [
        build_sir_direction_recipe(name=name, idx=int(name.rsplit("dir", 1)[-1]), cols=payload["cols"], x_mean=payload["x_mean"], v=payload["v"]) for name in winners
    ]
    return X_aug, winners, recipes, enc_df
