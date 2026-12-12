"""FAMILY D - Cross-feature conditional DISPERSION / 2nd-moment (NUM x NUM)

Backlog #12. Family B (``_extra_fe_families.conditional_residual``)
models conditional **location** - ``x_i - E[x_i | bin(x_j)]`` - but NOTHING in
the L21-L104 catalog models conditional **scale**. A small mean-residual can be a
huge outlier vs a TIGHT conditional spread (a fraud amount anomalous FOR that
merchant, a latency anomalous FOR that payload size, a volatility regime). Family
D fills that gap.

Mechanism
---------
Bin ``x_j`` into ``n_bins`` quantile bins (the SAME edges Family B uses); per bin
store BOTH the conditional mean ``mu_hat_bin`` AND the conditional std
``sigma_hat_bin`` of ``x_i``. Emit the conditional z-score and dispersion anomaly:

* ``z   = (x_i - mu_hat_bin) / sigma_hat_bin``  (signed, scale-normalised
  deviation);
* ``|z| = abs(z)``                              (the dispersion ANOMALY - how
  many conditional std's out, regardless of direction);
* ``z2  = z**2``                                (squared anomaly - emphasises
  the tails / extreme outliers).

The signed ``z`` carries the SAME monotone ordering as Family B's raw residual
(divided by a per-bin constant), so on its own it is a near-duplicate the dedup
drops; the load-bearing emissions are ``|z|`` and ``z2``, which are NON-monotone
folds of the residual and so carry signal a marginal / location feature cannot
express (the dispersion-anomaly target ``y = 1[|x_i| unusually far from its
x_j-conditional spread]``).

Why this is MI-gateable (UNLIKE the hinge / isotonic monotone reshapes)
-----------------------------------------------------------------------
``|z|`` is a genuinely NON-monotone transform of ``x_i`` (it folds the residual
about its conditional mean), so on a heteroscedastic target it carries MUTUAL
INFORMATION the raw column and the Family-B mean-residual do NOT - it clears the
NORMAL MI-uplift gate (the same gate Families A/B route through). This is the key
contrast with /#14: a single relu leg / isotonic fit is MONOTONE ->
MI-invariant by the data-processing inequality, so they need the
linear-usability admission path; the dispersion ``|z|`` does NOT, it is a true
MI gain on the right target.

Self-limiting on homoscedastic data
-----------------------------------
When ``x_i``'s conditional spread is CONSTANT across ``x_j`` bins
(``sigma_hat_bin ~= sigma_const``), ``z = residual / sigma_const`` is just a
SCALED copy of the Family-B mean-residual and ``|z|`` is a scaled ``|residual|``.
The cross-stage Spearman dedup that already protects the catalog then drops the
dispersion column as a near-duplicate of its mean-residual sibling - so on
homoscedastic data Family D adds NOTHING (it only earns its keep where the
conditional spread genuinely varies). Pure noise -> no dispersion column clears
the MI-uplift gate. Both are verified in the biz-value benchmark.

Leak-safe replay
----------------
The recipe (kind ``"conditional_dispersion"``) extends Family B's
``conditional_residual`` payload with the per-bin std: it stores the ``x_j``
quantile EDGES + the per-bin ``(mu_hat, sigma_hat)`` of ``x_i`` (NO y). Replay
digitises ``x_j`` with the stored edges, looks up the per-bin ``(mu_hat,
sigma_hat)``, and computes ``z = (x_i - mu_hat) / sigma_hat`` closed-form -
reads only X, so ``transform`` is leakage-free by construction (exactly Family
B's contract, plus the stored std).
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import numpy as np
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd
from numba import njit
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

# NOTE: the binning helpers ``_digitize_with_edges`` / ``_quantile_edges`` /
# ``_top_mi_num_cols`` live in the PARENT ``_extra_fe_families`` module, which
# re-imports THIS sibling at its bottom (the Family-D re-export). A top-level
# ``from ._extra_fe_families import ...`` here therefore closes an import cycle
# (parent <-> sibling) that ``test_no_import_cycles`` flags. Import them LAZILY
# in-body in the three consumers below (mirroring the already-lazy
# ``generate_conditional_residual_features`` / ``engineered_name_conditional_residual``
# imports in this module) so the parent finishes initialising before the sibling
# resolves the names.

logger = logging.getLogger(__name__)

__all__ = [
    "engineered_name_conditional_dispersion",
    "generate_conditional_dispersion_features",
    "apply_conditional_dispersion",
    "build_conditional_dispersion_recipe",
    "_apply_conditional_dispersion_recipe",
    "hybrid_conditional_dispersion_fe",
]

# Dispersion-anomaly emission kinds. ``z`` (signed) is kept for completeness but
# is a near-duplicate of the Family-B residual under dedup; ``absz`` / ``z2`` are
# the load-bearing NON-monotone folds that carry heteroscedastic signal.
_DISPERSION_KINDS = ("z", "absz", "z2")

# Floor on a per-bin std before it is usable as a divisor. A bin with < this many
# rows, or a (near-)constant ``x_i`` within the bin, has an unreliable sigma_hat;
# we fall back to the GLOBAL std of the (finite) residual so the z-score is still
# scale-normalised and replay-stable rather than dividing by ~0 (which would
# manufacture a spurious huge |z|).
_DISPERSION_MIN_BIN_ROWS: int = 2
_DISPERSION_SIGMA_FLOOR: float = 1e-9


def engineered_name_conditional_dispersion(x_i: str, x_j: str, kind: str) -> str:
    """``(x_i - E[x_i|bin(x_j)]) / Std[x_i|bin(x_j)]`` reads as "x_i's deviation
    from its x_j-conditional expectation, in units of its x_j-conditional
    spread". ``kind`` in ``{z, absz, z2}`` selects signed / anomaly / squared."""
    suffix = {"z": "zscore", "absz": "absz", "z2": "z2"}.get(kind, kind)
    return f"{x_i}__{suffix}_by__{x_j}"


@njit(cache=True, nogil=True)
def _bin_sum_cnt_njit(xi_f, codes_f, n_bins):
    """Per-bin sum + count in a single O(n) walk. Replaces two ``np.add.at`` scatter-adds (the tottime sink in
    ``_per_bin_mean_std``): ``np.add.at`` runs an un-buffered Python-level ufunc reduction, ~10-50x slower than
    a compiled loop. Accumulates in the SAME row order as ``np.add.at`` (ascending i, same per-bucket float
    additions) so ``bin_sum``/``bin_cnt`` are BIT-IDENTICAL, not merely close."""
    # Intentional float64: numba kernel accumulator; numba cannot call the Python crit-dtype helper and the sums need exact f64.
    bin_sum = np.zeros(n_bins, dtype=np.float64)
    # Intentional float64: numba kernel accumulator; numba cannot call the Python crit-dtype helper and the sums need exact f64.
    bin_cnt = np.zeros(n_bins, dtype=np.float64)
    for i in range(xi_f.shape[0]):
        c = codes_f[i]
        bin_sum[c] += xi_f[i]
        bin_cnt[c] += 1.0
    return bin_sum, bin_cnt


@njit(cache=True, nogil=True)
def _bin_css_njit(xi_f, codes_f, bin_mean, n_bins):
    """Per-bin centred sum of squares ``sum((x_i - bin_mean[bin])^2)`` in a single O(n) walk - the njit twin of
    the ``np.add.at(bin_css, codes_f, centred*centred)`` pass. Same per-row op (subtract bin mean, square) in the
    SAME ascending-i order as ``np.add.at``, so ``bin_css`` is BIT-IDENTICAL."""
    # Intentional float64: numba kernel accumulator; numba cannot call the Python crit-dtype helper and the sums need exact f64.
    bin_css = np.zeros(n_bins, dtype=np.float64)
    for i in range(xi_f.shape[0]):
        c = codes_f[i]
        d = xi_f[i] - bin_mean[c]
        bin_css[c] += d * d
    return bin_css


@njit(cache=True, nogil=True)
def _std_njit(a):
    # Intentional float64: numba kernel accumulator; numba cannot call the Python crit-dtype helper and the sums need exact f64.
    """Population std of a double precision vector in two passes without temporaries (``np.std`` allocates a full-n deviation array per call)."""
    n = a.shape[0]
    if n == 0:
        return np.nan
    s = 0.0
    for i in range(n):
        s += a[i]
    m = s / n
    ss = 0.0
    for i in range(n):
        d = a[i] - m
        ss += d * d
    return np.sqrt(ss / n)


def _column_finite_stats(xi: np.ndarray) -> tuple:
    """``(finite_mask, all_finite, xi_finite, global_mean, global_std)`` of one column - everything :func:`_per_bin_mean_std` derives from ``x_i`` alone,
    so the generator computes it once per ``x_i`` instead of once per ordered pair."""
    finite_i = np.isfinite(xi)
    all_finite = bool(finite_i.all())
    if not all_finite and not finite_i.any():
        return finite_i, False, xi[finite_i], 0.0, 1.0
    xi_f = xi if all_finite else xi[finite_i]
    global_mean = float(xi_f.mean())
    global_std = float(xi_f.std())
    if not np.isfinite(global_std) or global_std < _DISPERSION_SIGMA_FLOOR:
        global_std = 1.0  # degenerate x_i -> unit normaliser (residual ~0 anyway)
    return finite_i, all_finite, xi_f, global_mean, global_std


def _per_bin_mean_std(
    xi: np.ndarray,
    codes_j: np.ndarray,
    n_bins_eff: int,
    col_stats: tuple | None = None,
    moments: tuple | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Per-bin (mean, std) of the FINITE ``x_i`` values grouped by ``codes_j``.

    Returns ``(bin_mean, bin_std, global_mean, global_std)``. A bin with too few
    rows or a (near-)constant ``x_i`` gets ``global_std`` as its std (an honest
    scale-normaliser instead of a ~0 divisor that would fabricate a giant |z|).
    Uses the numerically-stable two-pass mean-then-centred-SS reduction over the
    grouped values (one ``np.add.at`` for the sum, one for the centred SS)."""
    finite_i, all_finite, xi_f, global_mean, global_std = col_stats if col_stats is not None else _column_finite_stats(xi)
    if xi_f.size == 0:
        z = np.zeros(n_bins_eff, dtype=_crit_np_dtype())
        return z.copy(), np.ones(n_bins_eff, dtype=_crit_np_dtype()), 0.0, 1.0
    if moments is not None:
        # ``(count, mean, css)`` of this column from ``_conditional_bin_moments.bin_moments_dispatch`` (one launch for every x_i of an x_j on the device)
        bin_cnt, m_raw, bin_css = moments
        bin_mean = np.where(bin_cnt > 0.0, m_raw, global_mean)
    else:
        codes_f = codes_j if all_finite else codes_j[finite_i]

        # Per-bin sum + count in one compiled O(n) walk (bit-identical to the two ``np.add.at`` scatter-adds it
        # replaces - same ascending-i accumulation order - but ~10-50x faster; ``np.add.at`` was the tottime sink).
        codes_f = np.ascontiguousarray(codes_f, dtype=np.int64)
        xi_f = np.ascontiguousarray(xi_f, dtype=_crit_np_dtype())
        bin_sum, bin_cnt = _bin_sum_cnt_njit(xi_f, codes_f, int(n_bins_eff))
        bin_mean = np.where(
            bin_cnt > 0.0, bin_sum / np.maximum(bin_cnt, 1.0), global_mean,
        )
        # Centred sum of squares per bin: sum((x_i - bin_mean[bin])^2). Same compiled single-pass accumulation as the
        # ``np.add.at(bin_css, codes_f, centred*centred)`` it replaces (bit-identical order + per-row op).
        bin_css = _bin_css_njit(xi_f, codes_f, np.ascontiguousarray(bin_mean, dtype=_crit_np_dtype()), int(n_bins_eff))
    # Population std per bin (ddof=0): sqrt(CSS / count). Bins below the min-row
    # floor or with a (near-)constant x_i fall back to the global std.
    with np.errstate(invalid="ignore", divide="ignore"):
        bin_std = np.sqrt(np.where(bin_cnt > 0.0, bin_css / np.maximum(bin_cnt, 1.0), 0.0))
    usable = (bin_cnt >= float(_DISPERSION_MIN_BIN_ROWS)) & (bin_std >= _DISPERSION_SIGMA_FLOOR)
    bin_std = np.where(usable, bin_std, global_std)
    return (
        bin_mean.astype(_crit_np_dtype()),
        bin_std.astype(_crit_np_dtype()),
        float(global_mean),
        float(global_std),
    )


@njit(cache=True, nogil=True)
def _zscore_from_bins_njit(
    xi: np.ndarray,
    codes_j: np.ndarray,
    bin_mean: np.ndarray,
    bin_std: np.ndarray,
    floor: float,
) -> np.ndarray:
    """Single-pass conditional z-score. Reproduces the numpy multi-pass body of
    ``_zscore_from_bins`` (clip codes + gather mean/std + floor-std + masked
    divide) bit-for-bit - the per-row op sequence (one subtract, one divide) is
    identical and per-element independent, so there is no reduction-order delta."""
    n = xi.shape[0]
    nb = bin_mean.shape[0]
    # Intentional float64: numba kernel accumulator; numba cannot call the Python crit-dtype helper and the sums need exact f64.
    z = np.zeros(n, dtype=np.float64)
    for i in range(n):
        v = xi[i]
        if not np.isfinite(v):
            continue
        c = codes_j[i]
        if c < 0:
            c = 0
        elif c >= nb:
            c = nb - 1
        s = bin_std[c]
        if s < floor:
            s = 1.0
        z[i] = (v - bin_mean[c]) / s
    return z


def _zscore_from_bins(
    xi: np.ndarray,
    codes_j: np.ndarray,
    bin_mean: np.ndarray,
    bin_std: np.ndarray,
) -> np.ndarray:
    """Closed-form conditional z-score ``(x_i - mu_hat_bin) / sigma_hat_bin``.
    NaN ``x_i`` rows emit 0.0 (no deviation information). Std is already floored
    to ``global_std`` in degenerate bins, so the divide is always finite.

    Fused into a single njit pass (``_zscore_from_bins_njit``): the prior numpy
    body did 5 full-n passes (clip / two gathers / where-floor / isfinite / masked
    divide). The njit loop is BIT-IDENTICAL (per-element independent float ops in
    the same order) and ~3.5-6.2x faster at n=10k..1M - this is the top tottime
    frame in ``generate_conditional_dispersion_features``, called once per ordered
    (x_i, x_j) pair. Bench: ``_benchmarks/bench_dispersion_zscore_njit.py``."""
    return np.asarray(_zscore_from_bins_njit(
        np.ascontiguousarray(xi, dtype=_crit_np_dtype()),
        np.ascontiguousarray(codes_j),
        np.ascontiguousarray(bin_mean, dtype=_crit_np_dtype()),
        np.ascontiguousarray(bin_std, dtype=_crit_np_dtype()),
        _DISPERSION_SIGMA_FLOOR,
    ))


def _emit_kind(z: np.ndarray, kind: str) -> np.ndarray:
    """Map the signed z-score to the requested emission kind."""
    if kind == "z":
        return z
    if kind == "absz":
        return np.asarray(np.abs(z))
    if kind == "z2":
        return np.asarray(z * z)
    raise ValueError(f"conditional_dispersion: unknown kind {kind!r}")


@fe_timed("conditional_dispersion")
def generate_conditional_dispersion_features(
    X: pd.DataFrame,
    num_cols: Sequence[str],
    *,
    n_bins: int = 10,
    kinds: Sequence[str] = ("absz", "z2"),
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """For every ordered pair ``(x_i, x_j)`` from ``num_cols`` emit the
    conditional dispersion-anomaly columns selected by ``kinds`` (default the two
    NON-monotone folds ``|z|`` and ``z**2`` - the signed ``z`` is a near-
    duplicate of the Family-B mean-residual under dedup).

    Returns ``(enc_df, raw_recipes)``. Each payload stores the ``x_j`` quantile
    edges + per-bin ``(mu_hat, sigma_hat)`` of ``x_i`` (extends Family B's
    ``bin_mean`` with ``bin_std``); replay digitises ``x_j`` with the stored edges
    and computes ``z = (x_i - mu_hat) / sigma_hat`` closed-form (no ``y``,
    leak-safe).
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"generate_conditional_dispersion_features: X must be a pandas " f"DataFrame; got {type(X).__name__}")
    if len(X) == 0:
        raise ValueError("generate_conditional_dispersion_features: X is empty")
    kinds = [k for k in kinds if k in _DISPERSION_KINDS]
    if not kinds:
        kinds = ["absz", "z2"]
    num_cols = [c for c in num_cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    encoded: dict[str, np.ndarray] = {}
    raw_recipes: dict[str, dict] = {}
    if len(num_cols) < 2:
        return pd.DataFrame(index=X.index), raw_recipes

    from ._extra_fe_families import _digitize_with_edges, _quantile_edges  # lazy: break parent<->sibling cycle
    # Intentional float64: the device dispersion path must match these host columns to a 1e-6 band (tests/feature_selection/fe/gpu/test_conditional_dispersion_resident.py), which float32 breaks.
    from ._fe_frame_ops import fe_column_values

    col_vals = {c: np.asarray(fe_column_values(X, c), dtype=_crit_np_dtype()) for c in num_cols}
    col_stats: dict = {}  # x_i -> _column_finite_stats, shared by every pair that uses x_i
    for x_j in num_cols:
        xj = col_vals[x_j]
        edges = _quantile_edges(xj, n_bins)
        codes_j = _digitize_with_edges(xj, edges)
        n_bins_eff = edges.size - 1
        others = [c for c in num_cols if c != x_j]
        from ._conditional_bin_moments import bin_moments_dispatch

        mom_cnt, mom_mean, mom_css = bin_moments_dispatch(codes_j, [col_vals[c] for c in others], n_bins_eff)
        for k_i, x_i in enumerate(others):
            xi = col_vals[x_i]
            if x_i not in col_stats:
                col_stats[x_i] = _column_finite_stats(xi)
            bin_mean, bin_std, global_mean, global_std = _per_bin_mean_std(
                xi, codes_j, n_bins_eff, col_stats[x_i], (mom_cnt[k_i], mom_mean[k_i], mom_css[k_i]),
            )
            z = _zscore_from_bins(xi, codes_j, bin_mean, bin_std)
            payload = {
                "x_i": x_i,
                "x_j": x_j,
                "edges": edges,
                "bin_mean": bin_mean,
                "bin_std": bin_std,
                "global_mean": global_mean,
                "global_std": global_std,
            }
            for kind in kinds:
                vals = _emit_kind(z, kind)
                # Skip a degenerate constant emission (e.g. |z| all 0) - it
                # carries no information and only burdens the screen.
                if _std_njit(vals) <= 1e-12:
                    continue
                name = engineered_name_conditional_dispersion(x_i, x_j, kind)
                encoded[name] = np.asarray(vals, dtype=_crit_np_dtype())
                raw_recipes[name] = {**payload, "kind": kind}

    return pd.DataFrame(encoded, index=X.index, copy=False), raw_recipes


def apply_conditional_dispersion(X_test: pd.DataFrame, recipe: dict) -> np.ndarray:
    """Replay one conditional-dispersion column from the stored x_j edges +
    per-bin ``(mu_hat, sigma_hat)``. NaN ``x_i`` rows emit 0.0. Reads only X."""
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"apply_conditional_dispersion: X_test must be a DataFrame; got " f"{type(X_test).__name__}")
    x_i = recipe["x_i"]
    x_j = recipe["x_j"]
    if x_i not in X_test.columns or x_j not in X_test.columns:
        raise KeyError(f"apply_conditional_dispersion: missing column(s) {x_i!r}/{x_j!r} " f"from X_test")
    edges = np.asarray(recipe["edges"], dtype=np.float64)  # Intentional float64: fit digitised against float64 edges; a float32 edge moves a value sitting on it
    bin_mean = np.asarray(recipe["bin_mean"], dtype=_crit_np_dtype())
    bin_std = np.asarray(recipe["bin_std"], dtype=_crit_np_dtype())
    kind = str(recipe.get("kind", "absz"))
    from ._extra_fe_families import _digitize_with_edges  # lazy: break parent<->sibling cycle
    xi = np.asarray(X_test[x_i].to_numpy(), dtype=_crit_np_dtype())
    xj = np.asarray(X_test[x_j].to_numpy(), dtype=_crit_np_dtype())
    codes_j = _digitize_with_edges(xj, edges)
    z = _zscore_from_bins(xi, codes_j, bin_mean, bin_std)
    return _emit_kind(z, kind).astype(_crit_np_dtype())


def build_conditional_dispersion_recipe(
    *, name: str, x_i: str, x_j: str, edges: np.ndarray, bin_mean: np.ndarray,
    bin_std: np.ndarray, global_mean: float, global_std: float, kind: str,
) -> "EngineeredRecipe":
    """Frozen recipe for one NUM x NUM conditional-dispersion column. Extends the
    Family-B ``conditional_residual`` payload with the per-bin std: stores the
    ``x_j`` quantile edges + per-bin ``(mu_hat, sigma_hat)`` of ``x_i`` + the
    emission ``kind``; replay reads only X (no y), so transform() is
    leakage-free."""
    from .engineered_recipes import EngineeredRecipe

    if kind not in _DISPERSION_KINDS:
        raise ValueError(f"build_conditional_dispersion_recipe: kind must be one of " f"{_DISPERSION_KINDS}; got {kind!r}")
    return EngineeredRecipe(
        name=name,
        kind="conditional_dispersion",
        src_names=(str(x_i), str(x_j)),
        extra={
            "x_i": str(x_i),
            "x_j": str(x_j),
            "edges": np.asarray(edges, dtype=np.float64).copy(),  # Intentional float64: exact replay of the fit bin codes
            "bin_mean": np.asarray(bin_mean, dtype=_crit_np_dtype()).copy(),
            "bin_std": np.asarray(bin_std, dtype=_crit_np_dtype()).copy(),
            "global_mean": float(global_mean),
            "global_std": float(global_std),
            "disp_kind": str(kind),
        },
    )


def _apply_conditional_dispersion_recipe(recipe, X) -> np.ndarray:
    """Adapter consumed by ``engineered_recipes.apply_recipe``."""
    x_i = str(recipe.extra["x_i"])
    x_j = str(recipe.extra["x_j"])
    if isinstance(X, pd.DataFrame):
        X_view = X
    else:
        try:
            import polars as _pl
            if isinstance(X, _pl.DataFrame):
                X_view = pd.DataFrame({x_i: X[x_i].to_numpy(), x_j: X[x_j].to_numpy()}, copy=False)
            else:
                raise TypeError
        except (ImportError, TypeError):
            if isinstance(X, np.ndarray) and X.dtype.names is not None:
                X_view = pd.DataFrame({x_i: X[x_i], x_j: X[x_j]}, copy=False)
            else:
                raise TypeError(f"conditional_dispersion recipe '{recipe.name}': cannot " f"extract {x_i!r}/{x_j!r} from X of type {type(X).__name__}.")
    return apply_conditional_dispersion(
        X_view,
        {
            "x_i": x_i,
            "x_j": x_j,
            "edges": np.asarray(recipe.extra["edges"], dtype=np.float64),  # Intentional float64: exact replay of the fit bin codes
            "bin_mean": np.asarray(recipe.extra["bin_mean"], dtype=_crit_np_dtype()),
            "bin_std": np.asarray(recipe.extra["bin_std"], dtype=_crit_np_dtype()),
            "kind": str(recipe.extra.get("disp_kind", "absz")),
        },
    )


# Minimum MI uplift a dispersion column must show over BOTH its raw source and
# its Family-B mean-residual sibling to be admitted. A genuine heteroscedastic
# fixture lifts MI(|z|) tens of percent over the location features (measured
# ~0.04-0.05 absolute on the two-bin fixture); on homoscedastic data the uplift
# is ~0 (|z| is a scaled |residual|) so the column is dropped. 0.01 absolute MI
# is a conservative margin: well below the genuine uplift, well above the
# finite-sample MI noise on a null pair.
_DISPERSION_MIN_MI_UPLIFT: float = 0.01


def _dual_uplift_filter(
    X: pd.DataFrame,
    y,
    enc_df: pd.DataFrame,
    winners: Sequence[str],
    raw_recipes: dict,
    *,
    n_bins: int,
    min_uplift: float = _DISPERSION_MIN_MI_UPLIFT,
) -> list[str]:
    """Keep only dispersion columns whose ``MI(col; y)`` exceeds BOTH the raw
    source ``x_i`` and the Family-B mean-residual sibling by ``min_uplift``.

    The mean-residual sibling for a dispersion column built on ``(x_i, x_j)`` is
    ``x_i - E[x_i | bin(x_j)]`` (Family B with the SAME edges). We materialise
    those siblings once per distinct ``(x_i, x_j)`` pair in the winner set and
    compare batched MI. Columns that do not beat the cheaper location features are
    dropped - the self-limit that keeps homoscedastic / canonical fixtures from
    accreting a redundant dispersion column."""
    if not winners:
        return []
    from ._orthogonal_univariate_fe import _mi_classif_batch
    from ._unified_fe_gate import _coerce_y_classes

    y_bin = _coerce_y_classes(y)
    # MI of the candidate dispersion columns.
    cand_arr = enc_df[list(winners)].to_numpy(dtype=_crit_np_dtype())
    cand_mi_arr = np.asarray(_mi_classif_batch(cand_arr, y_bin, nbins=n_bins), dtype=_crit_np_dtype())
    cand_mi: dict = {nm: float(cand_mi_arr[j]) for j, nm in enumerate(winners)}

    # Distinct (x_i, x_j) pairs among winners -> raw x_i MI + mean-residual sibling MI.
    pairs: dict = {}
    for nm in winners:
        rec = raw_recipes.get(nm, {})
        pairs[(rec.get("x_i"), rec.get("x_j"))] = None
    raw_cols = sorted({xi for (xi, _xj) in pairs if xi is not None and xi in X.columns})
    raw_mi = _raw_source_column_mi(X, raw_cols, y_bin, n_bins)
    sib_mi = _sibling_residual_mi(X, pairs, y_bin, n_bins)

    kept = []
    for nm in winners:
        rec = raw_recipes.get(nm, {})
        xi, xj = rec.get("x_i"), rec.get("x_j")
        m = cand_mi.get(nm, 0.0)
        base_raw = raw_mi.get(xi, 0.0)
        base_sib = sib_mi.get((xi, xj), 0.0)
        if not np.isfinite(m):
            continue
        if m >= base_raw + min_uplift and m >= base_sib + min_uplift:
            kept.append(nm)
    return kept


def _raw_source_column_mi(X: pd.DataFrame, raw_cols: list, y_bin, n_bins: int) -> dict:
    """MI of each raw source column, scored in RAM-sized column blocks."""
    from ._orthogonal_univariate_fe import _mi_classif_batch

    raw_mi: dict = {}
    if not raw_cols:
        return raw_mi
    # Column blocks bound the float64 copy to one RAM-sized slab instead of the whole raw frame (L-27 MemoryError).
    from ._orthogonal_univariate_fe._orth_mi_backends import _mi_chunk_cols_for

    block_width = _mi_chunk_cols_for(len(X))
    for start in range(0, len(raw_cols), block_width):
        block = raw_cols[start : start + block_width]
        block_arr = X[block].to_numpy(dtype=_crit_np_dtype())
        rmi = np.asarray(_mi_classif_batch(block_arr, y_bin, nbins=n_bins), dtype=_crit_np_dtype())
        raw_mi.update({c: float(rmi[j]) for j, c in enumerate(block)})
    return raw_mi


def _sibling_residual_mi(X: pd.DataFrame, pairs: dict, y_bin, n_bins: int) -> dict:
    """MI of the Family-B mean-residual sibling of each ``(x_i, x_j)`` pair, keyed by the pair."""
    from ._orthogonal_univariate_fe import _mi_classif_batch
    from ._extra_fe_families import generate_conditional_residual_features, engineered_name_conditional_residual

    sib_cols = [xi for (xi, xj) in pairs if xi is not None and xj is not None]
    if not sib_cols:
        return {}
    uniq_num = sorted({c for p in pairs for c in p if c is not None and c in X.columns})
    try:
        enc_b, sib_recipes = generate_conditional_residual_features(
            X[uniq_num], uniq_num, n_bins=n_bins,
        )
    except Exception as e:
        logger.warning("generate_conditional_residual_features failed: %s", e)
        enc_b = pd.DataFrame(index=X.index)
        sib_recipes = {}
    sib_names = {}
    for xi, xj in pairs:
        if xi is None or xj is None:
            continue
        sn = engineered_name_conditional_residual(xi, xj)
        if sn in enc_b.columns:
            sib_names[(xi, xj)] = sn
    if not sib_names:
        return {}
    # Compare against the |mean-residual| (the ABSOLUTE Family-B residual),
    # NOT the signed residual. The load-bearing dispersion emissions are
    # FOLDS (|z|, z^2); the fair "cheaper location feature it could be
    # replacing" is the matching FOLD of the location residual. On
    # homoscedastic data |z| = |resid| / sigma_const is rank-identical to
    # |resid|, so MI(|z|) == MI(|resid|) and the uplift is ~0 -> dropped
    # (self-limiting). On heteroscedastic data the per-bin scale-norm makes
    # |z| carry MI the unnormalised |resid| cannot -> uplift clears.
    sib_pairs = list(sib_names.keys())
    smi = _device_born_sibling_mi(X, y_bin, sib_names, sib_recipes, n_bins)
    if smi is None:
        sib_abs = np.abs(enc_b[list(sib_names.values())].to_numpy(dtype=_crit_np_dtype()))
        smi = np.asarray(_mi_classif_batch(sib_abs, y_bin, nbins=n_bins), dtype=_crit_np_dtype())
    return {pair: float(smi[j]) for j, pair in enumerate(sib_pairs)}


def _device_born_sibling_mi(X: pd.DataFrame, y_bin, sib_names: dict, sib_recipes: dict, n_bins: int):
    """Sibling MI from the device-resident rebuild, or None when that route does not apply."""
    # DEVICE-BORN route: under STRICT-residency the host-built sib_abs matrix is the
    # ~120 MB host->device upload at this site. Rebuild the |Family-B residual| candidate matrix ON the
    # device from the small resident operand columns (each (x_i, x_j) sibling recipe carries x_i / x_j /
    # edges / bin_mean - the SAME bin-code + per-bin-mean gather as the device dispersion builder, only
    # WITHOUT the /sigma divide -> just subtract + abs), and score with the SAME resident plug-in MI the
    # host STRICT _mi_classif_batch routes to - collapsing the matrix H2D. The transform is PURE-X /
    # Y-INDEPENDENT (no OOF / fold / target -> no leak surface) and there is NO divide, so the bin-code /
    # NaN-fold STRUCTURE is bit-identical AND the values match the host to the last ULP. The dual-uplift
    # comparison is ADDITIVE on the SAME estimator (cand / raw / sibling MI all route through the resident
    # plug-in under STRICT), so there is NO uplift-RATIO / baseline-mismatch flip. ``None`` (no cupy /
    # non-strict / any GPU failure) -> exact host _mi_classif_batch over the host-built sib_abs.
    sib_pairs = list(sib_names.keys())
    try:
        from ._gpu_strict_fe import fe_gpu_device_born_dual_uplift_enabled
        if fe_gpu_device_born_dual_uplift_enabled():
            sib_specs = []
            _ok = True
            for xi, xj in sib_pairs:
                sn = sib_names[(xi, xj)]
                r = sib_recipes.get(sn) if isinstance(sib_recipes, dict) else None
                if not r or "x_i" not in r or "x_j" not in r or "edges" not in r or "bin_mean" not in r:
                    _ok = False
                    break
                sib_specs.append({"x_i": r["x_i"], "x_j": r["x_j"], "edges": r["edges"], "bin_mean": r["bin_mean"]})
            if _ok:
                from ._extra_fe_families_dispersion_resident import dual_uplift_sibling_mi_resident
                _dev = dual_uplift_sibling_mi_resident(X, y_bin, sib_specs, nbins=n_bins)
                if _dev is not None:
                    return np.asarray(_dev, dtype=_crit_np_dtype())
    except Exception as e:
        logger.warning("dual_uplift_sibling_mi_resident failed, falling back to the host path: %s", e)
    return None


def hybrid_conditional_dispersion_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    num_cols: Optional[Sequence[str]] = None,
    n_bins: int = 10,
    kinds: Sequence[str] = ("absz", "z2"),
    top_k: int = 10,
    max_pair_cols: int = 6,
    mi_gate: bool = True,
    mi_gate_top_k: Optional[int] = None,
    reject_sink: Optional[Callable[..., None]] = None,
) -> tuple[pd.DataFrame, list[str], list["EngineeredRecipe"], pd.DataFrame]:
    """End-to-end conditional-dispersion FE: bound the column set by top raw-MI
    (cardinality bound on the O(p^2) pair pool), materialise the dispersion-
    anomaly columns, MI-gate against the raw-baseline floor (Layer 91), keep top
    ``top_k``.

    The MI gate is the SELF-LIMITER: on homoscedastic data ``|z|`` is a scaled
    ``|residual|`` and clears no uplift over the raw / Family-B sibling, so it is
    dropped; on pure noise nothing clears the floor; only a genuinely
    heteroscedastic pair (the conditional spread varies across ``x_j`` bins)
    survives. Returns ``(X_aug, appended, recipes, scores)``. ``y`` is consumed
    only by the column-ranking + MI gate; recipes carry no ``y`` -> leak-safe.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"hybrid_conditional_dispersion_fe: X must be a pandas DataFrame; " f"got {type(X).__name__}")
    if num_cols is None or len(num_cols) == 0:
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    else:
        num_cols = [c for c in num_cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    if len(num_cols) < 2:
        return X, [], [], pd.DataFrame()

    if y is not None:
        from ._extra_fe_families import _top_mi_num_cols  # lazy: break parent<->sibling cycle
        num_cols = _top_mi_num_cols(X, num_cols, y, max_pair_cols)
    else:
        num_cols = list(num_cols)[: int(max_pair_cols)]
    if len(num_cols) < 2:
        return X, [], [], pd.DataFrame()

    enc_df, raw_recipes = generate_conditional_dispersion_features(
        X, num_cols, n_bins=n_bins, kinds=kinds,
    )
    if enc_df.empty:
        return X, [], [], pd.DataFrame()

    winners = list(enc_df.columns)
    if mi_gate and y is not None:
        from ._unified_fe_gate import local_mi_gate
        _gate_top_k = int(mi_gate_top_k) if mi_gate_top_k is not None and mi_gate_top_k > 0 else int(top_k)
        # DEVICE-BORN route: under STRICT-residency the enc_df matrix is the ~288 MB host->device
        # upload at this site. Rebuild the conditional-dispersion candidate matrix ON the device from the small
        # resident operand columns (the recipes carry each column's x_i/x_j/edges/bin_mean/bin_std/kind) and
        # score with the SAME resident plug-in MI - collapsing the matrix H2D. The transform is PURE-X /
        # Y-INDEPENDENT (no OOF / fold / target -> no leak surface), so the bin-code / sigma-floor / NaN-fold /
        # emission-fold STRUCTURE is bit-identical to the host; only the per-row f64 divide differs at ULP (the
        # per-bin moments are the SAME host-stored recipe constants). ``None`` (no cupy / non-strict / any GPU
        # failure) -> exact host gate.
        winners_gated: list | None = None
        try:
            from ._gpu_strict_fe import fe_gpu_device_born_dispersion_enabled
            if fe_gpu_device_born_dispersion_enabled():
                from ._extra_fe_families_dispersion_resident import local_mi_gate_dispersion_resident
                winners_gated = local_mi_gate_dispersion_resident(
                    enc_df, y, raw_X=X, recipes=raw_recipes,
                    top_k=_gate_top_k, reject_sink=reject_sink,
                )
        except Exception as e:
            logger.warning("gated winners computation failed: %s", e)
            winners_gated = None
        if winners_gated is None:
            winners = local_mi_gate(
                enc_df, y, raw_X=X,
                top_k=_gate_top_k,
                reject_sink=reject_sink,
            )
        else:
            winners = winners_gated
        # DUAL-UPLIFT GATE: a dispersion column earns its keep ONLY
        # if it carries MI BEYOND both (a) its raw source x_i and (b) its
        # Family-B mean-residual sibling x_i - E[x_i|bin(x_j)]. On homoscedastic
        # data |z| is a scaled |residual| -> no uplift over the sibling -> dropped
        # (self-limiting); a genuine heteroscedastic pair clears both. This is the
        # discriminating gate the MI floor alone cannot enforce (the floor only
        # tests "above noise", not "above the cheaper location feature").
        winners = _dual_uplift_filter(
            X, y, enc_df, winners, raw_recipes, n_bins=n_bins,
        )
    else:
        winners = winners[: int(top_k)]
    if not winners:
        return X, [], [], pd.DataFrame()

    X_aug = pd.concat([X, enc_df[winners]], axis=1)
    recipes = [
        build_conditional_dispersion_recipe(
            name=name,
            x_i=raw_recipes[name]["x_i"],
            x_j=raw_recipes[name]["x_j"],
            edges=raw_recipes[name]["edges"],
            bin_mean=raw_recipes[name]["bin_mean"],
            bin_std=raw_recipes[name]["bin_std"],
            global_mean=raw_recipes[name]["global_mean"],
            global_std=raw_recipes[name]["global_std"],
            kind=raw_recipes[name]["kind"],
        )
        for name in winners
    ]
    return X_aug, winners, recipes, enc_df
