"""Layer 67: Distance correlation (dCor) ranking for hybrid orth-poly FE.

Why this layer
--------------

Layer 21's plug-in MI estimator, Layer 65 (KSG k-NN), and Layer 66 (copula MI) all share one weakness: they are MI estimators - they all attempt to estimate the
same quantity (continuous mutual information), differ only in HOW they estimate it. Distance correlation (Szekely-Rizzo 2007) is a genuinely DIFFERENT
dependence measure: it is constructed from the U-centred distance matrices of ``x`` and ``y`` and equals zero if and only if the two variables are INDEPENDENT -
the universal independence guarantee that Pearson lacks (Pearson can be zero on non-monotone signals like ``y = x ^ 2``).

For an orth-poly engineered column ``He_2(x) = x ^ 2 - 1``, dCor against a target ``y = sign(x ^ 2 > 1)`` materialises a large dependence value while Pearson
collapses to zero (the engineered column is a symmetric function of x; positive and negative tails contribute equally to ``y``). The plug-in MI estimator on the
same pair has the heavy-tail / binning weakness Layer 66 was built to address. dCor is binning-FREE: every pair of observations contributes to the centred
distance matrices, so sub-bin structure is preserved.

Cost / sample-size constraint
-----------------------------

dCor is constructed from the FULL ``n x n`` distance matrices. Naive implementation is ``O(n^2)`` time and memory; ``n = 500`` fits in 2 MB per matrix and runs
in under 50 ms on a modern laptop. Beyond ``n = 500`` the per-feature cost starts to dominate; this module caps the working sample at ``n_sample = 500`` via
deterministic random subsampling - the dCor estimator is asymptotically consistent and 500 samples are enough for the dependence test to discriminate signal
from noise at the typical SNR seen by Layer 21's downstream gates.

Layer 67 vs Layers 65 / 66
--------------------------

* Layer 65 (KSG): MI estimator, distance-based, good on smooth signals.
* Layer 66 (copula MI): MI estimator, rank-based, good on heavy-tailed marginals.
* Layer 67 (this, dCor): NON-MI dependence measure. Zero iff independent on ANY relationship (monotone, non-monotone, non-functional). Excels on non-monotone,
  non-functional, oscillatory dependencies where MI estimators converge slowly (sample-complexity gap).

The three are COMPLEMENTARY - a user can opt into all three and take the union of winners as a robust shortlist.

Recipe replay
-------------

Each emitted column is backed by an ``orth_univariate`` recipe - the SAME kind Layer 21 uses - because the engineered VALUES are bit-equal to Layer 21; only the
SCORING (and therefore the selection) changes.

NOT wired into ``MRMR.fit`` by default - opt-in via ``fe_hybrid_orth_dcor_enable=True``.
"""
from __future__ import annotations

from ._basis_name_codes import BASIS_NAME_CODES, CODE_TO_BASIS, source_of_engineered_name, split_engineered_name

import logging
from typing import Optional, Sequence

from numba import njit
import numpy as np

from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from ._orthogonal_univariate_fe import generate_univariate_basis_features
from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._lazy_host_codes import length_of
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "distance_correlation",
    "score_features_by_dcor_uplift",
    "hybrid_orth_mi_dcor_fe",
    "hybrid_orth_mi_dcor_fe_with_recipes",
]

def _u_centered_distance_matrix(z: np.ndarray) -> np.ndarray:
    """Build the V-centred (double-centred, biased V-statistic) Euclidean distance matrix used by the Szekely-Rizzo dCor estimator.

    Given a 1-D array ``z`` of length ``n``, returns the ``n x n`` matrix ``A`` with entries ``a_ij - a_i. - a_.j + a_..`` where
    ``a_ij = |z_i - z_j|``. The double centring is what makes ``mean(A * B)``
    a covariance-like measure: for independent ``z`` and ``w``
    ``mean(A * B)`` tends to 0 as n grows but is not exactly 0 at finite n (V-statistic bias; no U-centring).
    """
    # Intentional float64: the double-centred m x m sums lose precision in float32 (the batch kernel builds its x side in double too); a float32 matrix here made the
    # per-column dCor differ from the batched one in the 5th-6th digit (test_auto_scorer_bootstrap_batch_equivalence)
    arr = np.asarray(z, dtype=np.float64).ravel()  # Intentional float64: the distance correlation is computed in double
    # Pairwise absolute differences - the 1-D Euclidean distance.
    a = np.abs(arr[:, None] - arr[None, :])
    row_mean = a.mean(axis=1, keepdims=True)
    col_mean = a.mean(axis=0, keepdims=True)
    grand_mean = a.mean()
    return np.asarray(a - row_mean - col_mean + grand_mean)

@njit(cache=True, nogil=True)
def _dcor_columns_kernel(xs: np.ndarray, b: np.ndarray, dcov2: np.ndarray, dvar2_x: np.ndarray) -> None:
    """``dcov2[j] = mean(A_j * B)`` and ``dvar2_x[j] = mean(A_j * A_j)`` for the double-centred distance matrix ``A_j`` of every row ``xs[j]``, without building ``A_j``.

    ``B`` is double centred, so its row sums vanish and ``sum(A * B) = sum(a * B)`` for the raw distances ``a``; and ``sum(A * A) = sum(a * a) - 2 m sum(r_i^2) + m^2 g^2`` with the row means ``r_i``
    and grand mean ``g`` of ``a``. One pass over the ``m x m`` distances per column replaces the five full-matrix passes of the dense form (the same quantities up to rounding).
    """
    k, m = xs.shape
    for j in range(k):
        x = xs[j]
        total = 0.0
        sq = 0.0
        cross = 0.0
        sum_r2 = 0.0
        for i in range(m):
            row = 0.0
            xi = x[i]
            for q in range(m):
                d = abs(xi - x[q])
                row += d
                sq += d * d
                cross += d * b[i, q]
            total += row
            sum_r2 += (row / m) * (row / m)
        g = total / (m * m)
        dcov2[j] = cross / (m * m)
        # moment-ok: every term is built from distances |xi - xq|, differences taken before any squaring, so the sums are translation-invariant and carry no offset to cancel
        dvar2_x[j] = (sq - 2.0 * m * sum_r2 + m * m * g * g) / (m * m)  # moment-ok: see above


def _subsample_indices(
    n: int, n_sample: int, random_state: int,
) -> np.ndarray:
    """Deterministic random subsample of ``min(n, n_sample)`` indices.

    Returns ``np.arange(n)`` when ``n <= n_sample`` (no work needed); else a sorted random permutation of ``n_sample`` indices to keep the relative ordering of the
    subsample consistent across paired calls.
    """
    if n_sample <= 0 or n <= int(n_sample):
        return np.arange(n)
    rng = np.random.default_rng(int(random_state))
    idx = rng.choice(n, size=int(n_sample), replace=False)
    idx.sort()
    return idx

def distance_correlation(
    x: np.ndarray, y: np.ndarray, *,
    n_sample: int = 500, random_state: int = 0,
) -> float:
    """Szekely-Rizzo distance correlation between two 1-D arrays.

    ``dCor(X, Y) = sqrt( dCov^2(X, Y) / sqrt(dVar^2(X) * dVar^2(Y)) )`` where ``dCov^2 = mean(A * B)``, ``dVar^2(X) = mean(A * A)``, ``dVar^2(Y) = mean(B * B)``,
    and ``A`` / ``B`` are the V-centred (biased, ``a_ij - a_i. - a_.j + a_..``) Euclidean distance matrices of ``x`` / ``y``.

    Key properties (Szekely-Rizzo 2007):

    * Population ``dCor(X, Y) == 0`` iff ``X`` and ``Y`` are INDEPENDENT (this is the headline property - Pearson lacks this iff guarantee). The finite-sample
      V-statistic value is NOT exactly 0 under independence, so do not use 0 as a null.
    * ``0 <= dCor(X, Y) <= 1``.
    * Symmetric: ``dCor(X, Y) == dCor(Y, X)``.
    * Detects ANY relationship (monotone, non-monotone, non-functional), not just linear / monotone like Pearson / Spearman.

    Parameters
    ----------
    x, y : array-like (n,)
        Any numeric arrays of identical length.
    n_sample : int
        Cap on the working sample size. Naive dCor is ``O(n^2)`` memory; ``n_sample = 500`` keeps the per-pair distance matrices at 2 MB each (double precision). When
        ``n > n_sample`` a deterministic random subsample is drawn; the dCor estimator is asymptotically consistent and 500 samples are sufficient at the typical SNR
        seen by Layer 21's downstream gates.
    random_state : int
        Seed for the deterministic subsample. Ignored when ``n <= n_sample``.
    """
    # Intentional float64: both sides are read in double, as the distance matrices are built: rounding only x to float32 made dCor(x, y) != dCor(y, x)
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    # Intentional float64: target labels kept f64 (exact binning / comparison contract)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.shape[0] != y_arr.shape[0]:
        raise ValueError(f"distance_correlation: x has {x_arr.shape[0]} rows, " f"y has {y_arr.shape[0]}; row alignment required.")
    # Mask non-finite pairwise BEFORE subsampling/distance computation. A NaN left in produces NaN distances that poison every row/col mean and the grand mean of the
    # U-centred matrix, yielding a NaN (or, worse, a finite but meaningless) dCor. Drop non-finite rows so the estimate is honest.
    finite = np.isfinite(x_arr) & np.isfinite(y_arr)
    if not finite.all():
        x_arr = x_arr[finite]
        y_arr = y_arr[finite]
    n = x_arr.shape[0]
    if n < 2:
        return 0.0
    idx = _subsample_indices(n, int(n_sample), int(random_state))
    xs = x_arr[idx]
    ys = y_arr[idx]
    A = _u_centered_distance_matrix(xs)
    B = _u_centered_distance_matrix(ys)
    dcov2 = float(np.mean(A * B))
    dvar2_x = float(np.mean(A * A))
    dvar2_y = float(np.mean(B * B))
    denom = dvar2_x * dvar2_y
    # A non-finite denom (all-NaN/inf column -> NaN distance matrix) makes `denom <= 0` False, so a NaN dCor would otherwise escape into the ranking. Guard explicitly.
    if not np.isfinite(denom) or denom <= 0.0:
        # Constant / degenerate column - no dispersion -> by convention dCor = 0.
        return 0.0
    if not np.isfinite(dcov2):
        return 0.0
    # Numerical floor: tiny negative dcov2 can arise from float roundoff on very-near-independent pairs (the U-centring leaves a tail of cancelling terms). Clamp
    # before the sqrt to keep the output real.
    if dcov2 < 0.0:
        dcov2 = 0.0
    return float(np.sqrt(dcov2 / np.sqrt(denom)))

def _dcor_y_side_prep(y: np.ndarray, n_total: int, *, n_sample: int, random_state: int) -> tuple:
    """Compute the y-ONLY dependence primitive :func:`_dcor_batch` needs (subsample index set + the y-side U-centered distance matrix + its variance), factored out so
    a caller scoring BOTH a raw-baseline batch and an engineered-matrix batch against the SAME ``(y, n_sample, random_state)`` can build it once and thread it into
    both ``_dcor_batch`` calls via the ``y_side`` param, instead of each call rebuilding the identical y-side distance matrix.
    """
    # Intentional float64: target labels kept f64 (exact binning / comparison contract)
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    idx = _subsample_indices(n_total, int(n_sample), int(random_state))
    ys = y_arr[idx]
    B = _u_centered_distance_matrix(ys)
    dvar2_y = float(np.mean(B * B))
    return (idx, B, dvar2_y)

def _dcor_batch(
    X: np.ndarray, y: np.ndarray, *,
    n_sample: int = 500, random_state: int = 0,
    y_side: Optional[tuple] = None,
    device_block: "object | None" = None,
) -> np.ndarray:
    """Per-column dCor(X[:, j]; y).

    Returns shape ``(n_features,)``. Uses the SAME subsample index set for every column so that ``dCor`` values are comparable across features (independent
    subsamples would inject variance from the sampling itself into the cross-column ranking).

    ``y_side``: an optional precomputed ``(idx, B, dvar2_y)`` tuple from
    :func:`_dcor_y_side_prep` - pass it to skip rebuilding the y-side U-centered distance matrix when the
    caller already built it for an identical ``(y, n_sample, random_state)``. ``None`` (default) preserves the exact self-contained behavior.

    ``device_block``: the same columns resident on the device as a ``(n_features, n_rows)`` block (the bootstrap resample of the auto scorer). With the device kernel the
    subsample rows are cut from it on the device and widened to double there (the values of the host gather, exactly), so the host gather and its upload are skipped.
    """
    # the cast to double runs on the ``n_sample`` gathered rows below, not here: a whole-matrix cast was 458 MB at 30000 x 2000 for the 500 rows it read (and ran out of host RAM in the fit);
    # an element casts to the same double before or after the gather
    X_arr = np.asarray(X)
    if X_arr.dtype.kind not in "fiub":
        X_arr = X_arr.astype(np.float64)  # Intentional float64: an object/other array is converted as before
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    n = X_arr.shape[0]
    if y_side is not None:
        idx, B, dvar2_y = y_side
    else:
        idx, B, dvar2_y = _dcor_y_side_prep(y, n, n_sample=n_sample, random_state=random_state)
    # Intentional float64: accumulator kept f64 (statistic / count sums need full precision)
    out = np.empty(X_arr.shape[1], dtype=np.float64)
    dcov2_all = np.empty(X_arr.shape[1], dtype=np.float64)  # Intentional float64: accumulator vector
    dvar2_all = np.empty(X_arr.shape[1], dtype=np.float64)  # Intentional float64: accumulator vector
    from ._dcor_gpu import dcor_backend, dcor_columns_gpu, subsample_rows_device

    on_device = dcor_backend(len(idx), int(X_arr.shape[1])) == "device"
    _dev = None
    if on_device and device_block is not None:
        xs_d = subsample_rows_device(device_block, idx, np.float64)  # Intentional float64: the kernel accumulates m x m sums
        _dev = dcor_columns_gpu(xs_d, B) if xs_d is not None else None
    xs_all = None
    if _dev is None:
        xs_all = np.ascontiguousarray(X_arr[idx].T, dtype=np.float64)  # Intentional float64: the kernel accumulates m x m sums; a float32 cast quantises columns with a large offset before the distances are taken
        _dev = dcor_columns_gpu(xs_all, B) if on_device else None
    if _dev is not None:
        dcov2_all, dvar2_all = _dev
    else:
        _dcor_columns_kernel(xs_all, np.ascontiguousarray(B, dtype=np.float64), dcov2_all, dvar2_all)  # Intentional float64: the kernel accumulates m x m sums
    for j in range(X_arr.shape[1]):
        dvar2_x = float(dvar2_all[j])
        dcov2 = float(dcov2_all[j])
        denom = dvar2_x * dvar2_y
        # A non-finite denom (all-NaN/inf column) makes `denom <= 0` False, so a NaN score would otherwise escape and sort to the top; guard explicitly.
        if not np.isfinite(denom) or denom <= 0.0 or not np.isfinite(dcov2):
            out[j] = 0.0
            continue
        if dcov2 < 0.0:
            dcov2 = 0.0
        out[j] = float(np.sqrt(dcov2 / np.sqrt(denom)))
    return out

def score_features_by_dcor_uplift(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_sample: int = 500,
    random_state: int = 0,
) -> pd.DataFrame:
    """dCor variant of :func:`score_features_by_mi_uplift`.

    Parameters
    ----------
    raw_X : DataFrame
        Original source columns (used to compute the per-source baseline ``dCor(source; y)``). Positionally aligned with ``y``.
    engineered_X : DataFrame
        Output of :func:`generate_univariate_basis_features`. Column names must carry the ``"{source}__{basis_code}{degree}"`` suffix so the baseline can be looked up
        by source.
    y : array-like (n,)
        Target. dCor handles continuous and discrete y uniformly - the distance matrix on a discrete y collapses to the class-indicator
        block structure (``|y_i - y_j| == 0`` within a class, ``> 0``
        across classes), which is the correct dependence-test construction.
    n_sample : int
        Cap on the working sample. See :func:`distance_correlation`.
    random_state : int
        Subsample seed; held constant across the per-source baseline and the per-engineered-col scoring so the uplift ratio is computed on the same rows.

    Returns
    -------
    DataFrame with columns ``[engineered_col, source_col, baseline_mi, engineered_mi, uplift]`` sorted by ``uplift`` descending. Column names use ``baseline_mi`` /
    ``engineered_mi`` for downstream consistency with Layers 21 / 65 / 66; the VALUES are dCor (not MI) but the ranking semantics are identical (higher = better).
    """
    if len(raw_X) != len(engineered_X):
        raise ValueError(
            f"score_features_by_dcor_uplift: raw_X has {len(raw_X)} rows " f"but engineered_X has {len(engineered_X)}; positional row " f"alignment required."
        )
    if len(raw_X) != length_of(y):
        raise ValueError(f"score_features_by_dcor_uplift: raw_X has {len(raw_X)} rows " f"but y has {length_of(y)}; positional row alignment " f"required.")
    y_arr = np.asarray(y).ravel()
    raw_cols = list(raw_X.columns)
    if engineered_X.empty:
        return pd.DataFrame(columns=[
            "engineered_col", "source_col", "baseline_mi",
            "engineered_mi", "uplift",
        ])
    # f64 kept: distance/kernel-Gram stability (f32 sums lose precision here) - NOT routed through _crit_np_dtype. y-side dependence primitive (U-centered distance
    # matrix + its variance) depends only on (y, n_sample, random_state) - IDENTICAL for the raw-baseline batch below and the engineered-matrix batch right after it.
    # Build it ONCE and thread it into both _dcor_batch calls.
    _y_side = _dcor_y_side_prep(y_arr, len(raw_X), n_sample=int(n_sample), random_state=int(random_state))
    from ._orthogonal_univariate_fe._orth_scoring_memo import cached_column_values

    def _batch(mat: np.ndarray) -> np.ndarray:
        """dCor of every column of ``mat`` on the shared subsample."""
        return _dcor_batch(mat, y_arr, n_sample=int(n_sample), random_state=int(random_state), y_side=_y_side)

    # Per-column values from the fit-scoped memo (one seeded subsample for every column, so a column's dCor does not depend on its batch): the ensemble / auto
    # scorers score the same raw and engineered columns.
    _params = (int(n_sample), int(random_state))
    raw_mi = cached_column_values(raw_X.to_numpy(dtype=np.float64), y_arr, scorer="dcor", params=_params, batch=_batch)  # Intentional float64: distances at double
    raw_mi_map = dict(zip(raw_cols, raw_mi.tolist()))
    eng_mi = cached_column_values(engineered_X.to_numpy(dtype=np.float64), y_arr, scorer="dcor", params=_params, batch=_batch)  # Intentional float64: distances at double
    rows = []
    for j, eng_name in enumerate(engineered_X.columns):
        source = source_of_engineered_name(eng_name)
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

def hybrid_orth_mi_dcor_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    n_sample: int = 500,
    random_state: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """dCor variant of :func:`hybrid_orth_mi_fe`.

    Replaces the plug-in quantile-binned MI estimator with the Szekely-Rizzo distance correlation and applies the same two-gate selection as Layer 21: (1) uplift >=
    ``min_uplift``, (2) engineered_mi >= ``min_abs_mi_frac * max(raw_baseline_mi)``, then top-K by uplift.

    The non-monotone win: dCor scores a HE_2(x) = x^2 - 1 column against a ``y = sign(x^2 > 1)`` target as a strongly-dependent pair, while Pearson and even the
    plug-in MI on a coarse binning can miss it. Distance correlation's universal iff-independence guarantee is what makes this rank reliably.

    Returns
    -------
    (X_augmented, scores)
        X_augmented : ``X`` with the dCor-ranked top-K winners appended.
        scores : the full dCor ranking DataFrame (winners + rejects).
    """
    engineered = generate_univariate_basis_features(
        X, cols=cols, degrees=degrees, basis=basis, y=y,
    )
    if engineered.empty:
        return X, pd.DataFrame(columns=[
            "engineered_col", "source_col", "baseline_mi",
            "engineered_mi", "uplift",
        ])
    raw_X = X[[
        c for c in (cols or X.columns)
        if c in X.columns and pd.api.types.is_numeric_dtype(X[c])
    ]]
    scores = score_features_by_dcor_uplift(
        raw_X, engineered, y,
        n_sample=int(n_sample), random_state=int(random_state),
    )
    if scores.empty:
        return X, scores
    # Two-gate selection identical to Layers 65 / 66 for cross-layer parity.
    raw_baselines = scores["baseline_mi"].to_numpy()
    max_raw_baseline = float(raw_baselines.max()) if raw_baselines.size else 0.0
    legacy_floor = float(min_abs_mi_frac) * max(0.0, max_raw_baseline)
    if raw_baselines.size >= 4:
        med = float(np.median(raw_baselines))
        mad = float(np.median(np.abs(raw_baselines - med)))
        noise_floor = med + 3.5 * 1.4826 * mad
    else:
        noise_floor = 0.0
    eng_mis = scores["engineered_mi"].to_numpy()
    if eng_mis.size >= 4:
        med_e = float(np.median(eng_mis))
        mad_e = float(np.median(np.abs(eng_mis - med_e)))
        eng_noise_floor = med_e + 3.5 * 1.4826 * mad_e
    else:
        eng_noise_floor = 0.0
    abs_floor = max(legacy_floor, noise_floor, eng_noise_floor)
    qualified = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] >= abs_floor)]
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    X_aug = pd.concat([X, engineered[keep]], axis=1) if keep else X.copy(deep=False)
    return X_aug, scores

@fe_timed("orth_mi_dcor")
def hybrid_orth_mi_dcor_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    basis: str = "auto",
    top_k: int = 5,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    n_sample: int = 500,
    random_state: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`hybrid_orth_mi_dcor_fe` plus a list of ``orth_univariate`` recipes - one per appended column - so that ``MRMR.transform`` can recompute each
    engineered column on test data without re-running the dCor ranking.

    Recipes are byte-identical to Layer 21 because the engineered VALUES are byte-identical - only the SCORING (and therefore the selection) differs.
    """
    from .engineered_recipes import build_orth_univariate_recipe
    from ._orthogonal_univariate_fe import _evaluate_basis_column

    X_aug, scores = hybrid_orth_mi_dcor_fe(
        X, y,
        cols=cols, degrees=degrees, basis=basis,
        top_k=top_k, min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        n_sample=int(n_sample), random_state=int(random_state),
    )
    appended = [c for c in X_aug.columns if c not in X.columns]
    recipes = []
    code_to_basis = CODE_TO_BASIS
    for name in appended:
        if "__" not in name:
            continue
        src, suffix = split_engineered_name(name)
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
                logger,
                "orth_dcor_fe_cannot_parse_basis_degree",
                logging.WARNING,
                "hybrid_orth_mi_dcor_fe_with_recipes: cannot parse " "basis/degree from column name %r; skipping recipe build.",
                name,
            )
            continue
        # freeze the fit-time basis-preprocess params (mirrors the canonical Layer-21 hybrid_orth_mi_fe_with_recipes fix); recomputing on the FULL fit-time source column
        # is safe/exact - it reproduces, not refits, the fit-time params.
        _pp = None
        try:
            _col_full = np.asarray(X[src].to_numpy(), dtype=np.float64)  # Intentional float64: the params the replay applies must be the ones the fit-time values used (float64 basis axis)
            _, _pp = _evaluate_basis_column(_col_full, chosen_basis, int(chosen_degree), return_params=True)
        except Exception as exc:
            # Was a bare except with zero logging, silently reverting this column to the pre-B-17 refit-at-replay behaviour on any exception (including a genuine programming
            # bug), with no diagnostic trace.
            log_throttle(logger, "orthogonal_dcor_fe.hot_loop_warning", logging.WARNING, "failed to freeze fit-time basis preprocess_params (falling back to refit-at-replay): %r", exc)
            _pp = None
        recipes.append(build_orth_univariate_recipe(
            name=name, src_name=src,
            basis=chosen_basis, degree=chosen_degree,
            preprocess_params=_pp,
        ))
    return X_aug, scores, recipes
