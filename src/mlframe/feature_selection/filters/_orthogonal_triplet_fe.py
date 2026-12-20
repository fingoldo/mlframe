"""Layer 56: TRI-PRODUCT cross-basis FE.

Extends the Layer 22 pair-cross-basis path to triplets:
``basis_a(x_i) * basis_b(x_j) * basis_c(x_k)``.

Why triplets matter
-------------------

The pair path (``He_a(z_i) * He_b(z_j)``) captures XOR / saddle / circle and every other bilinear interaction. But many real-world signals are genuinely 3-way:
``volume = price * quantity * count``, ``revenue_anomaly = sign(margin * units * region_flag)``, the 3-way XOR ``y = sign(x_1 * x_2 * x_3)`` that no pairwise
term can resolve.

For 3-way XOR the marginal MI of each pair-cross-basis term is exactly zero (the third variable acts as a balanced randomiser); only the ``He_1 * He_1 * He_1``
triplet carries signal. The pair path misses it completely; this module emits exactly that cell.

Cost guard
----------

Triplet enumeration is O(p^3 * deg^3). Two safety knobs:

1. ``seed_count`` (caller-level): rank source columns by univariate MI first, keep the top-N, enumerate triplets only from that subset. At seed_count=4 we get
   C(4,3)=4 triplets * deg^3 cells, which is bounded regardless of input width.

2. Default ``max_degree=1`` in the MRMR ctor wiring. ``He_1 * He_1 * He_1`` IS the dominant 3-way interaction signal for nearly every triplet target the
   literature pins; max_degree>=2 multiplies the cell count by 8 for marginal MI lift on synthetic 3-way XOR / volume targets.

Recipe parity
-------------

Each appended triplet column is backed by an ``orth_triplet_cross`` ``EngineeredRecipe`` so ``MRMR.transform`` replays it deterministically from the source
columns alone (no y reference).
"""

from __future__ import annotations

import logging
import math
import os
import zlib
from typing import Optional, cast
from collections.abc import Sequence

import numpy as np
from ._fe_frame_ops import fe_frame_from_columns

from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe._numba_parallel_guard import parallel_kernel_entry
from numba import njit, prange

from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from mlframe.utils.log_throttle import log_throttle
from .hermite_fe import basis_route_by_moments
from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES as _POLY_BASES
from ._orthogonal_shared import coerce_y_classif, leg_eng_col_name, mean_fill_nonfinite
from ._cmi_strata_njit import permutation_seed, permutation_sources_chunk, strata_layout, stratified_cmi, stratified_cmi_null
from ._cmi_strata_tables_njit import StratifiedNull
from ._internals import dense_codes
from ._orthogonal_univariate_fe import (
    _evaluate_basis_column,
    _mi_classif_batch,
    mi_classif_batch_chunked,
    _BASIS_CODE,
    hybrid_orth_mi_fe,
    cached_raw_mi_baseline,
)
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

logger = logging.getLogger(__name__)

__all__ = [
    "generate_triplet_cross_basis_features",
    "score_triplet_cross_basis_by_mi_uplift",
    "hybrid_orth_mi_triplet_fe",
    "hybrid_orth_mi_triplet_fe_with_recipes",
]


def _triplet_eng_col_name(
    col_i: str,
    col_j: str,
    col_k: str,
    basis: str,
    deg_a: int,
    deg_b: int,
    deg_c: int,
) -> str:
    """Stable naming: ``"{col_i}*{col_j}*{col_k}__He{a}_He{b}_He{c}"``.

    Mirrors the Layer 22 pair-naming convention with a third leg. The basis code is the leg-1 basis even when the auto router picks different bases for the other
    legs; downstream parsing recovers the per-leg basis via the recipe's ``extra`` dict, not via the name.
    """
    return leg_eng_col_name((col_i, col_j, col_k), _BASIS_CODE.get(basis, basis), (deg_a, deg_b, deg_c))


def _triplet_leg(leg_cache: dict, X: pd.DataFrame, col: str, basis: str) -> tuple:
    """``(mean-filled private double-precision copy of X[col], its basis)`` for one triplet leg, memoised in ``leg_cache`` for the whole call: a column recurs in many triplets, the copy is never
    written after the fill and the routed basis depends on the column only."""
    hit = leg_cache.get(col)
    if hit is None:
        x = np.array(X[col].to_numpy(), dtype=np.float64)  # Intentional float64: the basis axis must match the recipe replay, which is float64
        mean_fill_nonfinite(x)
        hit = leg_cache[col] = (x, basis_route_by_moments(x) if basis == "auto" else basis)
    return hit


def _triplet_cross_products(x_i, x_j, x_k, col_i, col_j, col_k, basis_i, basis_j, basis_k, min_d, max_d, cache, out_cols) -> None:
    """Multiply every triple of basis columns of the three legs over the degree range, memoising each basis column; a failing product is logged and skipped."""
    # A 3-way basis product is strictly more overflow-prone than the pair-cross 2-way product; suppress the resulting numpy RuntimeWarnings and scrub the product
    # below rather than leaving a non-finite value to surface as a silent NaN downstream (mirrors generate_pair_cross_basis_features).
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for deg_a in range(min_d, max_d + 1):
            for deg_b in range(min_d, max_d + 1):
                for deg_c in range(min_d, max_d + 1):
                    if deg_a == 0 and deg_b == 0 and deg_c == 0:
                        continue
                    try:
                        key_a = (col_i, deg_a, basis_i)
                        if key_a not in cache:
                            cache[key_a] = _evaluate_basis_column(x_i, basis_i, deg_a)
                        h_a = cache[key_a]
                        key_b = (col_j, deg_b, basis_j)
                        if key_b not in cache:
                            cache[key_b] = _evaluate_basis_column(x_j, basis_j, deg_b)
                        h_b = cache[key_b]
                        key_c = (col_k, deg_c, basis_k)
                        if key_c not in cache:
                            cache[key_c] = _evaluate_basis_column(x_k, basis_k, deg_c)
                        h_c = cache[key_c]
                        # Use leg-1 basis code for the name; per-leg basis round-trips via the recipe (Layer 22 same trick).
                        name = _triplet_eng_col_name(
                            col_i,
                            col_j,
                            col_k,
                            basis_i,
                            deg_a,
                            deg_b,
                            deg_c,
                        )
                        out_cols[name] = np.nan_to_num(h_a * h_b * h_c, nan=0.0, posinf=0.0, neginf=0.0)
                    except Exception as exc:
                        log_throttle(
                            logger,
                            "triplet_basis_eval_raised",
                            logging.WARNING,
                            "generate_triplet_cross_basis_features: basis=%r/%r/%r deg=%d/%d/%d on triplet (%r,%r,%r) raised %r; skipping",
                            basis_i,
                            basis_j,
                            basis_k,
                            deg_a,
                            deg_b,
                            deg_c,
                            col_i,
                            col_j,
                            col_k,
                            exc,
                        )
                        continue


@fe_timed("triplet_cross_basis")
def generate_triplet_cross_basis_features(
    X: pd.DataFrame,
    triplets: Sequence[tuple[str, str, str]],
    *,
    max_degree: int = 1,
    basis: str = "auto",
    min_degree: int = 1,
) -> pd.DataFrame:
    """For each (col_i, col_j, col_k) triplet and each (deg_a, deg_b, deg_c) in [min_degree..max_degree]^3, emit ``basis_a(x_i) * basis_b(x_j) * basis_c(x_k)`` as a
    new column.

    Parameters
    ----------
    X : DataFrame
        Source frame. All three legs of every triplet must be numeric.
    triplets : sequence of (col_i, col_j, col_k)
        Column triplets to expand. Multiplication is commutative; pass each unordered triplet once. Self-triplets (any two legs equal) are skipped.
    max_degree : int
        Maximum degree per leg. Default 1: ``He_1 * He_1 * He_1`` captures 3-way XOR / volume / 3-way product signals which is the dominant family of 3-way
        interactions. max_degree=2 emits 2^3=8 cells per triplet; rarely worth the combinatorial blowup on synthetic targets, may help on curved 3-way manifolds.
    basis : {'auto', 'hermite', 'legendre', 'chebyshev', 'laguerre'}
        Routed per-column via ``basis_route_by_moments`` when ``'auto'``.
    min_degree : int
        Minimum degree per leg. Default 1 - degree 0 produces a leg equal to the constant, collapsing the triplet to a pair which is already covered by Layer 22.

    Returns
    -------
    DataFrame of triplet-cross-basis columns.
    """
    if not triplets:
        return pd.DataFrame(index=X.index)
    cache: dict[tuple[str, int, str], np.ndarray] = {}
    leg_cache: dict = {}
    out_cols: dict = {}
    max_d = int(max_degree)
    min_d = max(0, int(min_degree))
    for triplet in triplets:
        if len(triplet) != 3:
            continue
        col_i, col_j, col_k = triplet
        # Skip degenerate triplets where any two legs alias the same column.
        if col_i == col_j or col_i == col_k or col_j == col_k:
            continue
        if col_i not in X.columns or col_j not in X.columns or col_k not in X.columns:
            log_throttle(
                logger,
                "triplet_missing_column",
                logging.WARNING,
                "generate_triplet_cross_basis_features: missing column in (%r,%r,%r); skipping",
                col_i,
                col_j,
                col_k,
            )
            continue
        if not (pd.api.types.is_numeric_dtype(X[col_i]) and pd.api.types.is_numeric_dtype(X[col_j]) and pd.api.types.is_numeric_dtype(X[col_k])):
            continue
        x_i, basis_i = _triplet_leg(leg_cache, X, col_i, basis)
        x_j, basis_j = _triplet_leg(leg_cache, X, col_j, basis)
        x_k, basis_k = _triplet_leg(leg_cache, X, col_k, basis)
        if basis_i not in _POLY_BASES or basis_j not in _POLY_BASES or basis_k not in _POLY_BASES:
            log_throttle(
                logger,
                "triplet_unknown_basis",
                logging.WARNING,
                "generate_triplet_cross_basis_features: unknown basis %r/%r/%r for triplet (%r,%r,%r); skipping",
                basis_i,
                basis_j,
                basis_k,
                col_i,
                col_j,
                col_k,
            )
            continue
        _triplet_cross_products(x_i, x_j, x_k, col_i, col_j, col_k, basis_i, basis_j, basis_k, min_d, max_d, cache, out_cols)
    return fe_frame_from_columns(out_cols, X.index)


_TRIPLET_CMI_COLS = [
    "engineered_col",
    "source_col_i",
    "source_col_j",
    "source_col_k",
    "best_leg",
    "conditional_mi",
    "null_conditional_mi",
    "cmi_gain",
    "leg_gain",
]
_TRIPLET_SCORE_EMPTY_COLS = [
    "engineered_col",
    "source_col_i",
    "source_col_j",
    "source_col_k",
    "baseline_mi_i",
    "baseline_mi_j",
    "baseline_mi_k",
    "baseline_mi",
    "engineered_mi",
    "uplift",
]


def _triplet_device_col_specs(eng_columns, raw_cols):
    """Build per-column device leg specs aligned 1:1 with ``eng_columns`` for the triplet family (3 legs),
    recovering ``(col, degree)`` per leg from each ``"{i}*{j}*{k}__{a}_{b}_{c}"`` name. Returns ``None`` if ANY
    column does not resolve to exactly three legs (the device matrix must align 1:1 with the host columns)."""
    from ._orthogonal_univariate_fe._gpu_resident_cross_basis import _parse_code_deg

    specs = []
    raw_set = set(raw_cols)
    for name in eng_columns:
        head = name.rsplit("__", 1)[0] if "__" in name else name
        legs = head.split("*")
        if len(legs) != 3 or any(leg not in raw_set for leg in legs):
            return None
        try:
            suffix = name.rsplit("__", 1)[1]
            parts = suffix.split("_")
        except (ValueError, IndexError) as _exc:
            logger.debug("_triplet_device_col_specs fell back to its default after %s", type(_exc).__name__)
            return None
        if len(parts) != 3:
            return None
        degs = [_parse_code_deg(p) for p in parts]
        if any(d is None for d in degs):
            return None
        specs.append({"legs": [(legs[i], degs[i]) for i in range(3)]})
    return specs


from ._grouped_quantile_fe import _sorted_linear_quantiles


def _quantile_codes(values, nbins: int) -> np.ndarray:
    """Quantile-bin a numeric column into integer codes (ties resolved by the bin edges, NaN mapped to its own code)."""
    v = np.asarray(values, dtype=_crit_np_dtype())
    finite = np.isfinite(v)
    codes = np.full(v.shape[0], nbins, dtype=np.int64)
    if finite.any():
        fv = v[finite]
        sv = np.sort(fv)  # one sort serves the distinct count, the exact levels and the quantile edges
        first = np.empty(sv.size, dtype=bool)
        first[0] = True
        np.not_equal(sv[1:], sv[:-1], out=first[1:])
        if int(first.sum()) <= nbins:
            # Few distinct values: exact codes. Quantile edges would merge a rare level into its neighbour.
            codes[finite] = np.searchsorted(sv[first], fv)
        else:
            edges = np.unique(_sorted_linear_quantiles(sv, np.linspace(0.0, 1.0, nbins + 1)[1:-1].tolist()))
            codes[finite] = np.searchsorted(edges, fv, side="right")
    return codes


def _codes_of_columns(X: pd.DataFrame, names: Sequence[str], nbins: int) -> dict:
    """``{name: _quantile_codes(X[name] in the criterion dtype, nbins)}``: on the device for many columns of a frame the store holds (one radix order-statistics pass
    instead of a sort per column, the same codes), else on the host, the columns in parallel on the edge pool."""
    from ._quantile_codes_columns_device import quantile_codes_columns

    names = list(names)
    got = quantile_codes_columns(X, names, int(nbins))
    if got is not None:
        return got
    from ._edge_pool import map_on_edge_pool

    return dict(zip(names, map_on_edge_pool(lambda c: _quantile_codes(X[c].to_numpy(dtype=_crit_np_dtype()), nbins), names)))


def _stratified_cmi(x_codes: np.ndarray, y_codes: np.ndarray, s_codes: np.ndarray) -> float:
    """Plug-in I(x; y | s) summed over the strata of s, skipping strata below 30 rows."""
    return float(stratified_cmi(*_dense_codes(x_codes, y_codes, s_codes), _MIN_STRATUM_ROWS))


def _dense_codes(x_codes, y_codes, s_codes):
    """The three code vectors as contiguous int64 arrays with non-negative labels (labels are renumbered, which MI does not see)."""
    return tuple(dense_codes(c) for c in (x_codes, y_codes, s_codes))


_MIN_STRATUM_ROWS = 30


def _warn_if_no_usable_stratum(strata: np.ndarray, eng_name: str) -> None:
    """Say so when every stratum of the strongest leg is below the row floor: the conditional MI is then exactly 0 and the candidate cannot win."""
    counts = np.bincount(np.unique(np.asarray(strata), return_inverse=True)[1].ravel())
    if counts.max(initial=0) < _MIN_STRATUM_ROWS:
        log_throttle(
            logger,
            "triplet_cmi_no_usable_stratum",
            logging.WARNING,
            "triplet CMI scoring: every stratum of the strongest leg has fewer than %d rows (largest %d, n=%d), so the conditional MI is 0 and %s cannot be selected; "
            "the sample is too small for this many bins",
            _MIN_STRATUM_ROWS,
            int(counts.max(initial=0)),
            int(np.shape(strata)[0]),
            eng_name,
        )


_NULL_CHUNK = 32  # permutations drawn per step of the early-stopping null


def _null_quantile_or_bound(x_d, y_d, s_d, strata, cmi: float, n_perm: int, quantile: float, seed: int) -> float:
    """The ``quantile`` of the within-stratum permutation null of ``cmi``, or - once the candidate cannot win - a bound at or above ``cmi``.

    numpy's linear quantile at ``q`` lies ``r = (n_perm - 1) * (1 - q)`` index steps below the largest null value, so it is at least the ``(floor(r) + 2)``-th largest value. Once that many permutations
    reach ``cmi`` the quantile is >= ``cmi`` and the gain ``cmi - quantile`` cannot be positive: the draw stops there and the ``(floor(r) + 2)``-th largest value seen (>= ``cmi``, so the reported gain is a
    non-positive upper bound of the true one) stands for the quantile. A candidate that does not reach that many exceedances runs every permutation and gets the exact quantile; the draws are prefix-stable
    (permutation p is seeded ``seed + p``), so chunking gives the same data as one block.
    """
    need = int(np.floor((n_perm - 1) * (1.0 - quantile))) + 2
    parts: list = []
    exceed = 0
    shuffle = os.environ.get("MLFRAME_TRIPLET_NULL_SHUFFLE", "0").strip() == "1"
    # the null table of each stratum drawn directly from the multivariate hypergeometric law of a within-stratum shuffle (O(strata x levels) a permutation, not O(rows)); the shuffle path stays as the reference
    table_null = None if shuffle else StratifiedNull(x_d, y_d, s_d, _MIN_STRATUM_ROWS)
    layout = strata_layout(strata) if shuffle else None  # one stable sort of the strata for every chunk of the shuffled null
    for first in range(0, n_perm, _NULL_CHUNK):
        count = min(_NULL_CHUNK, n_perm - first)
        if table_null is not None:
            part = table_null.chunk(first, count, seed)
        else:
            part = stratified_cmi_null(x_d, y_d, s_d, permutation_sources_chunk(strata, first, count, seed, layout), _MIN_STRATUM_ROWS)
        parts.append(part)
        exceed += int((part >= cmi).sum())
        if exceed >= need:
            return float(np.sort(np.concatenate(parts))[::-1][need - 1])
    return float(np.quantile(np.concatenate(parts), quantile))


#: Shuffles of one leg per check in :func:`_weakest_leg_gain`, and the family-wise level of the check (Bonferroni over the legs and candidates checked).
LEG_NULL_SHUFFLES = 49
LEG_NULL_ALPHA = 0.05


def _triplet_cell_basis_columns(X: pd.DataFrame, legs: Sequence[str], eng_name: str, max_degree: int, basis: str) -> "list | None":
    """The three basis columns (legs in name order) whose product is the cross-basis cell ``eng_name`` of :func:`generate_triplet_cross_basis_features`, or None when
    the triplet emits no such cell (a non-numeric leg, an unknown routed basis, a name of another triplet)."""
    if any(not pd.api.types.is_numeric_dtype(X[leg]) for leg in legs):
        return None
    leg_cache: dict = {}
    got = [_triplet_leg(leg_cache, X, str(leg), basis) for leg in legs]
    if any(b not in _POLY_BASES for _, b in got):
        return None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for deg_a in range(1, int(max_degree) + 1):
            for deg_b in range(1, int(max_degree) + 1):
                for deg_c in range(1, int(max_degree) + 1):
                    if _triplet_eng_col_name(str(legs[0]), str(legs[1]), str(legs[2]), got[0][1], deg_a, deg_b, deg_c) == eng_name:
                        return [_evaluate_basis_column(x, b, d) for (x, b), d in zip(got, (deg_a, deg_b, deg_c))]
    return None


def _cell_product(h: Sequence[np.ndarray]) -> np.ndarray:
    """``h[0] * h[1] * h[2]`` with a non-finite product scrubbed to 0, in the order and with the scrub of :func:`_triplet_cross_products`."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return np.asarray(np.nan_to_num(h[0] * h[1] * h[2], nan=0.0, posinf=0.0, neginf=0.0))


def _leg_null(h: Sequence[np.ndarray], li: int, base: int, k: int, nbins: int, y_codes: np.ndarray, pair_codes: np.ndarray) -> np.ndarray:
    """``I(codes of the triplet with leg li permuted; y | pair_codes)`` for the ``k`` permutations drawn from ``base`` (``leg_permutations_host``: the stable argsort of counter-based
    keys, which the device draws too), in the criterion dtype: on the device (``_triplet_leg_null_device``, the same values) when it applies, else one host rebuild per permutation.
    ``rng.permutation`` per shuffle cost 2 ms at 100000 rows, two thirds of the gate once the rebuild was on the device."""
    from . import _triplet_leg_null_device as dev

    got = dev.leg_null_device(h, li, base, k, nbins, y_codes, pair_codes, _MIN_STRATUM_ROWS)
    if got is not None:
        return got.astype(_crit_np_dtype())
    perms = dev.leg_permutations_host(base, k, int(h[0].shape[0]))
    null = np.empty(perms.shape[0], dtype=_crit_np_dtype())
    parts = list(h)
    for b in range(perms.shape[0]):
        parts[li] = h[li][perms[b]]
        null[b] = _stratified_cmi(_quantile_codes(_cell_product(parts).astype(_crit_np_dtype(), copy=False), nbins), y_codes, pair_codes)
    return null


def _weakest_leg_gain(X: pd.DataFrame, legs: Sequence[str], eng_name: str, y_codes: np.ndarray, max_degree: int, basis: str, nbins: int, seed: int, n_tests: int = 3) -> float:
    """The smallest, over the three legs, of ``CMI(triplet; y | product of the other two legs)`` minus ``mean + z sd`` of the same statistic with that leg shuffled
    (its values and NaN positions moved together) and the triplet rebuilt; ``z = isf(LEG_NULL_ALPHA / n_tests)``, ``n_tests`` the legs times the candidates checked.

    Positive only when every leg adds information beyond its sub-pair. A noise leg on a genuine pair (``n1*s0*s1`` on a target of s0 and s1) fails, also when
    missing values let the triplet re-encode the pair more finely than the pair's own bins (the shuffled-leg null carries the same artefact); a 3-way XOR
    (``y = sign(a*b*c)``) passes, because every sub-pair product is independent of y there and the shuffled leg destroys the signal.

    The shuffled triplet is the leg's basis column permuted times the other two: the mean fill, the basis route and the basis preprocess read permutation-invariant
    statistics of the leg and the basis is evaluated row by row, so this equals a rebuild from the shuffled raw column up to the summation order of those statistics.
    A rebuild through :func:`generate_triplet_cross_basis_features` per shuffle (a frame copy, the fill, the route and the basis of all three legs) cost 147 rebuilds per
    candidate.
    """
    h = _triplet_cell_basis_columns(X, legs, eng_name, max_degree, basis)
    if h is None:
        return float("nan")
    eng_codes = _quantile_codes(_cell_product(h).astype(_crit_np_dtype(), copy=False), nbins)
    rng = np.random.default_rng([int(seed), zlib.crc32(str(eng_name).encode())])
    from scipy.stats import norm

    z = float(norm.isf(LEG_NULL_ALPHA / max(1, int(n_tests))))
    worst = float("inf")
    for li, leg in enumerate(legs):
        o1, o2 = [other for other in legs if other != leg][:2]
        pair_codes = _quantile_codes(X[o1].to_numpy(dtype=_crit_np_dtype()) * X[o2].to_numpy(dtype=_crit_np_dtype()), nbins)
        observed = _stratified_cmi(eng_codes, y_codes, pair_codes)
        null = _leg_null(h, li, int(rng.integers(0, 2**62)), LEG_NULL_SHUFFLES, nbins, y_codes, pair_codes)
        worst = min(worst, observed - (float(null.mean()) + z * float(null.std(ddof=1))))
        if worst <= 0:
            break
    return worst


def score_triplet_cross_basis_by_cmi(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    nbins: int = 10,
    n_perm: int = 199,
    quantile: float = 0.99,
    seed: int = 0,
) -> pd.DataFrame:
    """Score each triplet cross-basis column by its conditional MI with y given its strongest leg.

    A genuine 3-way interaction such as ``y ~ A*B*C`` has its signal inside the strongest leg's strata: its marginal MI can
    sit below the leg's own MI while I(triplet; y | A) stays far above chance. The gain is the observed conditional MI minus
    the *quantile* of the same statistic under a within-stratum permutation of the triplet, so the bar is data-driven.
    """
    y_codes = np.asarray(coerce_y_classif(y))
    raw_codes = _codes_of_columns(raw_X, list(raw_X.columns), nbins)
    legs_of = {}
    for eng_name in engineered_X.columns:
        head = eng_name.rsplit("__", 1)[0] if "__" in eng_name else eng_name
        legs = head.split("*")
        if len(legs) == 3 and all(leg in raw_codes for leg in legs):
            legs_of[eng_name] = legs
    # Every scored triplet is one test against its own null, so the per-candidate level is Bonferroni-corrected by the candidate
    # count. Without it the best of m pure-noise triplets clears its 0.99 null by chance: a pure-noise triplet sat at the 99th
    # percentile of its own null under every permutation count tried (cmi 0.00891 vs null 0.0080-0.0094 across n_perm 199/999/1999).
    # A corrected quantile needs at least 1/(1-quantile_eff) permutations to resolve, so the permutation count scales with m too.
    _m = max(1, len(legs_of))
    n_perm = max(int(n_perm), int(np.ceil(_m / (1.0 - quantile))))
    quantile = 1.0 - (1.0 - quantile) / _m
    rows = []
    from ._fe_deadline import fe_deadline_passed

    for eng_name, legs in legs_of.items():
        # The permutation count above grows with the candidate count, so this loop is quadratic in it: honour MRMR.fit's
        # max_runtime_mins here and return the triplets already scored.
        if fe_deadline_passed():
            break
        leg_mi = {leg: _stratified_cmi(raw_codes[leg], y_codes, np.zeros_like(y_codes)) for leg in legs}
        best_leg = max(legs, key=lambda leg: (leg_mi[leg], leg))
        strata = raw_codes[best_leg]
        _warn_if_no_usable_stratum(strata, eng_name)
        eng_codes = _quantile_codes(engineered_X[eng_name].to_numpy(dtype=_crit_np_dtype()), nbins)
        cmi = _stratified_cmi(eng_codes, y_codes, strata)
        # Random stream keyed by the candidate name, so the null does not depend on how many candidates precede it.
        rng = np.random.default_rng([int(seed), zlib.crc32(str(eng_name).encode())])
        x_d, y_d, s_d = _dense_codes(eng_codes, y_codes, strata)
        null_q = _null_quantile_or_bound(x_d, y_d, s_d, strata, cmi, n_perm, quantile, permutation_seed(rng))
        rows.append(
            {
                "engineered_col": eng_name,
                "source_col_i": legs[0],
                "source_col_j": legs[1],
                "source_col_k": legs[2],
                "best_leg": best_leg,
                "conditional_mi": cmi,
                "null_conditional_mi": null_q,
                "cmi_gain": cmi - null_q,
                "leg_gain": float("nan"),
            }
        )
    df = pd.DataFrame(rows, columns=_TRIPLET_CMI_COLS)
    if not df.empty:
        df = df.sort_values(["cmi_gain", "engineered_col"], ascending=[False, True]).reset_index(drop=True)
    return df


def score_triplet_cross_basis_by_mi_uplift(
    raw_X: pd.DataFrame,
    engineered_X: pd.DataFrame,
    y: np.ndarray,
    *,
    nbins: int = 10,
    basis: str = "auto",
) -> pd.DataFrame:
    """Score each triplet-cross-basis column by MI uplift vs the BEST of the three raw source columns.

    Mirrors ``score_pair_cross_basis_by_mi_uplift`` with a third leg. The baseline is ``max(MI(x_i; y), MI(x_j; y), MI(x_k; y))`` - the triplet must beat the BEST
    individual source, not just the worst, to count as genuine 3-way interaction signal (a triplet that only beats the weakest leg is more likely picking up the
    strongest leg's marginal).

    ``basis`` mirrors the ``generate_triplet_cross_basis_features`` call that produced ``engineered_X`` so the DEVICE-BORN STRICT-resident scorer re-routes each leg
    to the SAME basis the host generator used. Unused on the host default path.
    """
    from ._fe_usability_signal import _crit_np_dtype

    _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); hoisted so _dt is bound on every branch
    y_arr = coerce_y_classif(y)
    raw_cols = list(raw_X.columns)
    if engineered_X.empty:
        return pd.DataFrame(columns=_TRIPLET_SCORE_EMPTY_COLS)
    # DEVICE-BORN (STRICT-resident): rebuild the triplet product matrix on the GPU + score both it and the raw baseline through the SAME resident plug-in MI -
    # collapsing the host product-matrix upload at _orth_mi_backends.py:311. None (-> exact host path) on no-cupy / non-strict / cupy failure / unsupported.
    raw_mi_map = eng_mi = None
    _specs = _triplet_device_col_specs(engineered_X.columns, raw_cols)
    if _specs is not None:
        from ._orthogonal_univariate_fe._orth_pair_cross_fe import _crossbasis_device_born_on

        if _crossbasis_device_born_on():
            from ._orthogonal_univariate_fe._gpu_resident_cross_basis import raw_and_product_mi_resident

            _res = raw_and_product_mi_resident(raw_X, engineered_X, y_arr, _specs, nbins=nbins, basis=basis)
            if _res is not None:
                raw_mi_map, eng_mi = _res
    if eng_mi is None:
        from ._fe_usability_signal import _crit_np_dtype

        _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
        raw_mi = _mi_classif_batch(raw_X.to_numpy(dtype=_dt), y_arr, nbins=nbins)
        raw_mi_map = dict(zip(raw_cols, raw_mi.tolist()))
        eng_mi = mi_classif_batch_chunked(engineered_X, y_arr, nbins=nbins)
    assert raw_mi_map is not None  # set by either the device-born path or the host fallback above
    rows = []
    for j, eng_name in enumerate(engineered_X.columns):
        # parse "{col_i}*{col_j}*{col_k}__..."
        head = eng_name.rsplit("__", 1)[0] if "__" in eng_name else eng_name
        legs = head.split("*")
        if len(legs) != 3:
            # Not a triplet column - skip (pair/univariate output mistakenly routed through this scorer would land here).
            continue
        col_i, col_j, col_k = legs
        baseline_i = float(raw_mi_map.get(col_i, 0.0))
        baseline_j = float(raw_mi_map.get(col_j, 0.0))
        baseline_k = float(raw_mi_map.get(col_k, 0.0))
        baseline = max(baseline_i, baseline_j, baseline_k)
        emi = float(eng_mi[j])
        uplift = relative_uplift(emi, baseline)
        rows.append(
            {
                "engineered_col": eng_name,
                "source_col_i": col_i,
                "source_col_j": col_j,
                "source_col_k": col_k,
                "baseline_mi_i": baseline_i,
                "baseline_mi_j": baseline_j,
                "baseline_mi_k": baseline_k,
                "baseline_mi": baseline,
                "engineered_mi": emi,
                "uplift": uplift,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("uplift", ascending=False).reset_index(drop=True)
    return df


TRIPLET_ENUM_MAX = 200_000  # enumerate every triple of eligible columns when C(p, 3) is at most this many
TRIPLET_ENUM_TOP_M = 10  # triples carried to the gate from the exhaustive enumeration


@njit(cache=True, parallel=True, nogil=True)
def _triple_mi_kernel(codes: np.ndarray, y: np.ndarray, base: int, n_y: int) -> tuple:
    """Plug-in MI of every triple (i<j<k) of joint codes with y, in lexicographic index order.

    The outer loop over the first index runs in parallel; each first index writes its triples at a precomputed offset, so the output order is the serial one.
    The class marginal of a triple is summed once and reused for every cell, which replaces an O(n_cells) sum per occupied cell and class.
    """
    p, n = codes.shape
    n_cells = base * base * base
    m = p * (p - 1) * (p - 2) // 6
    out_i = np.empty(m, np.int64)
    out_j = np.empty(m, np.int64)
    out_k = np.empty(m, np.int64)
    out_mi = np.empty(m, np.float64)  # Intentional float64: statistic vector (MI / null max / p-value inputs), exact permutation ties
    offset = np.zeros(p + 1, np.int64)
    for i in range(p):
        offset[i + 1] = offset[i] + (p - 1 - i) * (p - 2 - i) // 2
    codes_ny = (codes * n_y).astype(np.int32)  # Intentional int32: cell offsets (< n_cells * n_y)
    for q in prange(p):
        # first indices alternate between the long end (many triples) and the short end, so contiguous chunks of ``q`` carry similar work
        i = q // 2 if q % 2 == 0 else p - 1 - q // 2
        counts = np.zeros(n_cells * n_y, np.int64)
        pys = np.zeros(n_y, np.int64)
        t = offset[i]
        # the part of the cell index that depends on (i, j) and y is built once per pair and reused by every k; the leg k adds ``code_k * n_y``
        pair_y = np.empty(n, np.int32)
        for j in range(i + 1, p):
            for r in range(n):
                pair_y[r] = (codes[i, r] * base + codes[j, r]) * (base * n_y) + y[r]
            for k in range(j + 1, p):
                counts[:] = 0
                for r in range(n):
                    counts[pair_y[r] + codes_ny[k, r]] += 1
                pys[:] = 0
                for c2 in range(n_cells):
                    for v in range(n_y):
                        pys[v] += counts[c2 * n_y + v]
                mi = 0.0
                for c in range(n_cells):
                    px = 0
                    for v in range(n_y):
                        px += counts[c * n_y + v]
                    if px == 0:
                        continue
                    for v in range(n_y):
                        cnt = counts[c * n_y + v]
                        if cnt == 0:
                            continue
                        mi += (cnt / n) * np.log((cnt * n) / (px * pys[v]))
                out_i[t] = i
                out_j[t] = j
                out_k[t] = k
                out_mi[t] = mi
                t += 1
    return out_i, out_j, out_k, out_mi


def _triple_mi_scores(codes: np.ndarray, y_arr: np.ndarray, base: int, n_y: int) -> tuple:
    """``_triple_mi_kernel`` of the host, or its device twin (one block per triple, ``_triple_mi_gpu``) when the work is large enough and the table fits; same triples in the same order, same MI to rounding."""
    p, n = int(codes.shape[0]), int(codes.shape[1])
    from ._triple_mi_gpu import triple_mi_gpu, use_device_triples

    if p >= 3 and use_device_triples(n, p * (p - 1) * (p - 2) // 6, operands=(codes,)):
        got = triple_mi_gpu(codes, y_arr, base, n_y)
        if got is not None:
            return got
    with parallel_kernel_entry():
        return cast(tuple, _triple_mi_kernel(codes, y_arr, base, n_y))


def _enumerate_triplet_candidates(
    X: pd.DataFrame, columns: Sequence[str], y_codes: np.ndarray, *, top_m: int = TRIPLET_ENUM_TOP_M, nbins: int = 4
) -> list[tuple]:
    """Rank every triple of ``columns`` by the plug-in MI of its joint quantile codes with y.

    Columns are visited in sorted-name order and ties are broken by that order, so the result does not depend on the order
    the caller lists or the frame stores them in. The triple code uses ``nbins + 1`` levels per leg (the extra level holds NaN).
    """
    y_arr = np.asarray(y_codes, dtype=np.int64).ravel()
    n_y = int(y_arr.max()) + 1
    names = sorted(columns)
    base = nbins + 1
    # Independent columns: coded on the device in one pass, or on the edge-jobs pool; the rows are stacked in name order.
    by_name = _codes_of_columns(X, names, nbins)
    codes = np.vstack([by_name[c] for c in names]).astype(np.int64)
    out_i, out_j, out_k, out_mi = _triple_mi_scores(codes, y_arr, base, n_y)
    order = np.lexsort((out_k, out_j, out_i, -out_mi))[: int(top_m)]
    return [(names[out_i[t]], names[out_j[t]], names[out_k[t]]) for t in order]


def _resolve_triplets(X: pd.DataFrame, explicit_triplets: Optional[Sequence[tuple]], seed_sources: list, top_triplet_count: int) -> Optional[tuple[list, list]]:
    """Resolve the triplet list to expand and the matching seed columns; None when there is nothing to expand."""
    # EXPLICIT TRIPLETS (GBM seeder): when the caller passes an order-3 proposer's surviving triples (each already order-3-maxT-floored), enumerate EXACTLY those
    # triples instead of the C(seed_k, 3) over the univariate-MI seed pool - the whole point of the surrogate seeder is to reach the zero-marginal 3-way needle whose
    # operands the univariate seed_k never ranks. The proposer GENERATES; the per-triplet uplift / abs-MI gates below still GATE, so a spurious explicit triple cannot
    # survive. Only triples whose legs all map to valid numeric columns in X are kept.
    if explicit_triplets:
        _xset = set(X.columns)
        triplets = []
        _seen = set()
        for _tr in explicit_triplets:
            if len(_tr) != 3:
                continue
            if not all((c in _xset and pd.api.types.is_numeric_dtype(X[c])) for c in _tr):
                continue
            _key = tuple(sorted(_tr))
            if _key in _seen:
                continue
            _seen.add(_key)
            triplets.append(tuple(_tr))
        if not triplets:
            return None
        # The MI-uplift baseline / seed-X frame need the union of explicit-triple legs.
        seed_sources = sorted({c for _tr in triplets for c in _tr})
    else:
        if len(seed_sources) < 3 or int(top_triplet_count) <= 0:
            return None

        triplets = [
            (seed_sources[i], seed_sources[j], seed_sources[k])
            for i in range(len(seed_sources))
            for j in range(i + 1, len(seed_sources))
            for k in range(j + 1, len(seed_sources))
        ]
    return triplets, seed_sources


_SEED_CODES_BLOCK_BYTES = 256 << 20  # int64 codes of the raw columns made per block when the seed pool ranks them by I(x; y | strongest)


def _triplet_seed_sources(
    X: pd.DataFrame,
    y: np.ndarray,
    cols: Optional[Sequence[str]],
    uni_scores: pd.DataFrame,
    explicit_triplets: Optional[Sequence[tuple]],
    top_triplet_seed_k: int,
    nbins: int,
) -> tuple[list, Optional[Sequence[tuple]]]:
    """Build the triplet seed pool; returns ``(seed_sources, explicit_triplets)`` where ``explicit_triplets`` may have been filled by full enumeration."""
    # Build the triplet seed pool. Critical bug class on 3-way XOR:
    # MI(x_i; y) is statistically indistinguishable from MI(noise; y) when y = sign(x_1 * x_2 * x_3) - every signal leg looks marginally balanced, so a raw-MI top-k
    # cut would silently drop one of the three signal legs and the triplet path never gets to enumerate the right cell.
    #
    # Resolution: when the caller explicitly enumerates ``cols``, respect that as the seed pool intent (truncate only to the first ``top_triplet_seed_k`` of them,
    # preserving caller order). Only fall back to raw-MI ranking when ``cols=None`` AND the input width is larger than ``top_triplet_seed_k`` (the algo has to pick
    # somehow).
    raw_cols_all = [c for c in (cols or X.columns) if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    seed_sources: list[str] = []
    # Order-invariant candidate set. When every triple of eligible columns fits the budget, enumerate them all and let the
    # gate decide; otherwise seed the pool by ranking. Neither depends on where a column sits in the frame.
    if len(raw_cols_all) >= 3 and not explicit_triplets and math.comb(len(raw_cols_all), 3) <= TRIPLET_ENUM_MAX:
        explicit_triplets = _enumerate_triplet_candidates(X, raw_cols_all, coerce_y_classif(y), top_m=TRIPLET_ENUM_TOP_M)
    if len(raw_cols_all) >= 3 and not explicit_triplets:
        _baseline_map: dict = {}
        if not uni_scores.empty:
            _baseline_map = uni_scores.groupby("source_col")["baseline_mi"].first().to_dict()
        _missing = [c for c in raw_cols_all if c not in _baseline_map]
        if _missing:
            y_arr = coerce_y_classif(y)
            _dt = _crit_np_dtype()  # f32 under MLFRAME_CRIT_DTYPE_RELAXED (default); MI binning is scale-robust
            # Fit-scoped memo: no-op passthrough outside an active orth_scoring_memo_scope(); inside a scope, shares this residual MI batch with sibling opt-in layers.
            _baseline_map.update(cached_raw_mi_baseline(_missing, X[_missing].to_numpy(dtype=_dt), y_arr, nbins=nbins))
        raw_mi_map = {c: float(_baseline_map.get(c, 0.0)) for c in raw_cols_all}
        # The strongest raw column seeds the pool; the rest are ranked by I(x; y | strongest), not by marginal MI.
        # Ties break by name, so the pool is the same for any column order.
        _first = max(raw_cols_all, key=lambda c: (raw_mi_map[c], c))
        _y_codes = np.asarray(coerce_y_classif(y))
        _first_codes = _codes_of_columns(X, [_first], nbins)[_first]
        _rest = [c for c in raw_cols_all if c != _first]
        _cond: dict = {}
        # the codes of a block of columns at a time: a column's I(x; y | first) reads only its own codes, and the int64 codes of every raw column held at once
        # were 1.5 GB at 100000 x 2000
        _step = max(1, _SEED_CODES_BLOCK_BYTES // max(1, 8 * len(X)))
        for _a in range(0, len(_rest), _step):
            _part = _rest[_a : _a + _step]
            _codes = _codes_of_columns(X, _part, nbins)
            for c in _part:
                _cond[c] = _stratified_cmi(_codes[c], _y_codes, _first_codes)
            del _codes
        _rest.sort(key=lambda c: (-_cond[c], c))
        seed_sources = [_first, *_rest[: max(0, int(top_triplet_seed_k) - 1)]]
    return seed_sources, explicit_triplets


def hybrid_orth_mi_triplet_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    degrees: Sequence[int] = (2, 3),
    triplet_max_degree: int = 1,
    basis: str = "auto",
    top_k: int = 5,
    top_triplet_count: int = 2,
    top_triplet_seed_k: int = 4,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    triplet_min_uplift: float = 1.05,
    triplet_min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
    explicit_triplets: Optional[Sequence[tuple]] = None,
    skip_univariate_stage: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Two-stage hybrid: (1) univariate orthogonal-poly FE + MI-greedy, then (2) cross-basis TRIPLET FE on the top-N raw source columns by univariate MI, also
    MI-greedy.

    Stage 1 reuses ``hybrid_orth_mi_fe`` (Layer 21) to pick top-N univariate winners. The seed pool for the triplet stage is the top-N raw source columns ranked by
    ``MI(x_c; y)``; we enumerate ALL ordered-by-name C(N, 3) triplets over that pool.

    Candidate set: when every triple of eligible columns fits ``TRIPLET_ENUM_MAX`` (C(p, 3) <= 200 000, p <= 107) all triples are scored by plug-in MI with y and
    the top ``TRIPLET_ENUM_TOP_M`` go to the gate, so the result does not depend on column order. Wider inputs seed the pool by ranking (strongest column, then
    conditional MI given it). Ranking is statistically marginal for weak partners at moderate n when many proxies of the operands are present. The top
    ``top_triplet_count`` winners are not de-duplicated by triple; with ``triplet_max_degree=1`` each triple yields one column.

    Cost: enumerating triplets over the full input would be O(p^3); the
    seed_k cap turns it into O(seed_k^3) regardless of input width. Default ``top_triplet_seed_k=4`` -> 4 triplets * 1 cell (deg 1) = 4 candidates - bounded.

    Parameters
    ----------
    X, y, cols, degrees, basis, top_k, min_uplift, min_abs_mi_frac, nbins
        Forwarded to the univariate ``hybrid_orth_mi_fe`` stage.
    triplet_max_degree : int
        Max degree per leg in the triplet stage. Default 1 emits exactly one cell per triplet (``He_1*He_1*He_1``) which is the dominant 3-way signal for nearly every
        real triplet target.
    top_triplet_count : int
        How many triplet winners to append after the univariate winners.
    top_triplet_seed_k : int
        How many top raw source columns (by MI to y) to pull into the triplet seed pool. With N=4 we enumerate C(4,3)=4 triplets.
    skip_univariate_stage : bool
        Do not run stage 1. The triplet seeds then take the raw columns' baseline MI from ``cached_raw_mi_baseline`` (the same plug-in estimator
        stage 1 uses for its baseline), so the seeds and the triplet winners are the same; the univariate winners are not produced. MRMR keeps only
        the triplet columns of this family, so it skips the stage (13 s of a 500000 x 1000 fit, and the full-length replay of the discarded winners).
    triplet_min_uplift, triplet_min_abs_mi_frac : float
        Accepted for signature compatibility and not read by this function: the gate is the conditional CMI test in ``score_triplet_cross_basis_by_cmi``.

    Returns
    -------
    (X_augmented, univariate_scores, triplet_scores)
        X_augmented : ``X`` with univariate winners THEN triplet winners
            appended, in that order.
        univariate_scores : ranking DataFrame from stage 1.
        triplet_scores : ranking DataFrame from stage 2.
    """
    # Stage 1: univariate hybrid (Layer 21).
    if skip_univariate_stage:
        X_aug_uni, uni_scores = X, pd.DataFrame(columns=["engineered_col", "source_col", "baseline_mi", "engineered_mi", "uplift"])
    else:
        X_aug_uni, uni_scores = _stage_one(X, y, cols, degrees, basis, top_k, min_uplift, min_abs_mi_frac, nbins)

    seed_sources, explicit_triplets = _triplet_seed_sources(X, y, cols, uni_scores, explicit_triplets, top_triplet_seed_k, nbins)
    out: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] = _triplet_stage(X, y, X_aug_uni, uni_scores, seed_sources, explicit_triplets, top_triplet_count, triplet_max_degree, basis, nbins)
    return out


def _stage_one(X, y, cols, degrees, basis, top_k, min_uplift, min_abs_mi_frac, nbins):
    """Stage 1 of the triplet hybrid: the univariate orthogonal-poly winners and their scores (``hybrid_orth_mi_fe``)."""
    return hybrid_orth_mi_fe(
        X,
        y,
        cols=cols,
        degrees=degrees,
        basis=basis,
        top_k=top_k,
        min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac,
        nbins=nbins,
    )


def _triplet_stage(X, y, X_aug_uni, uni_scores, seed_sources, explicit_triplets, top_triplet_count, triplet_max_degree, basis, nbins):
    """Stage 2 of the triplet hybrid: the cross-basis triplets of the seed pool scored by CMI, the winners appended after the stage-1 winners."""
    resolved = _resolve_triplets(X, explicit_triplets, seed_sources, top_triplet_count)
    if resolved is None:
        return X_aug_uni, uni_scores, pd.DataFrame(columns=_TRIPLET_SCORE_EMPTY_COLS)
    triplets, seed_sources = resolved
    triplet_eng = generate_triplet_cross_basis_features(
        X,
        triplets,
        max_degree=triplet_max_degree,
        basis=basis,
    )
    if triplet_eng.empty:
        return X_aug_uni, uni_scores, pd.DataFrame(columns=_TRIPLET_SCORE_EMPTY_COLS)

    raw_X_seed = X[seed_sources]
    triplet_scores = score_triplet_cross_basis_by_cmi(raw_X_seed, triplet_eng, y, nbins=nbins)
    # A triplet must beat its strongest leg's null AND every leg must add information over the product of the other two (``leg_gain``, checked only for the
    # candidates that pass the first test): a noise leg on a genuine pair no longer passes.
    passing = triplet_scores[triplet_scores["cmi_gain"] > 0]
    if not passing.empty:
        y_codes = np.asarray(coerce_y_classif(y))
        leg_gain = {
            str(r.engineered_col): _weakest_leg_gain(X, (r.source_col_i, r.source_col_j, r.source_col_k), str(r.engineered_col), y_codes, triplet_max_degree, basis, nbins, 0, 3 * len(passing))
            for r in passing.itertuples()
        }
        triplet_scores = triplet_scores.assign(leg_gain=triplet_scores["engineered_col"].map(leg_gain))
    winners = triplet_scores[(triplet_scores["cmi_gain"] > 0) & (triplet_scores["leg_gain"] > 0)].head(int(top_triplet_count))
    keep_triplet = list(winners["engineered_col"])
    if keep_triplet:
        X_aug = pd.concat([X_aug_uni, triplet_eng[keep_triplet]], axis=1)
    else:
        X_aug = X_aug_uni
    return X_aug, uni_scores, triplet_scores


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

# Recipe construction lives in ``_orthogonal_triplet_recipes`` (file-size carve); imported at the bottom because it reads helpers from this module.
from ._orthogonal_triplet_recipes import _triplet_recipe_for_name, hybrid_orth_mi_triplet_fe_with_recipes  # noqa: F401
