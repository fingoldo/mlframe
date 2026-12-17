"""Row-wise ordinal-pattern (Bandt-Pompe permutation) encoding (mrmr_audit_2026-07-20
fe_expansion.md "Row-wise ordinal-pattern (Bandt-Pompe permutation) encoding").

Bandt & Pompe (2002, "Permutation Entropy: A Natural Complexity Measure for Time Series"): for a chosen K-tuple of columns ``(x_i1, ..., x_iK)``, encode each
row by the FULL RELATIVE ORDER (permutation) of the K values - i.e. which of the ``K!`` orderings the row realizes.

Why this catches a shape the catalog misses: the existing row-argmax operator (``_conditional_gate_fe.apply_row_argmax``) only reports WHICH column is the row
maximum - for K=3 that collapses all 6 possible total orderings into 3 buckets, discarding the second-vs-third order entirely. Concrete scenario: ``y = 1{x1 >
x2 > x3}`` (exactly one of the 6 orderings is positive) - ``argmax(x1,x2,x3)`` only tells you x1 is the max in 2 of those 6 orderings (x1>x2>x3 AND x1>x3>x2)
and cannot distinguish the target-positive one from the target-negative one; only the full permutation id resolves it. This is operator #3 in the
argmax/conditional-gate family (generalizing #1, argmax, to the full ranking).

This module computes only the permutation-id CATEGORICAL itself (not the downstream target encoding) - the caller feeds the resulting low-cardinality
categorical through the existing K-fold target-encoding / count-encoding machinery (``_cat_target_encoding_and_weighted.py``) exactly like any other synthetic
categorical column, per the audit's own sketch.
"""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

import numpy as np
from numba import njit, prange
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

__all__ = [
    "ordinal_pattern_ids",
    "ordinal_pattern_lexicographic_rank",
    "engineered_name_ordinal_pattern",
    "generate_ordinal_pattern_te_features",
    "apply_ordinal_pattern_te",
    "build_ordinal_pattern_te_recipe",
    "hybrid_ordinal_pattern_te_fe",
    "significant_reference_pool",
]


def ordinal_pattern_lexicographic_rank(perm: tuple) -> int:
    """Lexicographic rank (0-indexed) of a permutation of ``range(len(perm))`` among all ``K!`` permutations of that size - the base-``K!`` integer id Bandt-Pompe
    patterns are conventionally numbered by. E.g. for K=3, ``(0,1,2)`` -> 0 (the identity, lexicographically first) and ``(2,1,0)`` -> 5 (lexicographically
    last)."""
    k = len(perm)
    available = list(range(k))
    rank = 0
    fact = [1] * (k + 1)
    for i in range(1, k + 1):
        fact[i] = fact[i - 1] * i
    for i, p in enumerate(perm):
        pos = available.index(p)
        rank += pos * fact[k - 1 - i]
        available.pop(pos)
    return rank


@njit(nogil=True, cache=True, parallel=True)
def _pattern_ids_njit(x: np.ndarray, tie_nan: bool, out: np.ndarray) -> None:
    """Write the Bandt-Pompe id of every row of the ``(n, K)`` block ``x`` into ``out``: the lexicographic rank of the row's stable argsort (the Lehmer code of the permutation), NaN for a row with
    a non-finite value and, when ``tie_nan``, for a row with exactly tied values. One pass over the rows with an insertion sort of the K indices, the same ids as ``np.argsort(..., kind="stable")``
    followed by the Lehmer reduction, without the ``(n, K)`` index matrix and the ``K`` reductions over it."""
    n = x.shape[0]
    k = x.shape[1]
    fact = np.ones(k + 1, dtype=np.int64)
    for i in range(1, k + 1):
        fact[i] = fact[i - 1] * i
    for r in prange(n):
        order = np.empty(k, dtype=np.int64)
        finite = True
        for j in range(k):
            if not np.isfinite(x[r, j]):
                finite = False
                break
        if not finite:
            out[r] = np.nan
            continue
        for j in range(k):
            cur = j
            pos = j
            while pos > 0 and x[r, order[pos - 1]] > x[r, cur]:
                order[pos] = order[pos - 1]
                pos -= 1
            order[pos] = cur
        tied = False
        if tie_nan:
            for j in range(k - 1):
                if x[r, order[j]] == x[r, order[j + 1]]:
                    tied = True
                    break
        if tied:
            out[r] = np.nan
            continue
        rank = 0
        for i in range(k - 1):
            less = 0
            for j in range(i + 1, k):
                if order[j] < order[i]:
                    less += 1
            rank += less * fact[k - 1 - i]
        out[r] = rank


def ordinal_pattern_ids(X_cols: np.ndarray, *, tie_policy: str = "nan") -> np.ndarray:
    """Row-wise Bandt-Pompe permutation id for a ``(n, K)`` block of columns.

    For each row, ``np.argsort(X_cols[row], kind="stable")`` gives the permutation of column indices that sorts the row's values ascending; this permutation's
    lexicographic rank in ``0 .. K!-1`` is computed via a vectorized Lehmer-code reduction (the same rank definition
    :func:`ordinal_pattern_lexicographic_rank` computes per-permutation, but applied to all rows
    at once via a loop over ``K``, not over ``n``).

    Parameters
    ----------
    X_cols : (n, K) array
        The K candidate columns for this ordinal-pattern tuple (``K`` matching the existing triplet/quadruplet arity cap, typically 3-5).
    tie_policy : {"nan", "ignore"}
        ``"nan"``: a row with any exactly-tied values among its K columns gets ``np.nan`` (the ordering is not well-defined for that row - honest missingness, matching
        the row-argmax operator's own NaN-propagation-on-ambiguity convention). ``"ignore"``: ties are broken by ``np.argsort``'s own stable (first-occurrence) rule,
        silently picking one of the tied orderings - only safe when the caller has already verified ties are rare/irrelevant.

    Returns
    -------
    (n,) double precision array of permutation ids in ``0 .. K!-1`` (NaN for tied rows under ``tie_policy="nan"``).
    """
    if tie_policy not in ("nan", "ignore"):
        raise ValueError(f"ordinal_pattern_ids: tie_policy must be 'nan' or 'ignore', got {tie_policy!r}")
    X_cols = np.asarray(X_cols, dtype=_crit_np_dtype())
    if X_cols.ndim != 2:
        raise ValueError(f"ordinal_pattern_ids: X_cols must be 2-D (n, K); got shape {X_cols.shape}")
    n, k = X_cols.shape
    if k < 2:
        raise ValueError(f"ordinal_pattern_ids: K must be >= 2; got K={k}")

    out = np.empty(n, dtype=_crit_np_dtype())
    _pattern_ids_njit(np.ascontiguousarray(X_cols), tie_policy == "nan", out)
    return out


def _ordinal_pattern_ids_numpy(X_cols: np.ndarray, *, tie_policy: str = "nan") -> np.ndarray:
    """The numpy form of :func:`ordinal_pattern_ids` (its reference in the tests): stable argsort and a vectorised Lehmer reduction."""
    X_cols = np.asarray(X_cols, dtype=_crit_np_dtype())
    n, k = X_cols.shape
    # Vectorized Lehmer-code rank (replaces an earlier per-row Python dict-lookup loop, which cProfiled as the dominant cost at n=100k - see
    # bench_ordinal_pattern_cprofile.py). Loops only over K (small, 3-5), never over n: for each position i, count how many of the REMAINING positions (i+1..K-1) hold
    # a smaller column index than position i's - exactly the Lehmer code digit - then combine via the standard factorial-number-system weights (bit-identical to the
    # per-row dict lookup, since both compute the same lexicographic rank definition).
    order = np.argsort(X_cols, axis=1, kind="stable")
    fact = [1] * (k + 1)
    for i in range(1, k + 1):
        fact[i] = fact[i - 1] * i
    out = np.zeros(n, dtype=_crit_np_dtype())
    for i in range(k - 1):
        less_count = np.sum(order[:, i + 1 :] < order[:, i : i + 1], axis=1)
        out += less_count * fact[k - 1 - i]

    if tie_policy == "nan":
        sorted_vals = np.take_along_axis(X_cols, order, axis=1)
        has_tie = np.any(np.diff(sorted_vals, axis=1) == 0.0, axis=1)
        out[has_tie] = np.nan

    nan_rows = ~np.isfinite(X_cols).all(axis=1)
    if nan_rows.any():
        out[nan_rows] = np.nan
    return out


def engineered_name_ordinal_pattern(cols: Sequence[str]) -> str:
    """Deterministic engineered-column name for an ordinal-pattern K-tuple."""
    return "opat__" + "_".join(str(c) for c in cols)


_SMALL_ID_LIMIT = 100_000


def _small_int_ids(ids: np.ndarray) -> "tuple[np.ndarray, int] | None":
    """``(ids as int64, max + 1)`` when every id is a non-negative integer below ``_SMALL_ID_LIMIT`` (the pattern ids), else ``None``."""
    if ids.size == 0:
        return None
    as_int = ids.astype(np.int64)
    if as_int.min() < 0 or as_int.max() >= _SMALL_ID_LIMIT or not np.array_equal(as_int, ids):
        return None
    return as_int, int(as_int.max()) + 1


def _fit_perm_id_te_lookup(perm_id: np.ndarray, y: np.ndarray, *, smoothing: float) -> tuple[dict, float]:
    """Micci-Barreca-shrunk target-encoding lookup for an integer-coded categorical (the perm_id), mirroring ``_target_encoding_fe._smooth`` exactly so this fused
    recipe's replay-time arithmetic matches the codebase's one canonical K-fold-TE shrinkage formula."""
    from ._target_encoding_fe import _smooth

    y_arr = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    global_mean = float(np.nanmean(y_arr))
    finite = np.isfinite(perm_id)
    lookup: dict = {}
    # one pass over the rows: the group counts and sums by bincount over the distinct ids (a mask of all rows per distinct id was O(distinct * n)). The ids are the small integers
    # 0 .. K! - 1 (the common case), counted directly; anything else takes the sort of the distinct values, as before.
    small = _small_int_ids(perm_id[finite])
    if small is not None:
        ids_i, width = small
        full_counts = np.bincount(ids_i, minlength=width)
        present = np.flatnonzero(full_counts)
        uniq = present.astype(perm_id.dtype)
        counts = full_counts[present].astype(np.float64)  # Intentional float64: group counts and sums of the shrinkage formula
        sums = np.bincount(ids_i, weights=y_arr[finite], minlength=width)[present]
    else:
        uniq, inverse = np.unique(perm_id[finite], return_inverse=True)
        counts = np.bincount(inverse, minlength=uniq.size).astype(np.float64)  # Intentional float64: group counts and sums of the shrinkage formula
        sums = np.bincount(inverse, weights=y_arr[finite], minlength=uniq.size)
    for pid, cnt, total in zip(uniq, counts, sums):
        lookup[int(pid)] = _smooth(float(total / cnt), float(cnt), global_mean, smoothing)
    return lookup, global_mean


def _lookup_perm_ids(perm_ids: np.ndarray, lookup: dict, default: float) -> np.ndarray:
    """``lookup[int(p)]`` (``default`` for an unseen pattern, NaN for a non-finite id) for every id, resolving each DISTINCT id once instead of every row through Python."""
    out = np.full(perm_ids.shape[0], np.nan, dtype=_crit_np_dtype())
    finite = np.isfinite(perm_ids)
    if finite.any():
        small = _small_int_ids(perm_ids[finite])
        if small is not None:
            ids_i, width = small
            table = np.array([lookup.get(i, default) for i in range(width)], dtype=_crit_np_dtype())
            out[finite] = table[ids_i]
            return out
        uniq, inverse = np.unique(perm_ids[finite], return_inverse=True)
        table = np.array([lookup.get(int(u), default) for u in uniq], dtype=_crit_np_dtype())
        out[finite] = table[inverse]
    return out


@fe_timed("ordinal_pattern_te")
def generate_ordinal_pattern_te_features(
    X: "pd.DataFrame",
    col_tuples: Sequence[Sequence[str]],
    y: np.ndarray,
    *,
    n_folds: int = 5,
    smoothing: float = 10.0,
    random_state: int = 0,
) -> "tuple[pd.DataFrame, dict[str, dict]]":
    """For every K-tuple of columns in ``col_tuples``, compute the row-wise ordinal-pattern id and K-fold OOF target-encode it - a SINGLE fused feature per tuple (the
    intermediate perm_id categorical is never exposed as its own column / recipe, avoiding a 2-deep nested-recipe replay the codebase's 1-deep replay convention
    cannot order at transform() time).

    Returns ``(enc_df, raw_recipes)``; each recipe payload stores the column tuple + the full-data TE lookup (``{perm_id: te_value}``) + ``global_mean`` +
    ``smoothing`` - replay recomputes perm_id fresh from the raw source columns (a deterministic pure function) and looks up its TE value, so the payload never
    captures ``y``.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"generate_ordinal_pattern_te_features: X must be a pandas DataFrame; got {type(X).__name__}")
    if len(X) == 0:
        raise ValueError("generate_ordinal_pattern_te_features: X is empty")
    y_arr = np.asarray(y, dtype=_crit_np_dtype()).ravel()
    if y_arr.shape[0] != len(X):
        raise ValueError(f"generate_ordinal_pattern_te_features: len(y)={y_arr.shape[0]} != len(X)={len(X)}")

    from ._ordinal_pattern_fe_ktc import ordinal_pattern_ids_auto

    encoded: dict[str, np.ndarray] = {}
    raw_recipes: dict[str, dict] = {}
    rng = np.random.default_rng(random_state)
    for tup in col_tuples:
        tup = [c for c in tup if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
        if len(tup) < 2:
            continue
        X_cols = X[tup].to_numpy(dtype=_crit_np_dtype())
        perm_id = ordinal_pattern_ids_auto(X_cols)
        finite = np.isfinite(perm_id)
        if finite.sum() < 2 or float(np.nanstd(perm_id[finite])) <= 1e-12:
            continue  # degenerate: all rows tied, or a single realized pattern - no information

        # OOF fold assignment (same construction as kfold_target_encode_fit): each row's TE value is
        # looked up from a lookup fit on the OTHER folds only, so the emitted TRAIN column is leak-safe.
        n = len(X)
        perm = rng.permutation(n)
        fold_ids = np.empty(n, dtype=np.int64)
        fold_ids[perm] = np.arange(n) % int(n_folds)
        vals = np.full(n, np.nan, dtype=_crit_np_dtype())
        for f in range(int(n_folds)):
            train_mask = fold_ids != f
            test_mask = fold_ids == f
            if not train_mask.any() or not test_mask.any():
                continue
            fold_lookup, fold_global = _fit_perm_id_te_lookup(perm_id[train_mask], y_arr[train_mask], smoothing=smoothing)
            test_pid = perm_id[test_mask]
            vals[test_mask] = _lookup_perm_ids(test_pid, fold_lookup, fold_global)

        name = engineered_name_ordinal_pattern(tup)
        encoded[name] = vals
        full_lookup, full_global = _fit_perm_id_te_lookup(perm_id, y_arr, smoothing=smoothing)
        raw_recipes[name] = {"cols": tuple(tup), "lookup": full_lookup, "global_mean": full_global, "smoothing": float(smoothing)}

    return pd.DataFrame(encoded, index=X.index, copy=False), raw_recipes


def apply_ordinal_pattern_te(X_test: "pd.DataFrame", recipe: dict) -> np.ndarray:
    """Replay one ordinal-pattern-TE column: recompute the perm_id fresh from the raw source columns, then look up its frozen TE value (categories unseen at fit time
    map to ``global_mean``). Reads only X (the lookup itself was built from y at fit time, but the recipe's own stored table is fit-time-frozen and carries no live
    y -> transform() is leak-safe the same way every K-fold-TE recipe in this codebase is)."""
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError(f"apply_ordinal_pattern_te: X_test must be a DataFrame; got {type(X_test).__name__}")
    cols = list(recipe["cols"])
    missing = [c for c in cols if c not in X_test.columns]
    if missing:
        raise KeyError(f"apply_ordinal_pattern_te: missing column(s) {missing} from X_test")
    lookup = recipe["lookup"]
    global_mean = float(recipe["global_mean"])
    X_cols = X_test[cols].to_numpy(dtype=_crit_np_dtype())
    from ._ordinal_pattern_fe_ktc import ordinal_pattern_ids_auto

    perm_id = ordinal_pattern_ids_auto(X_cols)
    return _lookup_perm_ids(perm_id, lookup, global_mean)


def build_ordinal_pattern_te_recipe(*, name: str, cols: Sequence[str], lookup: dict, global_mean: float, smoothing: float) -> "EngineeredRecipe":
    """Frozen recipe for one ordinal-pattern-TE column. Stores the source column tuple + the frozen TE lookup; replay reads only X (recomputes perm_id from the raw
    columns), so transform() is leakage-free."""
    from .engineered_recipes import EngineeredRecipe

    return EngineeredRecipe(
        name=name,
        kind="ordinal_pattern_te",
        src_names=tuple(str(c) for c in cols),
        extra={
            "cols": tuple(str(c) for c in cols),
            "lookup": dict(lookup),
            "global_mean": float(global_mean),
            "smoothing": float(smoothing),
        },
    )


def _apply_ordinal_pattern_te_recipe(recipe, X) -> np.ndarray:
    """Adapter consumed by ``engineered_recipes.apply_recipe``."""
    cols = list(recipe.extra["cols"])
    if isinstance(X, pd.DataFrame):
        X_view = X
    else:
        try:
            import polars as _pl

            if isinstance(X, _pl.DataFrame):
                X_view = pd.DataFrame({c: X[c].to_numpy() for c in cols}, copy=False)
            else:
                X_view = pd.DataFrame({c: np.asarray(X[c]) for c in cols}, copy=False)
        except ImportError:
            X_view = pd.DataFrame({c: np.asarray(X[c]) for c in cols}, copy=False)
    return apply_ordinal_pattern_te(X_view, recipe.extra)


#: Permutations of the max-over-pool null of :func:`significant_reference_pool`, its level and the rows it runs on at most.
REFERENCE_POOL_PERMUTATIONS = 199
REFERENCE_POOL_ALPHA = 0.05
REFERENCE_POOL_MAX_ROWS = 20_000


def _quantile_codes(block: np.ndarray, nbins: int) -> "tuple[np.ndarray, int]":
    """Per-column equal-frequency codes ``0..nbins-1`` of ``block`` (n, p), NaN in its own code ``nbins``; returns ``(codes, n_codes)``."""
    codes = np.empty(block.shape, dtype=np.int64)
    qs = np.linspace(0.0, 1.0, nbins + 1)[1:-1]
    for j in range(block.shape[1]):
        col = block[:, j]
        finite = np.isfinite(col)
        edges = np.unique(np.quantile(col[finite], qs)) if finite.any() else np.empty(0)
        codes[:, j] = np.where(finite, np.searchsorted(edges, np.where(finite, col, 0.0), side="right"), nbins)
    return codes, nbins + 1


def _codes_mi(flat: np.ndarray, y_codes: np.ndarray, p: int, n_codes: int, n_y: int, n: int) -> np.ndarray:
    """Plug-in MI of every column with ``y_codes``: ``flat`` holds ``col * n_codes * n_y + code * n_y`` per (row, col), one bincount for all columns."""
    joint = np.bincount((flat + y_codes[:, None]).ravel(), minlength=p * n_codes * n_y).reshape(p, n_codes, n_y) / n
    px = joint.sum(axis=2, keepdims=True)
    py = joint.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(joint > 0, joint * np.log(joint / (px * py)), 0.0)
    return np.asarray(terms.sum(axis=(1, 2)))


def significant_reference_pool(X: "pd.DataFrame", cols: Sequence[str], y: np.ndarray, *, seed: int = 0) -> "list[str]":
    """The columns of ``cols`` whose plug-in MI with ``y`` exceeds the ``1 - REFERENCE_POOL_ALPHA`` quantile of the maximum MI over ``cols`` under permuted ``y``.

    The family-wise null keeps a column only when its own information about ``y`` is real, so an ordinal pattern is built from signal columns; on the
    NaN-heavy robustness fixture (3 signal + 6 noise columns) the unrestricted top-5 pool put two noise columns into the selected patterns. The columns are
    binned once (10 equal-frequency codes, NaN its own code) and only the joint histogram is redone per shuffle. Rows above ``REFERENCE_POOL_MAX_ROWS`` are
    subsampled (seeded) for the test; the order of ``cols`` is kept.
    """
    from ._fe_frame_device_store import mi_block
    from ._unified_fe_gate import _coerce_y_classes

    cols = list(cols)
    if not cols:
        return cols
    rng = np.random.default_rng(seed)
    n = len(X)
    rows = np.sort(rng.choice(n, REFERENCE_POOL_MAX_ROWS, replace=False)) if n > REFERENCE_POOL_MAX_ROWS else None
    Xs = X.iloc[rows] if rows is not None else X
    y_arr = np.asarray(y)
    _, y_codes = np.unique(np.asarray(_coerce_y_classes(y_arr[rows] if rows is not None else y_arr)), return_inverse=True)
    y_codes = y_codes.astype(np.int64).ravel()
    n_y = int(y_codes.max()) + 1
    codes, n_codes = _quantile_codes(np.asarray(mi_block(Xs, cols, _crit_np_dtype())), 10)
    m, p = codes.shape
    flat = (np.arange(p, dtype=np.int64)[None, :] * n_codes + codes) * n_y
    observed = _codes_mi(flat, y_codes, p, n_codes, n_y, m)
    null_max = np.array([float(_codes_mi(flat, rng.permutation(y_codes), p, n_codes, n_y, m).max()) for _ in range(REFERENCE_POOL_PERMUTATIONS)])
    threshold = float(np.quantile(null_max, 1.0 - REFERENCE_POOL_ALPHA))
    return [c for c, mi in zip(cols, observed) if float(mi) > threshold]


#: Shuffles of the conditioner per candidate in ``conditioner_null_keep``.
CONDITIONER_NULL_PERMUTATIONS = 30


def conditioner_null_keep(
    X: "pd.DataFrame",
    enc_df: "pd.DataFrame",
    names: Sequence[str],
    recipes: "dict[str, dict]",
    y: np.ndarray,
    generate: Callable[..., Any],
    *,
    seed: int = 0,
) -> "list[str]":
    """The conditional columns of ``names`` (recipes with ``x_i`` conditioned on ``x_j``) whose MI with ``y`` beats the same column rebuilt with ``x_j`` shuffled.

    A conditioner without information about ``x_i``'s relation to ``y`` only dithers the column (``s2__cond_resid_by__n5`` ~ ``s2``): shuffling it leaves the
    MI where it was, so the column is rejected. A real conditioner can carry no marginal information about ``y`` (``income - E[income | age]`` with ``y``
    independent of ``age``): shuffling it collapses the column to the raw source and the MI drops, so the column is kept. Requiring the conditioner itself to
    clear a marginal null (the earlier pool filter) removed exactly those. Per candidate the bound is ``mean + z * sd`` of the shuffled MIs with a Bonferroni
    ``z`` over the candidates that beat their raw source (the others are dropped untested). Rows above ``REFERENCE_POOL_MAX_ROWS`` are subsampled (seeded).
    ``generate(frame, cols)`` rebuilds ``(enc_df, recipes)`` like the family's generator.
    """
    from scipy.stats import norm

    from ._fe_frame_device_store import mi_block
    from ._unified_fe_gate import _coerce_y_classes

    names = [nm for nm in names if nm in recipes and nm in enc_df.columns]
    if not names:
        return []
    rng = np.random.default_rng(seed)
    n = len(X)
    rows = np.sort(rng.choice(n, REFERENCE_POOL_MAX_ROWS, replace=False)) if n > REFERENCE_POOL_MAX_ROWS else None
    Xs = X.iloc[rows] if rows is not None else X
    y_arr = np.asarray(y)
    _, y_codes = np.unique(np.asarray(_coerce_y_classes(y_arr[rows] if rows is not None else y_arr)), return_inverse=True)
    y_codes = y_codes.astype(np.int64).ravel()
    n_y = int(y_codes.max()) + 1

    def _mis(frame: "pd.DataFrame", cols: Sequence[str]) -> np.ndarray:
        """Plug-in MI with ``y`` of every candidate column of ``frame`` (10 equal-frequency codes, NaN its own code)."""
        codes, n_codes = _quantile_codes(np.asarray(mi_block(frame, list(cols), _crit_np_dtype())), 10)
        m, p = codes.shape
        flat = (np.arange(p, dtype=np.int64)[None, :] * n_codes + codes) * n_y
        return np.asarray(_codes_mi(flat, y_codes, p, n_codes, n_y, m))

    enc_s = enc_df.iloc[rows] if rows is not None else enc_df
    observed = _mis(enc_s[names], names)
    # Only a column that beats its own raw source can pass the MI gate that follows, so only those are tested; the rest would spend the Bonferroni budget of the
    # real ones (the skewed two-bin fixture's ``xi | xj`` clears its shuffled conditioner by about 2.5 sd).
    sources = list(dict.fromkeys(recipes[nm]["x_i"] for nm in names))
    source_mi = dict(zip(sources, _mis(Xs[sources].reset_index(drop=True), sources)))
    beats = [float(obs) > float(source_mi[recipes[nm]["x_i"]]) for nm, obs in zip(names, observed)]
    names = [nm for nm, b in zip(names, beats) if b]
    observed = np.asarray([obs for obs, b in zip(observed, beats) if b])
    if not names:
        return []
    null = np.empty((CONDITIONER_NULL_PERMUTATIONS, len(names)))
    # Each conditioner is shuffled on its own: a column is usually also the source of other candidates, and shuffling it there would destroy those sources.
    for c in dict.fromkeys(recipes[nm]["x_j"] for nm in names):
        idx = [i for i, nm in enumerate(names) if recipes[nm]["x_j"] == c]
        sub = [names[i] for i in idx]
        cols = list(dict.fromkeys([*(recipes[nm]["x_i"] for nm in sub), c]))
        base = Xs[cols].reset_index(drop=True)
        for k in range(CONDITIONER_NULL_PERMUTATIONS):
            shuffled = base.copy()
            shuffled[c] = base[c].to_numpy()[rng.permutation(len(base))]
            rebuilt, _ = generate(shuffled, cols)
            null[k, idx] = _mis(rebuilt.reindex(columns=sub), sub)
    z = max(2.0, float(norm.isf(REFERENCE_POOL_ALPHA / len(names))))
    bound = null.mean(axis=0) + z * null.std(axis=0, ddof=1)
    return [nm for nm, obs, b in zip(names, observed, bound) if float(obs) > float(b)]


def hybrid_ordinal_pattern_te_fe(
    X: "pd.DataFrame",
    y: np.ndarray,
    *,
    num_cols: Optional[Sequence[str]] = None,
    k: int = 3,
    max_cols_for_tuples: int = 5,
    n_folds: int = 5,
    smoothing: float = 10.0,
    top_k: int = 5,
    mi_gate: bool = True,
    mi_gate_top_k: Optional[int] = None,
    random_state: int = 0,
    reject_sink: Optional[Callable[..., None]] = None,
    significant_pool: bool = True,
) -> "tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame]":
    """End-to-end ordinal-pattern FE: bound the column pool by top raw-MI (mirrors the existing triplet/quadruplet arity-cap cost guard), enumerate all
    C(max_cols_for_tuples, k) tuples among them, K-fold-TE-encode each tuple's ordinal pattern, MI-gate against the raw baseline, keep top ``top_k``.

    With ``significant_pool`` (default) only columns whose own MI with ``y`` clears the max-over-pool permutation null enter a tuple
    (:func:`significant_reference_pool`): a pure-noise column no longer rides into a pattern as its random "dither reference" and from there, under
    ``redundancy_policy='emit_both'``, into the raw output. ``False`` keeps the plain top-MI pool (an explicit ``fe_ordinal_pattern_cols`` list).

    Returns ``(X_aug, appended, recipes, scores)``. ``y`` is consumed only by the tuple-ranking +
    OOF encoding + MI gate; recipes carry a frozen (fit-time) lookup table, not ``y`` itself.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"hybrid_ordinal_pattern_te_fe: X must be a pandas DataFrame; got {type(X).__name__}")
    if num_cols is None or len(num_cols) == 0:
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    else:
        num_cols = [c for c in num_cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    if len(num_cols) < int(k):
        return X, [], [], pd.DataFrame()

    if y is None:
        return X, [], [], pd.DataFrame()  # the out-of-fold target encoding needs y
    from ._extra_fe_families import _top_mi_num_cols  # lazy: break parent<->sibling cycle

    num_cols = _top_mi_num_cols(X, num_cols, y, max_cols_for_tuples)
    if significant_pool:
        num_cols = significant_reference_pool(X, num_cols, y, seed=random_state)
    if len(num_cols) < int(k):
        return X, [], [], pd.DataFrame()

    col_tuples = list(combinations(num_cols, int(k)))
    enc_df, raw_recipes = generate_ordinal_pattern_te_features(X, col_tuples, y, n_folds=n_folds, smoothing=smoothing, random_state=random_state)
    if enc_df.empty:
        return X, [], [], pd.DataFrame()

    winners = list(enc_df.columns)
    if mi_gate:
        from ._unified_fe_gate import local_mi_gate

        _gate_top_k = int(mi_gate_top_k) if mi_gate_top_k is not None and mi_gate_top_k > 0 else int(top_k)
        winners = local_mi_gate(enc_df, y, raw_X=X, top_k=_gate_top_k, reject_sink=reject_sink)
    else:
        winners = winners[: int(top_k)]
    if not winners:
        return X, [], [], pd.DataFrame()

    X_aug = pd.concat([X, enc_df[winners]], axis=1)
    recipes = [
        build_ordinal_pattern_te_recipe(
            name=name,
            cols=raw_recipes[name]["cols"],
            lookup=raw_recipes[name]["lookup"],
            global_mean=raw_recipes[name]["global_mean"],
            smoothing=raw_recipes[name]["smoothing"],
        )
        for name in winners
    ]
    return X_aug, winners, recipes, enc_df
