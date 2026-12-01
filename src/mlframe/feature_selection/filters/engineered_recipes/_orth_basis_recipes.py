"""Replay + builders for the orthogonal-basis engineered-recipe kinds.

Houses the orth-univariate / orth-pair-cross / orth-diff-basis / orth-cluster-basis
and the B-spline / Fourier recipe ``_apply_*`` + ``build_*`` functions, plus the
shared basis-eval + Cox-de Boor B-spline helpers. The ``apply_recipe`` dispatcher
in the parent ``engineered_recipes`` lazy-imports these; the ``EngineeredRecipe``
dataclass + ``_extract_column`` are lazy-imported in-body to avoid a cycle.
"""
from __future__ import annotations

from typing import cast
from typing import TYPE_CHECKING, Any, Optional

from types import MappingProxyType

import logging
import threading
import weakref
from collections import OrderedDict

import numpy as np
from numba import njit, prange
from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.numeric_floors import SD_FLOOR

logger = logging.getLogger(__name__)


def _batch_nan_fill(vals: np.ndarray, finite: np.ndarray, kind: str) -> float:
    """Mean of the finite entries of the REPLAYED batch, the legacy fallback for a recipe stored without ``nan_fill``; warns because it is batch-dependent."""
    log_throttle(
        logger, "orth_basis_recipes.legacy_nan_fill." + kind, logging.WARNING,
        "%s recipe has no stored nan_fill (legacy pickle): NaN rows are filled with the mean of the batch being replayed, so the same row can encode "
        "differently depending on the other rows; re-fit or call freeze_orth_fit_stats to store the fit-time fill.", kind, max_count=1,
    )
    return float(np.nanmean(vals[finite])) if finite.any() else 0.0


@njit(cache=True, parallel=True, nogil=True)
def _fourier_linear_sincos_njit(vals: np.ndarray, lo: float, span: float, freq: float, is_sin: bool) -> np.ndarray:
    """Fused replay of the ``arg='linear', power=1`` orth_fourier branch: ``sin/cos(2*pi*freq*(x-lo)/span)``
    with NaN/inf outputs zeroed, in ONE prange pass instead of the numpy form's separate
    subtract/divide/multiply/(sin|cos)/nan_to_num passes. ``vals`` must already have non-finite inputs
    filled (the caller's isfinite-mask/fill step, kept in numpy since it needs a reduction over the whole
    array first); this kernel only fuses the per-element trig chain."""
    n = vals.shape[0]
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    out = np.empty(n, dtype=np.float64)
    two_pi_freq = 2.0 * np.pi * freq
    for i in prange(n):
        z = (vals[i] - lo) / span
        ang = two_pi_freq * z
        v = np.sin(ang) if is_sin else np.cos(ang)
        if not np.isfinite(v):
            v = 0.0
        out[i] = v
    return out

if TYPE_CHECKING:
    from . import EngineeredRecipe


# ---------------------------------------------------------------------------
# Layer 23: orthogonal-polynomial univariate / pair-cross recipes
# ---------------------------------------------------------------------------
#
# These replay the engineered columns produced by ``hybrid_orth_mi_fe`` /
# ``hybrid_orth_mi_pair_fe`` from ``_orthogonal_univariate_fe.py``. Both
# routes are CLOSED-FORM functions of the source column(s) alone - the MI
# scoring that picked them at fit time consumed y, but the column value
# itself does not depend on y. Replay therefore reads only X.
#
# extra layout:
# * orth_univariate : {basis: str, degree: int}
# * orth_pair_cross : {basis_i: str, basis_j: str, deg_a: int, deg_b: int}


def _apply_orth_pre_transform(x: np.ndarray, pre_transform: str, sd: Optional[float] = None) -> np.ndarray:
    """Layer 58 per-column pre-transform: optionally reshape the
    raw column BEFORE the basis-domain preprocess kicks in. Supported values:

    * ``"raw"``  - identity (no pre-transform; legacy Layer 21/57 path)
    * ``"log_abs"``  - ``log(|x| + 1e-12)`` - captures heavy-tail log-normal
                        targets where raw Hermite z-score collapses the signal.
    * ``"sqrt_abs"`` - ``sign(x) * sqrt(|x|)`` - mild non-linear stretch.
    * ``"tanh"``  - ``tanh(x / max(std, 1e-12))`` - bounded mapping; pairs
                        well with Chebyshev/Legendre on otherwise-unbounded
                        inputs.

    Replay invariant: stateless given x + pre_transform name + the frozen fit-time std (``sd``, written by ``freeze_orth_fit_stats``). Recipes without a frozen
    std fall back to the std of the replayed batch, which differs from the fit-time one on any row slice. Unknown
    values fall back to identity with a logger warning rather than raising.
    """
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    x = np.asarray(x, dtype=np.float64)
    if pre_transform in (None, "", "raw", "identity"):
        return np.asarray(x)
    if pre_transform == "log_abs":
        return np.asarray(np.log(np.abs(x) + 1e-12))
    if pre_transform == "sqrt_abs":
        return np.asarray(np.sign(x) * np.sqrt(np.abs(x)))
    if pre_transform == "tanh":
        if sd is None:  # legacy recipes (no frozen std): the replay batch's own std
            sd = float(np.std(x))
        return cast("np.ndarray", np.tanh(x / sd) if sd > SD_FLOOR else np.tanh(x))
    # Unknown - warn and fall back to identity. Avoids raising at replay
    # time on pickles produced by older clients that introduced bespoke
    # tags; the worst case is one orth column that's the wrong shape, which
    # downstream MRMR will deselect on the next refit.
    import logging as _lg_pretrans
    _lg_pretrans.getLogger(__name__).warning(
        "_apply_orth_pre_transform: unknown pre_transform %r; falling back " "to identity.",
        pre_transform,
    )
    return x


_F64_MEMO: "OrderedDict[tuple, tuple]" = OrderedDict()  # (id of the frame matrix, address, shape, strides, dtype) -> (weak reference to that matrix, the column widened to double, read-only)
_F64_MEMO_LOCK = threading.Lock()
_F64_MEMO_MAX_BYTES = 96 << 20
_F64_MEMO_MIN_ROWS = 100_000


# Intentional float64: the widening helper of the recipe evaluator (fit/replay bit-identity contract)
def _as_float64(x: np.ndarray) -> np.ndarray:
    """``np.asarray(x, dtype=np.double)``, with the widened copy of a long column that is a VIEW of a frame matrix kept for the next recipe replayed on it.

    The lazy engineered columns of one source (its ``He2``, ``He3`` and Fourier columns are replayed one after the other) each widened the same strided float32 column to a contiguous double one: a cache
    line an element, 8 ms of the 24 ms a replay at 500000 rows. The entry is keyed by the matrix the view lives in (a weak reference guards a recycled id: the entry is used only while that very matrix
    is alive), the view's address, shape and strides, and is read-only, so a caller that wrote into it would fail instead of corrupting the next replay. A column that is not a view, or already a
    contiguous double one, is converted exactly as before."""
    base = x.base
    if base is None or x.shape[0] < _F64_MEMO_MIN_ROWS or x.ndim != 1 or (x.dtype == np.float64 and x.flags.c_contiguous):  # Intentional float64: nothing to widen
        return np.asarray(x, dtype=np.float64)  # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    key = (id(base), x.__array_interface__["data"][0], x.shape, x.strides, x.dtype.str)
    with _F64_MEMO_LOCK:
        entry = _F64_MEMO.get(key)
        if entry is not None and entry[0]() is base:
            _F64_MEMO.move_to_end(key)
            return cast(np.ndarray, entry[1])
    out = np.ascontiguousarray(x, dtype=np.float64)  # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    try:
        ref = weakref.ref(base)
    except TypeError:  # best-effort: a base that cannot be weakly referenced gets the converted array without a memo entry
        return out
    out.flags.writeable = False
    with _F64_MEMO_LOCK:
        _F64_MEMO[key] = (ref, out)
        held = sum(int(v[1].nbytes) for v in _F64_MEMO.values())
        while len(_F64_MEMO) > 1 and held > _F64_MEMO_MAX_BYTES:
            _k, old = _F64_MEMO.popitem(last=False)  # evict-ok: a miss widens the column again
            held -= int(old[1].nbytes)
    return out


def _eval_orth_basis_column(
    x: np.ndarray,
    basis: str,
    degree: int,
    *,
    pre_transform: str = "raw",
    preprocess_params: Optional[dict] = None,
    nan_fill: Optional[float] = None,
    pre_sd: Optional[float] = None,
) -> np.ndarray:
    """Preprocess x to the basis domain (z-score for hermite, min-max for
    legendre/chebyshev, shift for laguerre), then evaluate the single basis
    function of the given degree via a one-hot coefficient vector.

    Mirrors ``_orthogonal_univariate_fe._evaluate_basis_column`` so that
    transform()-time replay produces the SAME value as fit-time generation.
    Lazy import of ``hermite_fe`` keeps the recipes module dependency-light.

    Layer 58: optional ``pre_transform`` applied to the column
    BEFORE the basis preprocess (log|x| for heavy-tail, tanh for bounded
    mapping, etc.). ``pre_transform='raw'`` (default) keeps Layer 21/57
    byte-identical - existing recipes deserialized without the field
    behave unchanged.

    BUG2 FIX: ``preprocess_params`` carries the FROZEN fit-time
    basis-preprocess statistics (z-score mean/std, min-max lo/hi, or shift lo,
    plus any robust clip). When present the basis axis is rebuilt with the
    basis ``apply`` function from these frozen params instead of REFITTING the
    axis from ``x`` - so a row-slice transform replays BYTE-EXACTLY against the
    full-frame transform (a refit-from-slice recomputed mean/std drifting the
    z-score by ~1e-3, which after the downstream quantisation produced a
    |delta|=1 bin drift on a nested ``a__He2`` sub-operand). ``None`` (legacy /
    pre-fix pickles) falls back to the refit path, byte-identical to before.
    """
    from ..hermite_fe.shared import eval_basis_cell
    from mlframe.feature_selection.filters.hermite_fe.shared import POLY_BASES as _POLY_BASES
    basis_info = _POLY_BASES[basis]
    fit_fn = basis_info["fit"]
    # NaN-safe: mirror fit-time finite-mask behaviour. Fit-time uses the
    # COLUMN mean to fill NaN before z-score / min-max. Test-time must use
    # the SAME fill so the basis-evaluation parity holds row-by-row when the
    # train and test frames disagree on which rows are NaN. The hybrid FE
    # path uses ``np.nanmean`` on the column at fit time; we replicate.
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    x = _as_float64(x)
    finite_mask = np.isfinite(x)
    if not finite_mask.all():
        fill = nan_fill if nan_fill is not None else _batch_nan_fill(x, finite_mask, "orth_univariate")
        x = np.where(finite_mask, x, fill)
    # Layer 58: optional pre-transform before basis preprocess. Identity
    # when ``pre_transform='raw'`` (default) - legacy bit-exact path.
    x = _apply_orth_pre_transform(x, pre_transform, sd=pre_sd)
    # The pre-transform can produce non-finite values for pathological inputs
    # (e.g. log(0) when caller passed a value at the floor); guard with one
    # more NaN-safe fill so the basis preprocess (z-score / min-max) doesn't
    # propagate NaN through every downstream column.
    finite_mask2 = np.isfinite(x)
    if not finite_mask2.all():
        fill2 = float(np.nanmean(x[finite_mask2])) if finite_mask2.any() else 0.0
        x = np.where(finite_mask2, x, fill2)
    if preprocess_params is not None:
        # BUG2 FIX: replay the basis axis from the FROZEN fit-time params (no
        # data-dependent refit -> byte-exact on any row-slice).
        apply_fn = basis_info["apply"]
        # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
        z = apply_fn(np.asarray(x, dtype=np.float64), preprocess_params)
        params = preprocess_params
    else:
        z, params = fit_fn(x)
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    z = np.ascontiguousarray(z, dtype=np.float64)
    return eval_basis_cell(basis, z, int(degree), params)


def _basis_cache_key(
    name: str, basis: str, degree: int, pre_transform: str, preprocess_params: Optional[dict], nan_fill: Optional[float] = None, pre_sd: Optional[float] = None,
) -> tuple:
    """Cache key for one hub-operand basis evaluation, scoped to ONE ``transform()`` call's ``basis_cache``.

    Content-keyed (not ``id(preprocess_params)``): sibling recipes sharing the same source column each carry
    their OWN frozen copy of ``preprocess_params`` (``_freeze_preprocess_params`` allocates a fresh dict per
    recipe build), so an identity-based key would never hit across recipes even when the values are identical.
    ``preprocess_params`` is a small flat float dict (z-score mean/std or min-max lo/hi), so hashing its sorted
    items is cheap relative to the ``polyeval_dispatch`` work it lets us skip."""
    pp_key = None if not preprocess_params else tuple(sorted(preprocess_params.items()))
    return (name, basis, degree, pre_transform, pp_key, nan_fill, pre_sd)


def _apply_orth_univariate(
    recipe: EngineeredRecipe, X: Any,
    col_cache: "dict[str, np.ndarray] | None" = None,
    basis_cache: "dict[tuple, np.ndarray] | None" = None,
) -> np.ndarray:
    """Replay an orthogonal-polynomial univariate column: extract the
    source column, evaluate basis_n(z) where z is the per-basis preprocessed
    value. Stateless given the stored basis + degree; no y reference.

    ``col_cache`` / ``basis_cache``: optional dicts shared across every recipe replayed in ONE ``transform()``
    call (see ``apply_recipe``). ``col_cache`` dedupes the raw ``_extract_column`` pull; ``basis_cache`` dedupes
    the basis evaluation itself for a hub column shared by several ``orth_univariate`` / ``orth_pair_cross``
    recipes at the SAME ``(basis, degree)``.
    """
    from . import _extract_column
    if len(recipe.src_names) != 1:
        raise ValueError(f"orth_univariate recipe '{recipe.name}' must have exactly 1 " f"src_names; got {len(recipe.src_names)}")
    for key in ("basis", "degree"):
        if key not in recipe.extra:
            raise KeyError(f"orth_univariate recipe '{recipe.name}' missing '{key}' " f"in extra. Re-fit MRMR to regenerate.")
    src_name = recipe.src_names[0]
    basis = str(recipe.extra["basis"])
    degree = int(recipe.extra["degree"])
    # Layer 58: optional pre-transform applied to the raw column
    # before the basis preprocess. Default ``"raw"`` (identity) keeps recipes
    # produced by Layer 21/57 byte-identical - existing pickles missing the
    # ``pre_transform`` key replay unchanged.
    pre_transform = str(recipe.extra.get("pre_transform", "raw"))
    # BUG2 FIX: frozen fit-time basis-preprocess params (if the
    # recipe was built with them) make replay byte-exact on any row-slice.
    preprocess_params = recipe.extra.get("preprocess_params")
    if basis_cache is not None:
        _key = _basis_cache_key(src_name, basis, degree, pre_transform, preprocess_params, recipe.extra.get("nan_fill"), recipe.extra.get("pre_sd"))
        _cached = basis_cache.get(_key)
        if _cached is not None:
            return _univariate_output(_cached)
    vals = _extract_column(X, src_name, col_cache=col_cache)
    out = _eval_orth_basis_column(
        vals, basis, degree, pre_transform=pre_transform,
        preprocess_params=preprocess_params,
        nan_fill=recipe.extra.get("nan_fill"), pre_sd=recipe.extra.get("pre_sd"),
    )
    if basis_cache is not None:
        basis_cache[_key] = out  # the cache keeps the double-precision basis values: the pair-cross recipes multiply them
    return _univariate_output(out)


def _univariate_output(values: np.ndarray) -> np.ndarray:
    """The column a univariate recipe hands back: the basis is EVALUATED in double (the recurrence is 5 to 40 times more accurate than in float32 at degrees 3 to 10), and the
    result is returned at the fit's float dtype, so the stored column is half the size. Fit and replay round the same double value the same way, so they stay identical;
    ``MLFRAME_ORTH_UNIVARIATE_OUT_F64=1`` returns the double values."""
    import os

    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    if os.environ.get("MLFRAME_ORTH_UNIVARIATE_OUT_F64", "0").strip() == "1":
        return values
    dt = np.dtype(_crit_np_dtype())
    return values.astype(dt, copy=False) if dt.itemsize < values.dtype.itemsize else values


def _apply_orth_pair_cross(
    recipe: EngineeredRecipe, X: Any,
    col_cache: "dict[str, np.ndarray] | None" = None,
    basis_cache: "dict[tuple, np.ndarray] | None" = None,
) -> np.ndarray:
    """Replay a pair-cross-basis column: extract both source columns,
    evaluate basis_a^{deg_a}(z_i) * basis_b^{deg_b}(z_j). Stateless given
    the stored bases + degrees; no y reference.

    ``col_cache`` / ``basis_cache``: see ``_apply_orth_univariate``. The per-operand basis evaluation depends
    only on ``(name, basis, degree, preprocess_params)``, not on the pair partner, so a hub operand shared by
    several ``orth_pair_cross`` recipes (e.g. ``(i,j1)``, ``(i,j2)``, ...) evaluates its ``i``-side basis once.
    """
    from . import _extract_column
    if len(recipe.src_names) != 2:
        raise ValueError(f"orth_pair_cross recipe '{recipe.name}' must have exactly 2 " f"src_names; got {len(recipe.src_names)}")
    for key in ("basis_i", "basis_j", "deg_a", "deg_b"):
        if key not in recipe.extra:
            raise KeyError(f"orth_pair_cross recipe '{recipe.name}' missing '{key}' " f"in extra. Re-fit MRMR to regenerate.")
    name_i, name_j = recipe.src_names
    basis_i = str(recipe.extra["basis_i"])
    basis_j = str(recipe.extra["basis_j"])
    deg_a = int(recipe.extra["deg_a"])
    deg_b = int(recipe.extra["deg_b"])
    # BUG2 FIX: frozen per-operand fit-time preprocess params.
    pp_i = recipe.extra.get("preprocess_params_i")
    pp_j = recipe.extra.get("preprocess_params_j")

    def _eval_side(name: str, basis: str, degree: int, pp: Optional[dict]) -> np.ndarray:
        """Evaluate (or fetch from ``basis_cache``) one operand's raw polynomial-basis column."""
        if basis_cache is not None:
            _key = _basis_cache_key(name, basis, degree, "raw@crit", pp)
            _cached = basis_cache.get(_key)
            if _cached is not None:
                return _cached
        # Cast to _crit_np_dtype() (f32 under the default MLFRAME_CRIT_DTYPE_RELAXED) to match
        # generate_pair_cross_basis_features's operand dtype at fit time - _extract_column returns
        # the column's native dtype (float64 for a plain numeric frame) with no cast, so without this
        # replay would run the basis recurrence at a different precision than fit even though both
        # read the identical row values, reproducing the fit/replay drift bug documented in
        # _orthogonal_univariate_fe/_orth_pair_cross_fe.py's own value-construction comment.
        from .._fe_usability_signal import _crit_np_dtype
        _vals = np.asarray(_extract_column(X, name, col_cache=col_cache), dtype=_crit_np_dtype())
        _out = _eval_orth_basis_column(_vals, basis, degree, preprocess_params=pp)
        if basis_cache is not None:
            basis_cache[_key] = _out
        return _out

    h_a = _eval_side(name_i, basis_i, deg_a, pp_i)
    h_b = _eval_side(name_j, basis_j, deg_b, pp_j)
    # Match fit-time NaN/Inf scrubbing in ``generate_pair_cross_basis_features`` (the twin fit-time
    # generator): a high-degree basis product can overflow, and unlike ``_apply_unary_binary`` this
    # replay path had no downstream scrub at all.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        out = h_a * h_b
    return np.asarray(np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0))


def _freeze_preprocess_params(params: Optional[dict]) -> Optional[dict]:
    """Coerce fit-time basis-preprocess params to a JSON-light, pickle-stable
    dict of plain floats so the frozen recipe compares equal byte-for-byte and
    survives pickle round-trips. ``None`` -> ``None`` (legacy refit path)."""
    if not params:
        return None
    out: dict = {}
    for k, v in params.items():
        if v is None:
            continue
        if np.ndim(v) > 0:
            # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
            out[str(k)] = tuple(float(t) for t in np.asarray(v, dtype=np.float64).ravel())  # centres / thresholds of rbf and sigmoid
        else:
            out[str(k)] = float(v)
    return out or None


def build_orth_univariate_recipe(
    *,
    name: str,
    src_name: str,
    basis: str,
    degree: int,
    pre_transform: str = "raw",
    preprocess_params: Optional[dict] = None,
) -> EngineeredRecipe:
    """Frozen recipe for one orthogonal-polynomial univariate column
    ``basis_n(preprocess(pre_transform(X[src_name])))``. Replay is closed-form
    and deterministic; no y reference is captured.

    ``pre_transform`` defaults to ``"raw"`` (identity) so Layer 21/57
    recipes remain byte-identical. Layer 58 routing FE picks one of
    ``"raw" | "log_abs" | "sqrt_abs" | "tanh"`` per surviving column.
    """
    from . import EngineeredRecipe
    extra = {"basis": str(basis), "degree": int(degree)}
    # Only write the field when the caller picked a non-default value so
    # legacy pickles continue to compare equal byte-for-byte (the recipe's
    # ``__eq__`` walks ``extra`` content).
    if pre_transform and pre_transform != "raw":
        extra["pre_transform"] = str(pre_transform)
    # BUG2 FIX: freeze the fit-time basis-preprocess params into the
    # recipe so transform() replays the axis byte-exactly (no slice-vs-full mean/std
    # refit drift). Omitted when None so legacy recipes stay byte-equal.
    _pp = _freeze_preprocess_params(preprocess_params)
    if _pp is not None:
        extra["preprocess_params"] = _pp
    return EngineeredRecipe(
        name=name,
        kind="orth_univariate",
        src_names=(src_name,),
        extra=extra,
    )


def build_orth_pair_cross_recipe(
    *, name: str, src_a_name: str, src_b_name: str,
    basis_i: str, basis_j: str, deg_a: int, deg_b: int,
    preprocess_params_i: Optional[dict] = None,
    preprocess_params_j: Optional[dict] = None,
) -> EngineeredRecipe:
    """Frozen recipe for one cross-basis pair column
    ``basis_i^{deg_a}(preprocess(X[a])) * basis_j^{deg_b}(preprocess(X[b]))``.
    """
    from . import EngineeredRecipe
    extra = {
        "basis_i": str(basis_i),
        "basis_j": str(basis_j),
        "deg_a": int(deg_a),
        "deg_b": int(deg_b),
    }
    # BUG2 FIX: freeze each operand's fit-time preprocess params.
    _ppi = _freeze_preprocess_params(preprocess_params_i)
    _ppj = _freeze_preprocess_params(preprocess_params_j)
    if _ppi is not None:
        extra["preprocess_params_i"] = _ppi
    if _ppj is not None:
        extra["preprocess_params_j"] = _ppj
    return EngineeredRecipe(
        name=name,
        kind="orth_pair_cross",
        src_names=(src_a_name, src_b_name),
        extra=extra,
    )


def build_orth_diff_basis_recipe(
    *, name: str, col_a: str, col_b: str,
    basis: str, degree: int, pre_transform: str = "raw",
    preprocess_params: Optional[dict] = None,
) -> EngineeredRecipe:
    """Layer 59: frozen recipe for one diff-basis column
    ``basis_degree(preprocess(pre_transform(X[col_a] - X[col_b])))``.

    The diff orientation is FIXED as ``col_a - col_b`` so the recipe replays
    deterministically; reversing the column order yields a sign-flipped
    column which the MI scorer treats as a distinct candidate. Replay is a
    pure function of X (no y reference). ``pre_transform`` defaults to
    ``"raw"`` so the field is omitted from ``extra`` on the legacy path,
    keeping recipe byte-equality with earlier diff-basis pickles that pre-
    date the pre-transform feature.
    """
    from . import EngineeredRecipe
    extra = {"basis": str(basis), "degree": int(degree)}
    if pre_transform and pre_transform != "raw":
        extra["pre_transform"] = str(pre_transform)
    # REPLAY-FIDELITY FIX: freeze the fit-time basis-preprocess params of the diff so
    # replay reproduces the axis byte-exactly (no slice-vs-full refit drift). Omitted when None so
    # legacy diff-basis pickles stay byte-equal.
    _pp = _freeze_preprocess_params(preprocess_params)
    if _pp is not None:
        extra["preprocess_params"] = _pp
    return EngineeredRecipe(
        name=name,
        kind="orth_diff_basis",
        src_names=(str(col_a), str(col_b)),
        extra=extra,
    )


def build_orth_cluster_basis_recipe(
    *, name: str, members: tuple[str, ...],
    basis: str, degree: int, aggregator: str = "mean_z",
    agg_stats: dict | None = None, basis_params: dict | None = None,
) -> EngineeredRecipe:
    """Layer 61: frozen recipe for one per-cluster shared-
    basis column ``basis_degree(preprocess(aggregator(members)))``.

    The member tuple is stored in deterministic (sorted) order so the
    aggregate orientation matches fit time exactly. ``aggregator`` is
    one of ``mean_z`` / ``median_z`` / ``pc1`` - see
    :func:`compute_cluster_aggregate` in the cluster-basis FE module.
    Replay is a pure function of X (no y reference).

    2026-06-03 (audit cluster-aggregate-6/7): persist the fit-time aggregate
    stats (``agg_stats`` = per-member mean/std/signs + combiner weights) and the
    basis preprocess params (``basis_params`` = e.g. z-score mean/std) so replay
    APPLIES them rather than refitting on the test distribution -> byte parity
    under train/test drift. Both are plain float lists/dicts (recipe-__eq__- and
    pickle-safe). Omitted when absent so legacy recipes (which fall back to the
    refit path with a warning) are unaffected.
    """
    from . import EngineeredRecipe
    if len(members) < 2:
        raise ValueError(f"build_orth_cluster_basis_recipe: ``members`` must have >=2 " f"entries (cluster, not singleton); got {len(members)}.")
    extra = {
        "basis": str(basis),
        "degree": int(degree),
        "aggregator": str(aggregator),
    }
    if agg_stats is not None:
        extra["agg_stats"] = agg_stats
    if basis_params is not None:
        extra["basis_params"] = dict(basis_params)
    return EngineeredRecipe(
        name=name,
        kind="orth_cluster_basis",
        src_names=tuple(str(m) for m in members),
        extra=extra,
    )


@njit(cache=True, nogil=True, parallel=True)
def _bspline_basis_njit(zc: np.ndarray, knots: np.ndarray, idx: int, degree: int) -> np.ndarray:
    """``B_{idx,degree}`` at the clipped points ``zc`` by the Cox-de Boor triangle, one point per parallel iteration, with the same operations in the same order as the recursive numpy form (so the values are equal)."""
    n = zc.shape[0]
    out = np.zeros(n, dtype=np.float64)  # Intentional float64: spline values at full precision (fit and replay agree)
    for r in prange(n):
        z = zc[r]
        # Intentional float64: Cox-de Boor triangle at full precision (fit and replay agree)
        tri = np.zeros((degree + 1, degree + 1), dtype=np.float64)  # tri[p, j] = B_{idx + j, p}(z)
        for j in range(degree + 1):
            tri[0, j] = 1.0 if (z >= knots[idx + j] and z < knots[idx + j + 1]) else 0.0
        for p in range(1, degree + 1):
            for j in range(degree + 1 - p):
                i = idx + j
                d1 = knots[i + p] - knots[i]
                d2 = knots[i + p + 1] - knots[i + 1]
                v = 0.0
                if d1 > 1e-12:
                    v = v + ((z - knots[i]) / d1) * tri[p - 1, j]
                if d2 > 1e-12:
                    v = v + ((knots[i + p + 1] - z) / d2) * tri[p - 1, j + 1]
                tri[p, j] = v
        out[r] = tri[degree, 0]
    return out


def _bspline_basis_values(z: np.ndarray, knots: np.ndarray, idx: int, degree: int = 3) -> np.ndarray:
    """Evaluate the ``idx``-th cubic B-spline basis function at points ``z`` (Cox-de Boor, full augmented ``knots`` vector, eval points clipped into ``[knots[degree] + 1e-12, knots[nk - degree - 1] - 1e-12]``); shape ``(n,)``.

    The compiled twin of ``_bspline_basis_values_numpy`` (kept below as the oracle) and of the GPU-resident ``_extra_basis_resident._bspline_col_gpu``: the recursive numpy form made ~10 temporary arrays per call (5 s of a 15 s extra-basis scan at 100000 rows x 100 columns).
    """
    # Intentional float64: the spline is evaluated at full precision (fit and replay agree)
    z = np.asarray(z, dtype=np.float64)
    # Intentional float64: the knot vector is kept at full precision, like the points
    knots = np.ascontiguousarray(knots, dtype=np.float64)
    nk = knots.shape[0]
    degree = int(degree)
    lo_c = float(knots[degree]) + 1e-12
    hi_c = float(knots[nk - degree - 1]) - 1e-12
    zc = np.ascontiguousarray(np.clip(z, lo_c, hi_c))
    return cast(np.ndarray, _bspline_basis_njit(zc, knots, int(idx), degree))


def _bspline_basis_values_numpy(z: np.ndarray, knots: np.ndarray, idx: int, degree: int = 3) -> np.ndarray:
    """The numpy twin of :func:`_bspline_basis_values` (kept as its test oracle): evaluate the ``idx``-th cubic B-spline basis function at points ``z``.

    Uses the Cox-de Boor recursion, fully vectorised across all points at once (no
    per-point Python loop): this is the CPU/numpy twin of the GPU-resident
    ``_orthogonal_univariate_fe/_extra_basis_resident.py::_bspline_col_gpu`` - same
    memoised recursion ``B_{i,0}(z) = 1[knots[i] <= z < knots[i+1]]`` then
    ``B_{i,p} = (z-k_i)/(k_{i+p}-k_i) B_{i,p-1} + (k_{i+p+1}-z)/(k_{i+p+1}-k_{i+1}) B_{i+1,p-1}``
    with the same zero-denominator guard, just with ``np`` in place of ``cp``. ``knots``
    is the full augmented knot vector (with degree+1 repeated boundary knots). Returns
    shape (n,).

    The eval-point clip (into ``[knots[degree]+1e-12, knots[nk-degree-1]-1e-12]``) uses
    ``np.clip`` here instead of the original two-branch if/elif; the two differ only
    inside a ``1e-12``-wide boundary sliver immediately above ``knots[degree]``, well
    below FP-reorder tolerance and never hit by real (non-adversarial) data.
    """
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    z = np.asarray(z, dtype=np.float64)
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    knots = np.asarray(knots, dtype=np.float64)
    nk = knots.shape[0]
    degree = int(degree)
    idx = int(idx)
    lo_c = float(knots[degree]) + 1e-12
    hi_c = float(knots[nk - degree - 1]) - 1e-12
    zc = np.clip(z, lo_c, hi_c)
    cache: dict[tuple[int, int], np.ndarray] = {}

    def _basis(i: int, p: int) -> np.ndarray:
        """Memoised Cox-de Boor value ``B_{i,p}(zc)`` over the whole point array."""
        key = (i, p)
        v = cache.get(key)
        if v is not None:
            return v
        if p == 0:
            # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
            v = ((zc >= knots[i]) & (zc < knots[i + 1])).astype(np.float64)
        else:
            d1 = knots[i + p] - knots[i]
            d2 = knots[i + p + 1] - knots[i + 1]
            # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
            v = np.zeros(zc.shape, dtype=np.float64)
            if d1 > 1e-12:
                v = v + ((zc - knots[i]) / d1) * _basis(i, p - 1)
            if d2 > 1e-12:
                v = v + ((knots[i + p + 1] - zc) / d2) * _basis(i + 1, p - 1)
        cache[key] = v
        return v

    return _basis(idx, degree)


def _fit_spline_knots(x: np.ndarray, n_inner_knots: int, degree: int = 3) -> tuple[np.ndarray, float, float]:
    """Fit a cubic B-spline knot vector at quantiles ``(1..K)/(K+1)`` of x.

    Returns the FULL augmented knot vector (with degree+1 boundary
    repetitions at 0 and 1) plus the (lo, hi) normalisation range.
    """
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    if not finite.any():
        lo, hi = 0.0, 1.0
        inner = np.linspace(1.0 / (n_inner_knots + 1), n_inner_knots / (n_inner_knots + 1), n_inner_knots)
    else:
        xf = x[finite]
        lo, hi = float(xf.min()), float(xf.max())
        if hi - lo <= 1e-12:
            hi = lo + 1.0
        z = (xf - lo) / (hi - lo)
        qs = np.linspace(1.0 / (n_inner_knots + 1), n_inner_knots / (n_inner_knots + 1), n_inner_knots)
        inner = np.quantile(z, qs)
        # Ensure strictly increasing knots
        inner = np.unique(inner)
        if inner.size < n_inner_knots:
            # Top up with uniform fill where quantiles collapsed (ties).
            extra_n = n_inner_knots - inner.size
            uni = np.linspace(0.0, 1.0, extra_n + 2)[1:-1]
            inner = np.unique(np.concatenate([inner, uni]))
        inner = np.clip(inner, 1e-6, 1.0 - 1e-6)
    # Augment with degree+1 boundary repetitions on each end (clamped knot vector).
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    boundary_lo = np.zeros(degree + 1, dtype=np.float64)
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    boundary_hi = np.ones(degree + 1, dtype=np.float64)
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    knots = np.concatenate([boundary_lo, inner.astype(np.float64), boundary_hi])
    return knots, float(lo), float(hi)


def _apply_orth_spline(recipe: EngineeredRecipe, X: Any, col_cache: "dict[str, np.ndarray] | None" = None) -> np.ndarray:
    """Replay one cubic B-spline basis column: B_{idx}(z) where z is min-max
    normalised x with knots fixed at fit time. Stateless given the stored
    knots + idx + (lo, hi); no y reference.

    ``col_cache``: optional dict shared across every recipe replayed in ONE ``transform()`` call (see
    ``apply_recipe``); forwarded to ``_extract_column``.
    """
    from . import _extract_column
    if len(recipe.src_names) != 1:
        raise ValueError(f"orth_spline recipe '{recipe.name}' must have exactly 1 " f"src_names; got {len(recipe.src_names)}")
    for key in ("knots", "idx", "lo", "hi"):
        if key not in recipe.extra:
            raise KeyError(f"orth_spline recipe '{recipe.name}' missing '{key}' " f"in extra. Re-fit MRMR to regenerate.")
    name = recipe.src_names[0]
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    knots = np.asarray(recipe.extra["knots"], dtype=np.float64)
    idx = int(recipe.extra["idx"])
    lo = float(recipe.extra["lo"])
    hi = float(recipe.extra["hi"])
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    vals = np.asarray(_extract_column(X, name, col_cache=col_cache), dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.all():
        fill = recipe.extra.get("nan_fill")
        if fill is None:
            fill = _batch_nan_fill(vals, finite, "orth_spline_fourier")
        vals = np.where(finite, vals, fill)
    span = max(hi - lo, 1e-12)
    z = np.clip((vals - lo) / span, 0.0, 1.0)
    return _bspline_basis_values(z, knots, idx, degree=3)


def _apply_orth_fourier(recipe: EngineeredRecipe, X: Any, col_cache: "dict[str, np.ndarray] | None" = None) -> np.ndarray:
    """Replay one Fourier basis column: sin(2*pi*freq*z) or cos(2*pi*freq*z)
    where z = (x - lo) / span, with (lo, span) fixed at fit time.

    ``col_cache``: optional dict shared across every recipe replayed in ONE ``transform()`` call (see
    ``apply_recipe``); forwarded to ``_extract_column``.
    """
    from . import _extract_column
    if len(recipe.src_names) != 1:
        raise ValueError(f"orth_fourier recipe '{recipe.name}' must have exactly 1 " f"src_names; got {len(recipe.src_names)}")
    for key in ("kind", "freq", "lo", "span"):
        if key not in recipe.extra:
            raise KeyError(f"orth_fourier recipe '{recipe.name}' missing '{key}' " f"in extra. Re-fit MRMR to regenerate.")
    name = recipe.src_names[0]
    kind = str(recipe.extra["kind"])
    freq = float(recipe.extra["freq"])
    lo = float(recipe.extra["lo"])
    span = float(recipe.extra["span"])
    span = max(span, 1e-12)
    # power defaults to 1 (legacy recipes pre-dating power-argument Fourier).
    power = int(recipe.extra.get("power", 1))
    # arg defaults to "linear" (legacy recipes pre-dating the chirp warp).
    arg = str(recipe.extra.get("arg", "linear"))
    # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
    vals = np.asarray(_extract_column(X, name, col_cache=col_cache), dtype=np.float64)
    finite = np.isfinite(vals)
    if not finite.all():
        fill = recipe.extra.get("nan_fill")
        if fill is None:
            fill = _batch_nan_fill(vals, finite, "orth_spline_fourier")
        vals = np.where(finite, vals, fill)
    # A replay row's magnitude can exceed anything the fit-time optimiser screened (fit-time only rejects
    # a whole column when the FIT sample overflows); ``power`` != 1 or an extreme z-score can overflow to
    # +-inf, which sin/cos then map to NaN with zero downstream scrub, unlike the sibling recipe kinds.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if arg == "quadratic":
            # ADAPTIVE-CHIRP axis: z = (u - lo) / span where u = sign(zs)*zs**2,
            # zs = (x - mean) / std. mean/std/lo/span are the train-fit warp params,
            # so this reproduces the fit-time axis byte-for-byte from X alone (no y).
            mean = recipe.extra.get("mean")
            std = recipe.extra.get("std")
            if mean is None or std is None:
                raise KeyError(f"orth_fourier recipe '{recipe.name}' arg='quadratic' missing " f"'mean'/'std'. Re-fit MRMR to regenerate.")
            zs = (vals - float(mean)) / max(float(std), 1e-12)
            u = np.sign(zs) * (zs * zs)
            z = (u - lo) / span
            ang = 2.0 * np.pi * freq * z
            if kind == "sin":
                out = np.sin(ang)
            elif kind == "cos":
                out = np.cos(ang)
            else:
                raise ValueError(f"orth_fourier recipe '{recipe.name}': unknown kind {kind!r}")
            return np.asarray(np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0))
        if power != 1:
            vals = np.power(vals, power)
        if kind not in ("sin", "cos"):
            raise ValueError(f"orth_fourier recipe '{recipe.name}': unknown kind {kind!r}")
        # Fused njit path for the common arg='linear' branch (see _fourier_linear_sincos_njit):
        # subtract/divide/multiply/(sin|cos)/nan_to_num collapse into one pass.
        # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
        return np.asarray(_fourier_linear_sincos_njit(np.ascontiguousarray(vals, dtype=np.float64), lo, span, freq, kind == "sin"), dtype=np.float64)


def build_orth_spline_recipe(
    *, name: str, src_name: str, knots: np.ndarray, idx: int, lo: float, hi: float,
) -> EngineeredRecipe:
    """Frozen recipe for one cubic B-spline basis column ``B_{idx}(z)`` where
    ``z = clip((X[src_name] - lo) / (hi - lo), 0, 1)`` with quantile-placed
    knots fixed at fit time."""
    from . import EngineeredRecipe
    return EngineeredRecipe(
        name=name,
        kind="orth_spline",
        src_names=(src_name,),
        extra={
            # Intentional float64: fit/replay bit-identity contract, the recipe evaluator runs in float64 as the fit did
            "knots": np.asarray(knots, dtype=np.float64).copy(),
            "idx": int(idx),
            "lo": float(lo),
            "hi": float(hi),
        },
    )


def build_orth_fourier_recipe(
    *, name: str, src_name: str, kind: str, freq: float, lo: float, span: float,
    power: int = 1, adaptive: bool = False,
    arg: str = "linear", mean: Optional[float] = None, std: Optional[float] = None,
) -> EngineeredRecipe:
    """Frozen recipe for one Fourier basis column ``sin(2*pi*freq*z)`` or
    ``cos(2*pi*freq*z)`` where ``z = (X[src_name]**power - lo) / span`` with
    (power, lo, span) fixed at fit time. ``power`` > 1 builds the Fourier on the
    POWER-transformed argument (e.g. power=2 -> Fourier on x**2, recovering chirps
    like ``sin(a**2)``); the recipe is self-contained (raw src -> power -> Fourier),
    1-deep, replayable. ``power`` defaults to 1 (legacy linear-argument Fourier).

    ``arg`` selects the argument WARP applied before the Fourier:
    * ``"linear"`` (default) - ``z = (x**power - lo) / span`` (the legacy axis).
    * ``"quadratic"`` - the ADAPTIVE-CHIRP axis ``z = (u - lo) / span`` where
      ``u = sign(zs)*zs**2`` and ``zs = (x - mean) / std``. Squaring the
      STANDARDISED, SIGNED z turns a growing-frequency chirp ``sin(2*pi*f*zs**2)``
      into a stationary-frequency sinusoid that the detector can lock; ``mean`` /
      ``std`` (the train-fit standardisation) are stored alongside (lo, span) so
      the warp replays leak-free. ``power`` is ignored for the quadratic arg.

    ``adaptive`` (default False) is a pure TAG stored in ``extra`` - it marks a
    column emitted at an ADAPTIVELY-DETECTED z-space frequency (held-out
    validated) rather than a fixed-grid one. Replay reads ``arg``/``mean``/``std``
    to rebuild the warp but never reads ``adaptive``; the tag lets MRMR protect
    these columns past screening (a single sin/cos has low marginal MI - phase -
    so the screen would otherwise drop the held-out-validated pair)."""
    from . import EngineeredRecipe
    if kind not in ("sin", "cos"):
        raise ValueError(f"orth_fourier kind must be 'sin' or 'cos'; got {kind!r}")
    if arg not in ("linear", "quadratic"):
        raise ValueError(f"orth_fourier arg must be 'linear' or 'quadratic'; got {arg!r}")
    if arg == "quadratic" and (mean is None or std is None):
        raise ValueError("orth_fourier arg='quadratic' requires both 'mean' and 'std' " "(the train-fit standardisation of the source column).")
    return EngineeredRecipe(
        name=name,
        kind="orth_fourier",
        src_names=(src_name,),
        extra={
            "kind": str(kind),
            "freq": float(freq),
            "lo": float(lo),
            "span": float(span),
            "power": int(power),
            "adaptive": bool(adaptive),
            "arg": str(arg),
            "mean": (None if mean is None else float(mean)),
            "std": (None if std is None else float(std)),
        },
    )


def freeze_orth_fit_stats(recipes: Any, X: Any) -> int:
    """Write the fit-time NaN fill (and the ``tanh`` std) of every raw-source ``orth_univariate`` / ``orth_spline`` / ``orth_fourier`` recipe into its ``extra``.

    Replay fills NaN with the mean of the batch being transformed and recomputes the ``tanh`` std per batch, so a row's value depended on the other rows in its batch
    even though the basis parameters were frozen. Call this once after fit, with the fit X, so replay reads the fit-time values instead. Recipes whose source is
    not a column of ``X`` (nested engineered operands) are left on the batch statistic. Returns the number of recipes updated.
    """
    from . import _extract_column

    n_done = 0
    for rec in recipes or ():
        if getattr(rec, "kind", None) not in ("orth_univariate", "orth_spline", "orth_fourier") or len(rec.src_names) != 1:
            continue
        if "nan_fill" in rec.extra:
            continue
        try:
            col = np.asarray(_extract_column(X, rec.src_names[0]), dtype=np.float64)  # Intentional float64: the orthogonal basis recipe is replayed in double
        except (KeyError, ValueError, TypeError):
            continue
        finite = np.isfinite(col)
        fill = float(np.nanmean(col[finite])) if finite.any() else 0.0
        frozen = {"nan_fill": fill}  # also when the fit column had no NaN: a NaN seen only at transform time is filled with the fit mean
        if rec.kind == "orth_univariate" and str(rec.extra.get("pre_transform", "raw")) == "tanh":
            frozen["pre_sd"] = float(np.std(np.where(finite, col, fill)))
        # The recipe is a frozen dataclass whose ``extra`` is a read-only mapping: swap the mapping, keeping the recipe object (other fit state refers to it).
        object.__setattr__(rec, "extra", MappingProxyType({**rec.extra, **frozen}))
        n_done += 1
    return n_done
