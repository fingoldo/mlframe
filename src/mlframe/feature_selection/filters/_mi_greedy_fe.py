"""Generic MI-greedy feature constructor (Layer 26, 2026-05-31).

Sibling to ``_orthogonal_univariate_fe.py``. Where the hybrid orthogonal-
polynomial constructor enumerates basis_n(z) terms over a small library of
classical polynomials, THIS module enumerates a broad library of generic
unary / binary transforms (``log_abs(x)``, ``sqrt_abs(x)``, ``x_i / x_j``,
``|x_i - x_j|``, etc.) and ranks the candidates by MI uplift over their
source baseline - the same two-gate selection the orthogonal pipeline uses.

The two constructors complement each other:

* orthogonal-poly path captures *smooth* low-degree non-linearities driven
  by the basis structure (``He_2``, ``T_3``, etc.). Excellent for
  ``y = sign(x^2 - c)`` / saddle / circle families.
* MI-greedy generic path captures *scale-changing* transforms (``log``,
  ``sqrt``, ``tanh``, ``expm1``) and *ratio / difference / max / min* pair
  interactions that polynomial bases miss. Excellent for
  ``y = sign(log|x|>c)``, ``y = sign(x_revenue / x_cost > 1)``,
  ``y = sign(max(x_i, x_j) > c)``.

Both share the same MI scorer (``score_features_by_mi_uplift`` is reused
from ``_orthogonal_univariate_fe``) and the same two-gate selection (relative
uplift + absolute MI floor) so the screening floors stay calibrated.

Recipe-based replay: every appended column carries an ``EngineeredRecipe``
of kind ``"mi_greedy_transform"`` so ``MRMR.transform`` can recompute the
column on test data deterministically (X-only, never references y).


Backends and memory (2026-11-16): candidates are scored in column blocks (``iter_candidates`` yields transform blocks, ``_mi_greedy_device.score_candidates_device`` uploads and bins one block at a time,
so the device working set is bounded by the block and not by the candidate count); the host path scores the same blocks with the njit MI kernels. ``use_device`` (STRICT / AUTO by fit size) picks the
backend. The family is judged with ``_mi_greedy_cmi_fe``; ``audits/2026-10-22/profiles/_mi_greedy_fe.md`` has the measured figures."""
from __future__ import annotations

from typing import cast
import logging
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence

import numpy as np
from ._fe_frame_ops import fe_frame_from_columns
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

from mlframe.feature_selection.filters._relative_uplift import relative_uplift
import pandas as pd

from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._fe_family_timing import fe_timed
if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

logger = logging.getLogger(__name__)

__all__ = [
    "UNARY_TRANSFORMS",
    "BINARY_TRANSFORMS",
    "TRIG_BOUNDED_TRANSFORMS",
    "iter_candidates",
    "generate_mi_greedy_features_resident",
    "generate_mi_greedy_features",
    "greedy_mi_fe_construct",
    "greedy_mi_fe_construct_with_recipes",
    "apply_mi_greedy_transform",
    "engineered_name_unary",
    "engineered_name_binary",
]

# ---------------------------------------------------------------------------
# Transform registry. Each callable takes ndarray input(s) and returns one
# ndarray of the same length. Outputs are scrubbed of NaN/Inf downstream.
# ---------------------------------------------------------------------------

def _log_abs(x: np.ndarray) -> np.ndarray:
    """``log1p(|x|)`` - sign-agnostic log compression, good for heavy-tailed / power-law columns."""
    return np.asarray(np.log1p(np.abs(np.asarray(x, dtype=_crit_np_dtype()))))

def _sqrt_abs(x: np.ndarray) -> np.ndarray:
    """``sqrt(|x|)`` - sign-agnostic square-root compression, milder than ``log_abs`` on the tail."""
    return np.asarray(np.sqrt(np.abs(np.asarray(x, dtype=_crit_np_dtype()))))

def _square(x: np.ndarray) -> np.ndarray:
    """``x**2`` - exposes magnitude / symmetric-around-zero relationships (e.g. ``y = sign(x**2 - c)``)."""
    a = np.asarray(x, dtype=_crit_np_dtype())
    return np.asarray(a * a)

def _cube(x: np.ndarray) -> np.ndarray:
    """``x**3`` - odd power, preserves sign while amplifying the tail (unlike ``square``)."""
    a = np.asarray(x, dtype=_crit_np_dtype())
    return np.asarray(a * a * a)

def _reciprocal_safe(x: np.ndarray) -> np.ndarray:
    """``1 / (x + eps_with_sign)``. ``eps`` matches the sign of x so the
    sign of the output mirrors the sign of x for tiny / zero entries
    (cleanest for downstream MI binning)."""
    a = np.asarray(x, dtype=_crit_np_dtype())
    # 1e-12 floor with sign tracking. ``np.sign(0) = 0`` so coerce to +1
    # so the denom is non-zero.
    sgn = np.sign(a)
    sgn = np.where(sgn == 0.0, 1.0, sgn)
    out: np.ndarray = 1.0 / (a + 1e-12 * sgn)
    return out

def _tanh(x: np.ndarray) -> np.ndarray:
    """``tanh(x)`` - smooth saturating squash, captures threshold / diminishing-returns non-linearities."""
    return np.asarray(np.tanh(np.asarray(x, dtype=_crit_np_dtype())))

def _expm1_clip(x: np.ndarray) -> np.ndarray:
    """``expm1`` with input clipped to [-20, 20] so ``expm1`` doesn't
    overflow on extreme inputs. The clip is wide enough to not lose any
    practical signal (expm1(20) ~= 4.85e8)."""
    a = np.clip(np.asarray(x, dtype=_crit_np_dtype()), -20.0, 20.0)
    return np.asarray(np.expm1(a))

def _abs(x: np.ndarray) -> np.ndarray:
    """``|x|`` - folds sign, exposing magnitude-only relationships (e.g. ``y = sign(|x| - c)``)."""
    return np.asarray(np.abs(np.asarray(x, dtype=_crit_np_dtype())))

def _sin(x: np.ndarray) -> np.ndarray:
    """``sin(x)`` - periodic transform; only enumerated on columns ``_is_bounded_column`` flags as bounded, since sin of an unbounded/heavy-tailed column is uninformative."""
    return np.asarray(np.sin(np.asarray(x, dtype=_crit_np_dtype())))

def _cos(x: np.ndarray) -> np.ndarray:
    """``cos(x)`` - periodic transform, ``sin``'s phase-shifted sibling; same bounded-column gating applies."""
    return np.asarray(np.cos(np.asarray(x, dtype=_crit_np_dtype())))

UNARY_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "log_abs": _log_abs,
    "sqrt_abs": _sqrt_abs,
    "square": _square,
    "cube": _cube,
    "reciprocal_safe": _reciprocal_safe,
    "tanh": _tanh,
    "expm1_clip": _expm1_clip,
    "abs": _abs,
}

# Trigonometric: only meaningful on BOUNDED columns. Auto-iter applies these
# only when the column range / std fingerprint says "bounded".
TRIG_BOUNDED_TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sin": _sin,
    "cos": _cos,
}

def _bin_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a + b`` - linear combination; catches additive interactions two raw columns don't expose alone."""
    return np.asarray(np.asarray(a, dtype=_crit_np_dtype()) + np.asarray(b, dtype=_crit_np_dtype()))

def _bin_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a - b`` - signed difference; useful when the target depends on the gap/spread between two columns."""
    return np.asarray(np.asarray(a, dtype=_crit_np_dtype()) - np.asarray(b, dtype=_crit_np_dtype()))

def _bin_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a * b`` - product interaction; catches multiplicative/AND-like relationships between two columns."""
    return np.asarray(np.asarray(a, dtype=_crit_np_dtype()) * np.asarray(b, dtype=_crit_np_dtype()))

def _bin_div_safe(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a / (b + eps_with_sign)`` - mirrors ``_reciprocal_safe`` to keep
    sign monotonicity on small denominators."""
    av = np.asarray(a, dtype=_crit_np_dtype())
    bv = np.asarray(b, dtype=_crit_np_dtype())
    sgn = np.sign(bv)
    sgn = np.where(sgn == 0.0, 1.0, sgn)
    out: np.ndarray = av / (bv + 1e-12 * sgn)
    return out

def _bin_max(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``max(a, b)`` - elementwise maximum; catches "worst/best of two" or OR-like decision boundaries (e.g. ``y = sign(max(x_i, x_j) > c)``)."""
    return np.asarray(np.maximum(np.asarray(a, dtype=_crit_np_dtype()), np.asarray(b, dtype=_crit_np_dtype())))

def _bin_min(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``min(a, b)`` - elementwise minimum, the AND-like counterpart to ``_bin_max``."""
    return np.asarray(np.minimum(np.asarray(a, dtype=_crit_np_dtype()), np.asarray(b, dtype=_crit_np_dtype())))

def _bin_abs_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``|a - b|`` - unsigned gap between two columns; catches "how far apart" relationships regardless of which column is larger."""
    return cast("np.ndarray", np.abs(np.asarray(a, dtype=_crit_np_dtype()) - np.asarray(b, dtype=_crit_np_dtype())))

def _bin_ratio_log(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``log1p(|a|) - log1p(|b|)`` - scale-stable ratio surrogate that
    never overflows and gives the same sign as ``log(|a/b|)`` for finite
    inputs. Often outperforms raw ``a / b`` on heavy-tailed positive cols
    because MI binning of the bare ratio is dominated by the tail."""
    av = np.asarray(a, dtype=_crit_np_dtype())
    bv = np.asarray(b, dtype=_crit_np_dtype())
    return np.asarray(np.log1p(np.abs(av)) - np.log1p(np.abs(bv)))

BINARY_TRANSFORMS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "add": _bin_add,
    "sub": _bin_sub,
    "mul": _bin_mul,
    "div": _bin_div_safe,
    "max": _bin_max,
    "min": _bin_min,
    "abs_diff": _bin_abs_diff,
    "ratio_log": _bin_ratio_log,
}

# ---------------------------------------------------------------------------
# Naming helpers. The names below are PARSED at recipe-build time to recover
# (source_cols_tuple, transform_name); keep them stable.
# ---------------------------------------------------------------------------

def engineered_name_unary(col: str, transform: str) -> str:
    """Build the canonical engineered-column name for a unary transform, e.g. ``"log_abs(revenue)"``. Must stay parseable by ``_parse_unary_name``."""
    return f"{transform}({col})"

def engineered_name_binary(col_i: str, col_j: str, transform: str) -> str:
    """Build the canonical engineered-column name for a binary transform, e.g. ``"(revenue__ratio_log__cost)"``. Outer parens + double-underscore delimiters must stay parseable by ``_parse_binary_name``."""
    return f"({col_i}__{transform}__{col_j})"

def _parse_unary_name(name: str) -> Optional[tuple[str, str]]:
    """``"transform(col)"`` -> ``(transform, col)`` or None on miss."""
    if not (name.endswith(")") and "(" in name):
        return None
    head, inner = name.split("(", 1)
    inner = inner[:-1]  # strip trailing ')'
    if head not in UNARY_TRANSFORMS and head not in TRIG_BOUNDED_TRANSFORMS:
        return None
    return head, inner

def _parse_binary_name(name: str) -> Optional[tuple[str, str, str]]:
    """``"(col_i__transform__col_j)"`` -> ``(transform, col_i, col_j)``
    or None on miss. The OUTER parens disambiguate from unary
    ``transform(col)`` so a column literally named ``"a__b"`` doesn't
    fool the parser.
    """
    if not (name.startswith("(") and name.endswith(")")):
        return None
    inner = name[1:-1]
    # The transform token that joins the two operands is the one at parenthesis depth 0: an operand is a column name, ``f(col)`` or ``(x__op__y)``, and the tokens of a nested operand
    # (``__add__`` inside ``add(sqrt((a__add__c)),...)``) sit deeper. Searching the whole string for the first token of each transform in turn took such a nested token for the
    # joint and cut the name in the wrong place (the recipe then looked up a column that does not exist). Among tokens at depth 0 the leftmost wins, and at one position the longest.
    best: Optional[tuple[int, int, str]] = None  # (index, -len(token), transform)
    depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = inner[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0 and ch == "_" and inner.startswith("__", i):
            for tname in BINARY_TRANSFORMS:
                token = f"__{tname}__"
                if inner.startswith(token, i):
                    cand = (i, -len(token), tname)
                    if best is None or cand < best:
                        best = cand
            if best is not None and best[0] == i:
                break
        i += 1
    if best is None:
        # no token at depth 0 (a column name with unbalanced parentheses): the first token of the first transform that occurs, as before
        for tname in BINARY_TRANSFORMS:
            token = f"__{tname}__"
            idx = inner.find(token)
            if idx >= 0:
                return tname, inner[:idx], inner[idx + len(token) :]
        return None
    idx, neg_len, tname = best
    return tname, inner[:idx], inner[idx - neg_len :]

# ---------------------------------------------------------------------------
# Bounded-column fingerprint for trig auto-application.
# ---------------------------------------------------------------------------

def _is_bounded_column(x: np.ndarray) -> bool:
    """Heuristic ``bounded?`` check used to decide whether to enumerate
    ``sin`` / ``cos`` on a column.

    ``True`` when:
      * finite range / std <= 5.0 (a uniform U[a,b] hits ~3.46; bimodal
        mixture ~4; standard normal ~6 with one outlier; lognormal ~10+)
      * AND values stay within a closed bounded box: ``max - min <= 100``
        (catches "engineered angle in radians but values in degrees"
        cases where sin(degrees) is meaningless)

    Conservative on purpose: if uncertain, skip trig (extra deps are not
    free in the MI ranking; emitting cos(noise) only adds noise to the
    candidate pool).
    """
    a = np.asarray(x, dtype=_crit_np_dtype())
    finite = a[np.isfinite(a)]
    if finite.size < 8:
        return False
    rng = float(finite.max() - finite.min())
    sd = float(finite.std())
    if sd <= 0.0 or not np.isfinite(rng):
        return False
    if rng > 100.0:
        return False
    return (rng / sd) <= 5.0

# ---------------------------------------------------------------------------
# Candidate iterator.
# ---------------------------------------------------------------------------

def iter_candidates(
    X: pd.DataFrame,
    *,
    cols: Optional[Sequence[str]] = None,
    include_unary: bool = True,
    include_binary: bool = True,
    include_trig_on_bounded: bool = True,
) -> Iterator[tuple[tuple[str, ...], str]]:
    """Yield ``(source_cols_tuple, transform_name)`` candidates.

    * Unary: ``((col,), transform_name)`` for every transform in
      ``UNARY_TRANSFORMS`` (and trig transforms when the column is
      ``_is_bounded_column``).
    * Binary: ``((col_i, col_j), transform_name)`` for every unordered
      pair of distinct numeric columns and every transform in
      ``BINARY_TRANSFORMS``. Pair ordering is canonicalised (lexicographic
      sort of names) so we don't enumerate (a, b) AND (b, a) for
      commutative transforms; non-commutative transforms (``sub``,
      ``div``, ``ratio_log``) still get both directions because the
      pair tuple is ordered, but they are emitted as two separate
      candidates with the natural column order each.
    """
    if cols is None:
        cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    else:
        cols = [c for c in cols if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]

    if include_unary:
        for c in cols:
            for tname in UNARY_TRANSFORMS:
                yield (c,), tname
            if include_trig_on_bounded:
                arr = X[c].to_numpy()
                if _is_bounded_column(arr):
                    for tname in TRIG_BOUNDED_TRANSFORMS:
                        yield (c,), tname

    if include_binary:
        # Commutative transforms: emit only one ordering per pair.
        # Non-commutative: emit both orderings.
        commutative = {"add", "mul", "max", "min", "abs_diff"}
        for i, col_i in enumerate(cols):
            for j, col_j in enumerate(cols):
                if i == j:
                    continue
                for tname in BINARY_TRANSFORMS:
                    if tname in commutative and i > j:
                        continue
                    yield (col_i, col_j), tname

# ---------------------------------------------------------------------------
# Materialisation + scoring.
# ---------------------------------------------------------------------------

def _has_no_spread(arr: np.ndarray) -> bool:
    """``arr.std() <= 1e-12`` for an all-finite column. A range above 1e-6 settles it without the standard deviation: with one value at the minimum and one at the maximum the
    standard deviation is at least ``range / sqrt(2 n)``, far above 1e-12 for any column that fits in memory. Two reductions instead of the four passes and two temporaries of ``std``
    (932 candidates a fit, 2 ms each)."""
    if arr.size and float(arr.max()) - float(arr.min()) > 1e-6:
        return False
    return bool(float(arr.std()) <= 1e-12)


def _zero_nonfinite(out: np.ndarray) -> np.ndarray:
    """``out`` with NaN and both infinities set to 0: the values ``nan_to_num(nan=0, posinf=0, neginf=0)`` gives (``isfinite`` is False for exactly those three) without its per-call sign and
    limit machinery. One test pass, and a second pass only for a column that has something to replace (932 candidates a fit took 2.4 ms each through ``nan_to_num``)."""
    finite = np.isfinite(out)
    return out if bool(finite.all()) else np.where(finite, out, out.dtype.type(0))


def _materialise_candidate(
    X: pd.DataFrame, src_cols: tuple[str, ...], tname: str, col_cache: Optional[dict] = None,
) -> Optional[np.ndarray]:
    """Compute ONE candidate column as a double ndarray. NaN/Inf scrubbed. ``col_cache`` (column name -> ndarray) replaces the per-candidate frame lookup of the source columns."""
    def _col(name: str) -> np.ndarray:
        """The source column as an array, from the cache when one is given."""
        col: np.ndarray = col_cache[name] if col_cache is not None else X[name].to_numpy()
        return col

    try:
        if len(src_cols) == 1:
            x = _col(src_cols[0])
            fn = UNARY_TRANSFORMS.get(tname) or TRIG_BOUNDED_TRANSFORMS.get(tname)
            if fn is None:
                return None
            out = fn(x)
        elif len(src_cols) == 2:
            a = _col(src_cols[0])
            b = _col(src_cols[1])
            if tname not in BINARY_TRANSFORMS:
                return None
            from ._mi_greedy_fe_ktc import binary_transform_auto

            out = binary_transform_auto(a, b, tname)
        else:
            return None
    except Exception as exc:
        log_throttle(
            logger,
            "mi_greedy_materialise_failed",
            logging.WARNING,
            "mi_greedy: materialising %r(%r) raised %r; skipping.",
            tname, src_cols, exc,
        )
        return None
    return _zero_nonfinite(np.asarray(out, dtype=_crit_np_dtype()))

def _candidate_specs(candidates: Iterable[tuple[tuple[str, ...], str]]) -> list[tuple[str, tuple[str, ...], str]]:
    """``(name, source columns, transform)`` of every candidate, in order, the first of equal names kept; a candidate over neither one nor two columns is skipped."""
    specs: list[tuple[str, tuple[str, ...], str]] = []
    seen_names: set[str] = set()
    for src_cols, tname in candidates:
        if len(src_cols) == 1:
            name = engineered_name_unary(src_cols[0], tname)
        elif len(src_cols) == 2:
            name = engineered_name_binary(src_cols[0], src_cols[1], tname)
        else:
            continue
        if name in seen_names:
            continue
        seen_names.add(name)
        specs.append((name, src_cols, tname))
    return specs


class LazyCandidateFrame:
    """The engineered candidates of :func:`generate_mi_greedy_features_resident`: the names and the parsed specs are known, the values are made on the device where the binner reads them and on the host
    only for the columns asked for (``frame[name]`` a Series, ``frame[[names]]`` a DataFrame, as the DataFrame of :func:`generate_mi_greedy_features` answers)."""

    def __init__(self, X: pd.DataFrame, specs: "list[tuple[str, tuple[str, ...], str]]", device: tuple) -> None:
        self._X = X
        self._specs = specs
        self._by_name = {name: i for i, (name, _sc, _t) in enumerate(specs)}
        self.columns = [name for name, _sc, _t in specs]
        self.index = X.index
        self._device = device  # (sources (P, n), ia, ib, code) of every spec, the device matrix released by ``release``
        self._col_cache: dict = {}

    @property
    def empty(self) -> bool:
        """True when no candidate has any spread."""
        return not self._specs

    def __len__(self) -> int:
        """Rows, as a frame's length."""
        return len(self._X)

    def _values(self, name: str) -> np.ndarray:
        """The host column of ``name``, made as the host generator makes it."""
        _n, src_cols, tname = self._specs[self._by_name[name]]
        for c in src_cols:
            if c not in self._col_cache:
                self._col_cache[c] = self._X[c].to_numpy()
        arr = _materialise_candidate(self._X, src_cols, tname, self._col_cache)
        if arr is None:
            raise KeyError(name)
        return arr

    def __getitem__(self, key: Any) -> Any:
        """``frame[name]`` the column as a Series, ``frame[[names]]`` the columns as a DataFrame."""
        if isinstance(key, str):
            return pd.Series(self._values(key), index=self.index, name=key)
        return fe_frame_from_columns({k: self._values(k) for k in key}, self.index)

    def codes_block(self, positions: "Sequence[int]", nbins: int, dtype: Any) -> "list | None":
        """Resident int64 quantile codes (one device row per candidate) of the candidates at ``positions``, made from the resident sources without a host copy; ``None`` when the device fails."""
        try:
            import cupy as cp

            from ._mi_greedy_fe_twin_gpu import candidate_matrix_dev
            from ._qbin_block_gpu import sync_free_qbin_codes_block

            from ._qbin_block_gpu import _block_columns

            sources, ia, ib, code = self._device
            pos = np.asarray(positions, dtype=np.int64)
            real = "float" if np.dtype(dtype) == np.float32 else "double"
            step = _block_columns(cp, len(self._X), len(pos))
            out: list = []
            for s0 in range(0, len(pos), step):
                part = pos[s0 : s0 + step]
                block = candidate_matrix_dev(sources, ia[part], ib[part], code[part], real)
                out.extend(sync_free_qbin_codes_block(cp, block.astype(dtype, copy=False), int(nbins)))
                del block
            return out
        except Exception:
            log_throttle(logger, "mi_greedy_resident_codes_block", logging.WARNING, "resident candidate block failed; the host columns are binned", exc_info=True)
            return None

    def release(self) -> None:
        """Drop the device source matrix (the host columns stay available)."""
        self._device = (None, *self._device[1:])


def _resident_candidate_pass(X: pd.DataFrame, specs: "list[tuple[str, tuple[str, ...], str]]") -> "tuple[np.ndarray, tuple] | None":
    """``(spread flags, device state)`` of the candidates: the source columns go up once, the candidates are made block by block by the fused kernel and each is tested for spread on the device
    (``_has_no_spread``: a range above 1e-6, else a standard deviation above 1e-12). ``None`` when a form is outside the kernel."""
    import cupy as cp

    from ._device_sort_safe import device_room
    from ._fe_frame_device_store import frame_matrix
    from ._mi_greedy_fe_twin_gpu import FORM_CODE, UNARY_CODE, candidate_matrix_dev

    codes = {**FORM_CODE, **UNARY_CODE}
    if any(t not in codes for _n, _sc, t in specs):
        return None
    dt = _crit_np_dtype()
    n = len(X)
    src_names = list(dict.fromkeys(c for _n, sc, _t in specs for c in sc))
    where = {c: i for i, c in enumerate(src_names)}
    sources = cp.empty((len(src_names), n), dtype=dt)
    for b0 in range(0, len(src_names), 128):
        part = frame_matrix(X, src_names[b0 : b0 + 128], dt, rows=True)  # the frame store's columns when it holds them
        sources[b0 : b0 + 128] = part if part is not None else cp.asarray(np.stack([np.asarray(X[c].to_numpy(), dtype=dt) for c in src_names[b0 : b0 + 128]]))
    ia = np.array([where[sc[0]] for _n, sc, _t in specs], dtype=np.int32)
    ib = np.array([where[sc[1]] if len(sc) == 2 else 0 for _n, sc, _t in specs], dtype=np.int32)
    code = np.array([codes[t] for _n, _sc, t in specs], dtype=np.int32)
    real = "float" if np.dtype(dt) == np.float32 else "double"
    step = max(1, min(len(specs), int(device_room(cp)) // (8 * n * np.dtype(dt).itemsize)))
    spread = np.empty(len(specs), dtype=np.bool_)
    for c0 in range(0, len(specs), step):
        block = candidate_matrix_dev(sources, ia[c0 : c0 + step], ib[c0 : c0 + step], code[c0 : c0 + step], real)
        # Intentional float64: the range and the standard deviation are tested in double precision, as ``_has_no_spread`` does on the host values
        wide = block.max(axis=1).astype(cp.float64) - block.min(axis=1).astype(cp.float64) > 1e-6
        flat = ~wide
        if bool(flat.any()):
            wide[flat] = block[flat].astype(cp.float64).std(axis=1) > 1e-12  # Intentional float64: see above
        spread[c0 : c0 + step] = cp.asnumpy(wide)
        del block
    return spread, (sources, ia, ib, code)


def generate_mi_greedy_features_resident(X: pd.DataFrame, candidates: Iterable[tuple[tuple[str, ...], str]]) -> "tuple[LazyCandidateFrame, list] | None":
    """:func:`generate_mi_greedy_features` with the candidates made on the device, or ``None`` when that does not apply (the strict-resident path is off, the criterion dtype is not float32, a form is
    outside the fused kernel, or the device fails) and the caller builds the host frame.

    The names and the parsed specs are those of the host function (same candidates dropped for having no spread); the values are made by one fused kernel over the resident source columns, where the
    binner reads them, so the host build of the candidates and their upload are gone. The host columns are made on demand for the few that are asked for."""
    try:
        from ._gpu_strict_fe import fe_gpu_strict_resident_enabled

        if not fe_gpu_strict_resident_enabled() or np.dtype(_crit_np_dtype()) != np.float32:
            return None
        specs = _candidate_specs(candidates)
        if len(specs) < 2 or len(X) < 2:
            return None
        passed = _resident_candidate_pass(X, specs)
        if passed is None:
            return None
        spread, (sources, ia, ib, code) = passed
        keep = np.flatnonzero(spread)
        kept = [specs[i] for i in keep]
        frame = LazyCandidateFrame(X, kept, (sources, ia[keep], ib[keep], code[keep]))
        return frame, [(sc, t) for _n, sc, t in kept]
    except Exception:
        log_throttle(logger, "mi_greedy_resident_candidates", logging.WARNING, "resident candidate generation failed; the host frame is built", exc_info=True)
        return None


@fe_timed("mi_greedy")
def generate_mi_greedy_features(
    X: pd.DataFrame,
    candidates: Iterable[tuple[tuple[str, ...], str]],
) -> tuple[pd.DataFrame, list[tuple[tuple[str, ...], str]]]:
    """Materialise the engineered columns for the given candidates.

    Returns
    -------
    engineered : DataFrame
        Same index as ``X``. Columns named via ``engineered_name_unary`` /
        ``engineered_name_binary``. Constant or all-NaN candidates are
        silently dropped (zero MI contribution).
    parsed : list of (src_cols, tname)
        Aligned with the engineered DataFrame's columns; lets the caller
        rebuild recipes without re-parsing the names.
    """
    specs = _candidate_specs(candidates)
    # The source columns are read from the frame once (a candidate used to look its operands up in the frame: 2 lookups of 0.1 ms each per candidate), and the candidates are built on the edge pool
    # (the transforms are numpy ufuncs on whole columns, which release the GIL) and folded in the enumeration order, so the frame is the serial one.
    col_cache = {c: X[c].to_numpy() for c in dict.fromkeys(c for _n, sc, _t in specs for c in sc)}

    def _build(spec: tuple[str, tuple[str, ...], str]) -> Optional[np.ndarray]:
        """The candidate array of ``spec``, or ``None`` when it is not built or has no spread (constant or near-constant columns carry zero MI and clutter the score table)."""
        arr = _materialise_candidate(X, spec[1], spec[2], col_cache)
        return None if arr is None or _has_no_spread(arr) else arr

    from ._edge_pool import map_on_edge_pool

    built = map_on_edge_pool(_build, specs, min_items=8)
    out_cols: dict[str, np.ndarray] = {}
    parsed: list[tuple[tuple[str, ...], str]] = []
    for (name, src_cols, tname), arr in zip(specs, built):
        if arr is None:
            continue
        out_cols[name] = arr
        parsed.append((src_cols, tname))
    return fe_frame_from_columns(out_cols, X.index), parsed

def _greedy_score_and_select(
    raw_X: pd.DataFrame,
    engineered: Optional[pd.DataFrame],
    parsed: list[tuple[tuple[str, ...], str]],
    y: np.ndarray,
    *,
    top_k: int,
    min_uplift: float,
    min_abs_mi_frac: float,
    nbins: int,
    reject_sink: Optional[Callable[..., None]] = None,
    eng_names: Optional[list[str]] = None,
    eng_mi: Optional[np.ndarray] = None,
) -> tuple[list[str], pd.DataFrame, list[tuple[tuple[str, ...], str]]]:
    """Score engineered columns vs the BETTER of the per-source raw baseline
    MIs, then apply the two-gate selection. Returns the winning column names,
    the full scores DataFrame, and the parsed list aligned with the winners.

    ``reject_sink`` (optional) is a callable invoked once per candidate the
    abs-MAD floor (``marginal_uplift_floor`` gate) kills - i.e. a candidate
    that passed the uplift gate but missed ``abs_floor``. Pure instrumentation:
    it only RECORDS the already-computed ``engineered_mi`` vs ``abs_floor``; it
    changes NO selection decision. See the FE rejection ledger (W6).

    ``eng_names`` / ``eng_mi``: the candidates' names and plug-in MI when the device already scored them (``engineered`` is then ``None``: only the winners are materialised, by the caller).
    """
    from ._orthogonal_univariate_fe import _mi_classif_batch, mi_classif_batch_chunked
    names_all = list(engineered.columns) if engineered is not None else list(eng_names or [])
    if not names_all:
        return [], pd.DataFrame(columns=[
            "engineered_col", "transform", "source_cols",
            "baseline_mi", "engineered_mi", "uplift",
        ]), []

    # Was a truncating `.astype(np.int64)` for non-integer
    # y - for a continuous y confined to one integer bucket (e.g. a [0,1) probability), truncation
    # collapses every distinct value to the SAME integer, destroying the signal (the B-18 bug class,
    # already fixed in 7 sibling orth-scoring files via _coerce_y_int64, but never applied here). Densify
    # via np.unique instead - a no-op renumber for an already-integer/already-dense y.
    _y_raw = np.asarray(y)
    _, y_arr = np.unique(_y_raw, return_inverse=True)
    y_arr = y_arr.astype(np.int64)
    raw_mi = _mi_classif_batch(raw_X.to_numpy(dtype=_crit_np_dtype()), y_arr, nbins=nbins)
    raw_mi_map = dict(zip(list(raw_X.columns), raw_mi.tolist()))
    if eng_mi is None:
        assert engineered is not None
        eng_mi = mi_classif_batch_chunked(engineered, y_arr, nbins=nbins)

    rows = []
    parsed_per_eng: list[tuple[tuple[str, ...], str]] = []
    for j, eng_name in enumerate(names_all):
        src_cols, tname = parsed[j]
        baselines = [float(raw_mi_map.get(c, 0.0)) for c in src_cols]
        baseline = max(baselines) if baselines else 0.0
        emi = float(eng_mi[j])
        uplift = relative_uplift(emi, baseline)
        rows.append({
            "engineered_col": eng_name,
            "transform": tname,
            "source_cols": tuple(src_cols),
            "baseline_mi": baseline,
            "engineered_mi": emi,
            "uplift": uplift,
        })
        parsed_per_eng.append((src_cols, tname))

    scores = pd.DataFrame(rows).sort_values("uplift", ascending=False).reset_index(drop=True)

    # Two-gate selection. Use max(raw baseline, engineered_mi) as the absolute
    # floor reference so pure-interaction targets (XOR-like ratio) where ALL
    # raw baselines are noise-floor don't admit noise candidates via tiny-
    # baseline uplift inflation. Mirrors the cross-basis pair stage in
    # _orthogonal_univariate_fe.hybrid_orth_mi_pair_fe.
    max_raw = float(scores["baseline_mi"].max()) if not scores.empty else 0.0
    max_eng = float(scores["engineered_mi"].max()) if not scores.empty else 0.0
    legacy_floor = float(min_abs_mi_frac) * max(max_raw, max_eng)
    # Layer 27 noise-aware floor: when ALL raw + engineered
    # baselines sit in the noise band (typical all-noise frame), the
    # legacy ``frac * max(...)`` reference is itself noise - any FP
    # candidate clears it. The mean+3*std reference is statistical:
    # columns drawn from the same noise distribution exceed it only on
    # the extreme tail, knocking the per-slot FP rate below 5%. On
    # real-signal frames the max baseline is many std above the mean, so
    # the legacy floor dominates and selection is unchanged.
    pool = np.concatenate([
        scores["baseline_mi"].to_numpy(),
        scores["engineered_mi"].to_numpy(),
    ]) if not scores.empty else np.array([])
    if pool.size >= 4:
        med = float(np.median(pool))
        mad = float(np.median(np.abs(pool - med)))
        # 1.4826 * MAD ~= std for a normal distribution; median-based
        # stats are robust to a few legitimate-signal outliers dragging
        # the mean up (which would lift the noise floor above true
        # signals - false-negative regression observed at Layer 25
        # seed=13 when mean+3*std was used).
        noise_floor = med + 3.5 * 1.4826 * mad
    else:
        noise_floor = 0.0
    abs_floor = max(legacy_floor, noise_floor)
    qualified = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] >= abs_floor)]
    # W6 abs-MAD floor instrumentation (pure-record; no decision change):
    # record every candidate that CLEARED the uplift gate but missed the
    # absolute floor - the ``marginal_uplift_floor`` gate kill the session
    # previously had to diagnose by hand. Selection is byte-identical with or
    # without the sink.
    if reject_sink is not None and not scores.empty:
        _killed = scores[(scores["uplift"] >= float(min_uplift)) & (scores["engineered_mi"] < abs_floor)]
        for _row in _killed.itertuples(index=False):
            try:
                reject_sink(
                    gate="marginal_uplift_floor",
                    candidate=str(_row.engineered_col),
                    operands=tuple(_row.source_cols),
                    operator=str(_row.transform),
                    observed=float(_row.engineered_mi),
                    threshold=float(abs_floor),
                    reason="mi_greedy abs-MAD floor: engineered_mi below med+k*MAD noise floor",
                )
            except Exception as e:  # nosec B110 - swallow converted to debug-log, non-fatal by design  # noqa: PERF203 - per-iteration fault isolation is intentional, not a hoisting candidate
                log_throttle(logger, "mi_greedy_reject_sink_failed", logging.WARNING, "mi_greedy: reject_sink raised %s: %s; the rejection ledger misses this candidate", type(e).__name__, e)
    winners = qualified.head(int(top_k))
    keep = list(winners["engineered_col"])
    # parsed list aligned with the winners (in winner order).
    name_to_parsed = dict(zip(names_all, parsed_per_eng))
    parsed_winners = [name_to_parsed[n] for n in keep]
    return keep, scores, parsed_winners

def greedy_mi_fe_construct(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    seed_cols_count: int = 5,
    top_k: int = 5,
    include_unary: bool = True,
    include_binary: bool = True,
    include_trig_on_bounded: bool = True,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
    reject_sink: Optional[Callable[..., None]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end MI-greedy feature constructor.

    Pipeline:
      1. Pick the top-N source columns by raw MI(x; y) (``seed_cols_count``).
         Restricts the candidate explosion: with C transforms and N source
         columns we enumerate ~N unary + N*(N-1) binary candidates per
         non-commutative transform, capped well under O(p^2 * C).
      2. Stream candidates via ``iter_candidates`` over those seed columns.
      3. Materialise every candidate into a working DataFrame.
      4. Batch MI score; apply the two-gate selection.
      5. Append winners to X; return (X_augmented, scores).

    Engineered column naming: ``f"{transform}({col})"`` for unary,
    ``f"({col_i}__{transform}__{col_j})"`` for binary.
    """
    from ._orthogonal_univariate_fe import _mi_classif_batch

    # 1. Seed pool.
    candidates_pool = [c for c in (cols if cols is not None else X.columns) if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    if not candidates_pool:
        return X, pd.DataFrame(columns=[
            "engineered_col", "transform", "source_cols",
            "baseline_mi", "engineered_mi", "uplift",
        ])
    # See _greedy_score_and_select's matching fix above -
    # densify via np.unique instead of a truncating `.astype(np.int64)`.
    _y_raw = np.asarray(y)
    _, y_arr = np.unique(_y_raw, return_inverse=True)
    y_arr = y_arr.astype(np.int64)
    raw_arr = X[candidates_pool].to_numpy(dtype=_crit_np_dtype())
    raw_mi = _mi_classif_batch(raw_arr, y_arr, nbins=nbins)
    order = np.argsort(-raw_mi, kind="stable")  # plug-in MI is quantised, so ties are real: break them by position, reproducibly
    seed_cols = [candidates_pool[i] for i in order[: int(seed_cols_count)]]

    # 2. Enumerate candidates.
    candidates = list(iter_candidates(
        X, cols=seed_cols,
        include_unary=include_unary,
        include_binary=include_binary,
        include_trig_on_bounded=include_trig_on_bounded,
    ))

    # 3-4. Materialise + score + select. On the device the candidates are built and scored resident and only the winners are materialised here.
    from ._mi_greedy_device import score_candidates_device, use_device

    if use_device(len(X)):
        scored = score_candidates_device(X, candidates, y_arr, nbins)
        if scored is not None:
            names, parsed_dev, eng_mi_dev = scored
            keep, scores, _parsed_winners = _greedy_score_and_select(
                X[seed_cols], None, parsed_dev, y_arr,
                top_k=top_k, min_uplift=min_uplift,
                min_abs_mi_frac=min_abs_mi_frac, nbins=nbins,
                reject_sink=reject_sink, eng_names=names, eng_mi=eng_mi_dev,
            )
            if not keep:
                return X.copy(deep=False), scores
            wanted = [p for n_, p in zip(names, parsed_dev) if n_ in set(keep)]
            winners, _ = generate_mi_greedy_features(X, wanted)
            return pd.concat([X, winners[keep]], axis=1), scores
    engineered, parsed = generate_mi_greedy_features(X, candidates)
    if engineered.empty:
        return X, pd.DataFrame(columns=[
            "engineered_col", "transform", "source_cols",
            "baseline_mi", "engineered_mi", "uplift",
        ])
    raw_X_for_baseline = X[seed_cols]
    keep, scores, _parsed_winners = _greedy_score_and_select(
        raw_X_for_baseline, engineered, parsed, y_arr,
        top_k=top_k, min_uplift=min_uplift,
        min_abs_mi_frac=min_abs_mi_frac, nbins=nbins,
        reject_sink=reject_sink,
    )

    # 5. Append winners.
    if keep:
        X_aug = pd.concat([X, engineered[keep]], axis=1)
    else:
        X_aug = X.copy(deep=False)
    return X_aug, scores

# ---------------------------------------------------------------------------
# Recipe-aware wrapper for MRMR.fit auto-wiring.
# ---------------------------------------------------------------------------

def greedy_mi_fe_construct_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    seed_cols_count: int = 5,
    top_k: int = 5,
    include_unary: bool = True,
    include_binary: bool = True,
    include_trig_on_bounded: bool = True,
    min_uplift: float = 1.05,
    min_abs_mi_frac: float = 0.1,
    nbins: int = 10,
    reject_sink: Optional[Callable[..., None]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[EngineeredRecipe]]:
    """Same as :func:`greedy_mi_fe_construct` but additionally returns a list of
    ``EngineeredRecipe`` objects (one per appended column) so MRMR.transform
    can replay each column on test data without re-running the MI ranking
    AND without referencing y.

    Returns
    -------
    (X_augmented, scores, recipes)
    """
    from .engineered_recipes import build_mi_greedy_transform_recipe

    X_aug, scores = greedy_mi_fe_construct(
        X, y,
        cols=cols, seed_cols_count=seed_cols_count, top_k=top_k,
        include_unary=include_unary, include_binary=include_binary,
        include_trig_on_bounded=include_trig_on_bounded,
        min_uplift=min_uplift, min_abs_mi_frac=min_abs_mi_frac, nbins=nbins,
        reject_sink=reject_sink,
    )
    appended = [c for c in X_aug.columns if c not in X.columns]
    recipes = []
    for name in appended:
        # Parse the name back to (src_cols, transform). The naming is stable
        # so this is deterministic for any column whose source name doesn't
        # itself contain a ``__<transform>__`` substring (rare; we don't
        # silently overwrite user column names).
        parsed_bin = _parse_binary_name(name)
        parsed_un = _parse_unary_name(name)
        if parsed_bin is not None:
            tname, col_i, col_j = parsed_bin
            recipes.append(build_mi_greedy_transform_recipe(
                name=name, transform=tname, src_names=(col_i, col_j),
            ))
        elif parsed_un is not None:
            tname, col = parsed_un
            recipes.append(build_mi_greedy_transform_recipe(
                name=name, transform=tname, src_names=(col,),
            ))
        else:
            log_throttle(
                logger,
                "mi_greedy_fe_cannot_parse_column",
                logging.WARNING,
                "greedy_mi_fe_construct_with_recipes: cannot parse engineered " "column %r back to (transform, source); skipping recipe.",
                name,
            )
    return X_aug, scores, recipes

# ---------------------------------------------------------------------------
# Recipe replay helper - imported by engineered_recipes._apply_mi_greedy_transform.
# Defined here so the transform registry lookup lives next to the registry
# itself (single source of truth) instead of being duplicated inside the
# recipes module.
# ---------------------------------------------------------------------------

def apply_mi_greedy_transform(
    transform: str, src_values: list[np.ndarray],
) -> np.ndarray:
    """Replay a single MI-greedy transform. Used by ``_apply_mi_greedy_transform``
    in ``engineered_recipes.py``. Centralises the transform-name -> callable
    lookup so a single edit to ``UNARY_TRANSFORMS`` / ``BINARY_TRANSFORMS``
    propagates to BOTH fit-time materialisation and transform-time replay.
    """
    if len(src_values) == 1:
        fn = UNARY_TRANSFORMS.get(transform) or TRIG_BOUNDED_TRANSFORMS.get(transform)
        if fn is None:
            raise KeyError(
                f"apply_mi_greedy_transform: unknown unary transform " f"{transform!r}; known: {sorted(UNARY_TRANSFORMS) + sorted(TRIG_BOUNDED_TRANSFORMS)}"
            )
        out = fn(src_values[0])
    elif len(src_values) == 2:
        if transform not in BINARY_TRANSFORMS:
            raise KeyError(f"apply_mi_greedy_transform: unknown binary transform " f"{transform!r}; known: {sorted(BINARY_TRANSFORMS)}")
        from ._mi_greedy_fe_ktc import binary_transform_auto

        out = binary_transform_auto(src_values[0], src_values[1], transform)
    else:
        raise ValueError(f"apply_mi_greedy_transform: src_values length {len(src_values)} " f"unsupported (only unary / binary registered).")
    return _zero_nonfinite(np.asarray(out, dtype=_crit_np_dtype()))
