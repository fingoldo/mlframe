"""Layer 90: NUMERIC DECOMPOSITION FE with bootstrap-MI gate.

NVIDIA cuDF Kaggle-Grandmaster blog technique #4 - *multi-precision rounding
+ digit extraction*. Two cheap, pure-arithmetic transforms on a numeric column:

* **rounding**: ``round(x / p) * p`` for a ladder of precisions
  ``p in {1, 0.1, 0.01, 0.001}``. The coarse-precision variants act as
  step-function / bucket detectors - they collapse within-bucket jitter so a
  target that is piecewise-constant in coarse ``x`` (a price-anchored signal:
  "anything in [10, 20) behaves the same") becomes a clean low-entropy
  predictor. A model can recover the step boundary far more cheaply from
  ``round(x, 1)`` than from raw ``x``.
* **digit extraction**: ``floor(x * 10^k) mod 10`` - the ``k``-th decimal
  digit. Captures cents-digit / encoded-id-substructure signals: e.g. a price
  whose *cents* digit encodes a hidden category (psychological-pricing buckets,
  store-id-in-the-decimals, checksum digits). These are INVISIBLE to any
  monotone transform of raw ``x`` because the signal lives in the
  low-order digit, orthogonal to magnitude.

THE IT enhancement (the key over a naive emit-everything blast):
each candidate precision / digit feature is gated by **Layer 62 bootstrap-
stable MI** - we keep a decomposition feature only when its MI lower
confidence bound (``mean - 1.96 * std`` over B bootstrap subsamples) clears the
raw column's MI lower CB by a margin. A precision whose rounded value carries
no MI beyond the raw column (the common case on a *smooth* target, where
rounding is just lossy raw ``x`` and digit extraction is pure noise) lands
inside the raw column's noise band and is DROPPED. Only decompositions that add
genuinely stable signal survive. This reuses
``_orthogonal_bootstrap_mi_fe.score_features_by_bootstrap_mi`` verbatim - the
same lower-CB ranking primitive, applied to a different candidate family.

Polynomial extension
---------------------
A rounded column composes naturally with a Layer 21 Chebyshev basis: a target
that is a step function of ``x`` is exactly a low-degree polynomial in the
*rounded* coordinate, so ``T_n(round(x, p))`` captures multi-step staircases
that neither raw Chebyshev (smooth) nor a single rounding bucket can. We do not
wire round -> basis into the default pipeline (no measured win on the Layer 90
fixtures), but the rounded columns this module emits are valid inputs to the
existing ``generate_univariate_basis_features`` route should a caller opt in.

Recipe replay
-------------
Two new recipe kinds, both pure arithmetic on X (no y reference -> leakage-free
by construction):

* ``numeric_rounding``  : ``extra = {precision: float}`` -> ``round(x/p)*p``
* ``digit_extract``     : ``extra = {digit_position: int}`` -> ``floor(x*10^k) % 10``

NOT wired into ``MRMR.fit`` by default - opt-in via
``fe_numeric_decompose_enable=True``.
"""

from __future__ import annotations

from mlframe.system import host_memory
from typing import cast
import logging
import math
from typing import Any, Optional, Sequence

import numpy as np
from ._fe_frame_ops import fe_frame_from_columns
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
import pandas as pd

from mlframe.utils.log_throttle import log_throttle
from typing import TYPE_CHECKING
from mlframe.feature_selection.filters._fe_family_timing import fe_timed

if TYPE_CHECKING:
    from .engineered_recipes import EngineeredRecipe

try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is a hard dep in practice
    from mlframe._numba_fallback import njit


@njit(cache=True, nogil=True)
def _round_to_precision_njit(arr: np.ndarray, p: Any) -> np.ndarray:
    """``np.round(arr / p) * p`` in one pass (round half to even, NaN and inf pass through)."""
    out = np.empty_like(arr)
    for i in range(arr.shape[0]):
        out[i] = np.rint(arr[i] / p) * p
    return out


@njit(cache=True, nogil=True)
def _digit_extract_njit(arr: np.ndarray, scale: float) -> np.ndarray:
    """Single-pass ``floor(x*scale) mod 10`` with NaN/inf -> 0. Fuses the
    numpy ``mul -> floor -> mod -> nan_to_num`` 4-pass (each allocating a
    temp) into one allocation-light C loop (~12x). Bit-identical."""
    n = arr.size
    # Intentional float64: numba-compiled loop cannot call the Python dtype helper; digit extraction runs at full precision
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = arr[i] * scale
        if not np.isfinite(v):
            out[i] = 0.0
        else:
            f = math.floor(v)
            out[i] = f - 10.0 * math.floor(f / 10.0)  # floor-mod 10
    return out


logger = logging.getLogger(__name__)

__all__ = [
    "ROUNDING_PREFIX",
    "DIGIT_PREFIX",
    "engineered_name_rounding",
    "engineered_name_digit",
    "apply_rounding",
    "apply_digit_extract",
    "generate_rounding_features",
    "generate_digit_features",
    "score_decompose_by_bootstrap_mi",
    "hybrid_numeric_decompose_fe",
    "hybrid_numeric_decompose_fe_with_recipes",
    "build_numeric_rounding_recipe",
    "build_digit_extract_recipe",
]

ROUNDING_PREFIX = "round"
DIGIT_PREFIX = "digit"


def _fmt_precision(precision: float) -> str:
    """Stable, name-safe token for a precision (``0.01`` -> ``"0p01"``)."""
    s = repr(float(precision))
    return s.replace("-", "m").replace(".", "p")


def engineered_name_rounding(col: str, precision: float) -> str:
    """Canonical engineered column name for a rounding feature."""
    return f"{col}__{ROUNDING_PREFIX}_{_fmt_precision(precision)}"


def engineered_name_digit(col: str, digit_position: int) -> str:
    """Canonical engineered column name for a digit-extraction feature."""
    return f"{col}__{DIGIT_PREFIX}_{int(digit_position)}"


def apply_rounding(x: np.ndarray, precision: float) -> np.ndarray:
    """``round(x / precision) * precision`` NaN-preserving;
    np.round uses banker's rounding (matches numpy semantics at fit + replay
    so train/test parity is exact)."""
    p = float(precision)
    if p <= 0.0:
        raise ValueError(f"rounding precision must be > 0; got {p!r}")
    arr = np.ascontiguousarray(x, dtype=_crit_np_dtype())
    if arr.ndim == 1:
        return np.asarray(_round_to_precision_njit(arr, arr.dtype.type(p)))  # one pass, the same float operations in the same width as the numpy chain below
    return cast("np.ndarray", np.round(arr / p) * p)


def apply_digit_extract(x: np.ndarray, digit_position: int) -> np.ndarray:
    """``floor(x * 10^k) mod 10`` - the ``k``-th decimal digit (k=0 -> the
    ones digit of the integer part for k<=0 convention; here k counts decimal
    places: k=0 is the first decimal, etc. per the design spec
    ``floor(x*10^k) mod 10``). Output in ``{0..9}``; NaN rows map to 0.

    The transform is sign-insensitive in the sense that it operates on the
    scaled value directly; negative inputs produce the floor-mod digit of the
    negative scaled value, which is deterministic and reproducible at replay.
    """
    k = int(digit_position)
    arr = np.ascontiguousarray(x, dtype=_crit_np_dtype())
    # Fused single-pass njit: floor(x*10^k) mod 10, NaN/inf -> 0 (matches the
    # nan_to_num scrubbing the rest of the FE pipeline applies). ~12x over the
    # numpy mul->floor->mod->nan_to_num 4-pass.
    return np.asarray(_digit_extract_njit(arr, 10.0**k))


def _numeric_cols(X: pd.DataFrame, cols: Optional[Sequence[str]]) -> list[str]:
    """Filter ``cols`` (or all of ``X``'s columns when None) down to those present in ``X`` with a numeric dtype."""
    candidates = list(cols) if cols is not None else list(X.columns)
    return [c for c in candidates if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]


def _device_columns(
    # Intentional float64: the replay's default output dtype; the fit passes the FE dtype
    X: pd.DataFrame,
    cols: Sequence[str],
    kind: int,
    params: Sequence[Any],
    # Intentional float64: the replay's default output dtype; the fit passes the FE dtype
    out_dtype: Any = np.float64,
) -> "np.ndarray | None":  # Intentional float64: the digit columns are emitted in double, as the host builds them
    """``(len(cols), len(params), n)`` columns made on the device when the tuned choice says so (kernel-tuning entry ``numeric_decompose_backend``) and a device is usable, else ``None`` (the host loop runs).
    A device fault falls back to the host with a throttled warning. ``out_dtype`` is the dtype the columns come back in (the rounding columns are emitted in the criterion dtype, the digit columns in double).
    """
    if not cols or not params:
        return None
    from ._numeric_decompose_gpu import decompose_columns_gpu, decompose_device_chosen

    if not decompose_device_chosen(len(X), len(cols), len(params), operands=(X,)):
        return None
    try:
        from ._gpu_policy import cuda_available_for_run

        if cuda_available_for_run():
            from ._fe_frame_ops import fe_column_values
            return decompose_columns_gpu(
                [fe_column_values(X, c) for c in cols], [kind] * len(params), params, out_dtype=out_dtype
            )  # the cast happens on the device, before the copy back
    except Exception as exc:  # a device fault must not lose the stage
        from mlframe.utils.log_throttle import log_throttle

        log_throttle(
            logger, "numeric_decompose.device_failed", logging.WARNING, "numeric decompose device path failed (%s: %s); host loop", type(exc).__name__, exc
        )
    return None


@fe_timed("rounding")
def generate_rounding_features(
    X: pd.DataFrame,
    num_cols: Optional[Sequence[str]] = None,
    precisions: Sequence[float] = (1, 0.1, 0.01, 0.001),
) -> pd.DataFrame:
    """For each (num_col, precision) emit ``round(x / precision) * precision``.

    Returns a DataFrame (same row index as ``X``) of the engineered columns
    only; column names follow :func:`engineered_name_rounding`. Pure function
    of ``X`` - no y reference.
    """
    cols = _numeric_cols(X, num_cols)
    dev = _device_columns(X, cols, 0, list(precisions), out_dtype=_crit_np_dtype())
    if dev is not None:
        return fe_frame_from_columns(
            {engineered_name_rounding(c, p): dev[i, j].astype(_crit_np_dtype()) for i, c in enumerate(cols) for j, p in enumerate(precisions)}, X.index
        )
    from ._edge_pool import map_on_edge_pool

    def _one_column(c):
        """The ``(name, values)`` pairs of one source column (numpy elementwise passes release the GIL, so columns run side by side)."""
        x = X[c].to_numpy()
        return [(engineered_name_rounding(c, p), apply_rounding(x, p)) for p in precisions]

    out: dict[str, np.ndarray] = {}
    for emitted in map_on_edge_pool(_one_column, cols):
        out.update(emitted)
    return fe_frame_from_columns(out, X.index)


@fe_timed("digit")
def generate_digit_features(
    X: pd.DataFrame,
    num_cols: Optional[Sequence[str]] = None,
    digit_positions: Sequence[int] = (0, 1, 2),
) -> pd.DataFrame:
    """For each (num_col, k) emit ``floor(x * 10^k) mod 10`` (the k-th decimal
    digit). Returns a DataFrame of engineered columns only; names follow
    :func:`engineered_name_digit`. Pure function of ``X`` - no y reference.
    """
    cols = _numeric_cols(X, num_cols)
    dev = _device_columns(X, cols, 1, list(digit_positions))
    if dev is not None:
        return fe_frame_from_columns({engineered_name_digit(c, k): dev[i, j] for i, c in enumerate(cols) for j, k in enumerate(digit_positions)}, X.index)
    from ._edge_pool import map_on_edge_pool

    def _one_column(c):
        """The ``(name, values)`` pairs of one source column."""
        x = X[c].to_numpy()
        return [(engineered_name_digit(c, k), apply_digit_extract(x, k)) for k in digit_positions]

    out: dict[str, np.ndarray] = {}
    for emitted in map_on_edge_pool(_one_column, cols):
        out.update(emitted)
    return fe_frame_from_columns(out, X.index)


def score_decompose_by_bootstrap_mi(
    raw_X: pd.DataFrame,
    eng_X: pd.DataFrame,
    y: np.ndarray,
    *,
    n_boot: int = 10,
    sample_fraction: float = 0.8,
    seed: int = 0,
    nbins: int = 10,
) -> pd.DataFrame:
    """Gate each decomposition feature by Layer 62 bootstrap-stable MI.

    Thin wrapper over
    :func:`_orthogonal_bootstrap_mi_fe.score_features_by_bootstrap_mi`. Each
    engineered column ``"{src}__{...}"`` maps back to its source via the
    ``__`` prefix (the L62 scorer's contract), so the per-replicate raw MI of
    ``src`` is the baseline that each precision / digit feature must clear.

    Returns the L62 scores frame (one row per engineered column) with columns
    ``engineered_col, source_col, baseline_mi_*, engineered_mi_*, uplift_*``,
    sorted by ``uplift_lcb`` descending. Drops nothing itself - the keep / drop
    decision lives in :func:`hybrid_numeric_decompose_fe`, which thresholds
    these lower-CB columns.
    """
    from ._orthogonal_bootstrap_mi_fe import score_features_by_bootstrap_mi

    return score_features_by_bootstrap_mi(
        raw_X,
        eng_X,
        y,
        n_boot=n_boot,
        sample_fraction=sample_fraction,
        seed=seed,
        nbins=nbins,
    )


def _parse_engineered_name(name: str):
    """``"{src}__round_0p1"`` -> ('numeric_rounding', src, 0.1);
    ``"{src}__digit_2"`` -> ('digit_extract', src, 2). Returns None on a name
    that doesn't match either convention.

    This used to split on the FIRST "__", which breaks for
    any raw source column whose own name contains "__" (e.g. flattened-JSON keys like "user__id", or even
    this codebase's own orth-basis engineered-column convention "{col}__{basis_code}{degree}"): for source
    "a__b", the emitted name "a__b__digit_1" split to src="a", suffix="b__digit_1", matching neither prefix
    check, silently returning None - hybrid_numeric_decompose_fe_with_recipes then skipped building a
    recipe for that column even though it stayed in X_aug/appended and could be selected, a silent
    fit/serve mismatch. Anchor on the KNOWN suffix pattern instead: rsplit on "__" and check the resulting
    suffix against the round_/digit_ prefixes, so any number of "__" occurrences in the source name (as
    long as it doesn't itself end in a round_/digit_-shaped segment) parses correctly.
    """
    if "__" not in name:
        return None
    src, suffix = name.rsplit("__", 1)
    if suffix.startswith(ROUNDING_PREFIX + "_"):
        tok = suffix[len(ROUNDING_PREFIX) + 1 :]
        try:
            prec = float(tok.replace("m", "-").replace("p", "."))
        except ValueError as _exc:
            logger.debug("_parse_engineered_name fell back to its default after %s", type(_exc).__name__)
            return None
        return ("numeric_rounding", src, prec)
    if suffix.startswith(DIGIT_PREFIX + "_"):
        tok = suffix[len(DIGIT_PREFIX) + 1 :]
        if not tok.lstrip("-").isdigit():
            return None
        return ("digit_extract", src, int(tok))
    return None


def hybrid_numeric_decompose_fe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    precisions: Sequence[float] = (1, 0.1, 0.01, 0.001),
    digit_positions: Sequence[int] = (0, 1, 2),
    top_k: int = 5,
    n_boot: int = 10,
    sample_fraction: float = 0.8,
    seed: int = 0,
    nbins: int = 10,
    min_uplift_lcb: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Numeric-decomposition FE pipeline with a bootstrap-stable MI gate.

    1. Generate the rounding + digit-extraction candidate columns.
    2. Score every candidate by Layer 62 bootstrap-stable MI uplift (lower CB).
    3. Keep candidates whose ``uplift_lcb >= min_uplift_lcb`` (with 95 %
       confidence the decomposition's MI is at least the raw column's MI) AND
       whose ``engineered_mi_lcb`` clears a MAD noise floor on the candidate
       distribution. Take the top-K survivors by ``uplift_lcb``.

    Candidates that are merely lossy copies of raw ``x`` (smooth-target case:
    rounding adds nothing, digits are noise) sit at ``uplift_lcb ~ 1`` with a
    wide CI and fall below the gate -> dropped. This is the IT enhancement that
    keeps the decomposition family from flooding the feature matrix.

    Returns ``(X_augmented, scores)`` where ``scores`` is the full L62 ranking
    (survivors + rejects).
    """
    block_cols = _decompose_block_columns(X, cols, len(precisions) + len(digit_positions))
    eng_builders = None
    if block_cols is not None:
        # the whole candidate frame would not fit the host budget (1M rows x 750 candidates = 2.8 GB): score it in blocks of source columns, rebuild the winners
        scores, eng_builders = _decompose_scores_in_blocks(
            X, y, cols, precisions, digit_positions, block_cols, n_boot=n_boot, sample_fraction=sample_fraction, seed=seed, nbins=nbins
        )
        eng = pd.DataFrame(index=X.index) if scores is None else None
    else:
        rounding = generate_rounding_features(X, num_cols=cols, precisions=precisions)
        digits = generate_digit_features(X, num_cols=cols, digit_positions=digit_positions)
        eng = pd.concat([rounding, digits], axis=1) if (not rounding.empty or not digits.empty) else pd.DataFrame(index=X.index)

    empty_cols = [
        "engineered_col",
        "source_col",
        "baseline_mi_mean",
        "baseline_mi_std",
        "baseline_mi_lcb",
        "engineered_mi_mean",
        "engineered_mi_std",
        "engineered_mi_lcb",
        "uplift_mean",
        "uplift_std",
        "uplift_lcb",
    ]
    if eng is not None and eng.empty:
        return X, pd.DataFrame(columns=empty_cols)

    if eng_builders is None:
        raw_X = X[_numeric_cols(X, cols)]
        scores = score_decompose_by_bootstrap_mi(
            raw_X,
            eng,
            y,
            n_boot=n_boot,
            sample_fraction=sample_fraction,
            seed=seed,
            nbins=nbins,
        )
    if scores.empty:
        return X, scores

    # MAD noise floor anchored on the RAW BASELINE MI distribution, NOT the
    # engineered-candidate distribution. The baseline_mi_lcb of the raw source
    # columns is the genuine null reference - "what a non-informative column's
    # MI looks like under this estimator + sample size". Anchoring the floor
    # there is robust to the case where MULTIPLE decompositions of the same
    # column carry signal: e.g. round(x,1.0), round(x,0.1) and round(x,0.01)
    # ALL recover an anchor-parity signal, making the engineered_mi_lcb
    # distribution BIMODAL. A median+MAD floor computed on that bimodal set
    # blows up (median lands between the noise and signal clusters, MAD is
    # huge) and rejects every genuine survivor (observed: 3 rounding features
    # at lcb=0.378 all dropped because the engineered-MAD floor inflated to
    # 1.17). The baseline distribution has no such bimodality - it is the
    # noise band by construction.
    base_lcb = scores["baseline_mi_lcb"].to_numpy()
    base_lcb = np.unique(base_lcb)  # one row per distinct raw source
    if base_lcb.size >= 4:
        med = float(np.median(base_lcb))
        mad = float(np.median(np.abs(base_lcb - med)))
        noise_floor = med + 3.5 * 1.4826 * mad
    else:
        # Too few raw sources to estimate a band robustly: fall back to a
        # small multiple of the max raw baseline (genuine signal must clear
        # the strongest noise column by a margin).
        noise_floor = 2.0 * float(base_lcb.max()) if base_lcb.size else 0.0
    # Two-gate: the ABSOLUTE stability requirement lives on
    # ``engineered_mi_lcb`` (the lower-confidence-bound of the engineered MI
    # itself, where bootstrap variance is well-behaved); the RELATIVE
    # improvement requirement uses ``uplift_mean`` rather than ``uplift_lcb``.
    # The uplift RATIO = engineered_mi / baseline_mi is statistically
    # degenerate when the baseline (raw source) MI sits near zero: dividing a
    # large, stable engineered MI by a tiny noisy denominator makes the ratio
    # variance explode, so ``uplift_lcb = mean - 1.96*std`` underflows to a
    # large NEGATIVE value even for genuine signal (observed: cents-digit
    # feature at engineered_mi_lcb=0.53 nats but uplift_lcb=-119 on seed=7,
    # because price's own MI ~= 0.003 with huge relative bootstrap spread).
    # ``uplift_mean`` stays a faithful "engineered beats raw on average"
    # gate; the LCB stability guarantee is fully carried by the absolute
    # engineered_mi_lcb noise floor.
    qualified = scores[(scores["uplift_mean"] >= float(min_uplift_lcb)) & (scores["engineered_mi_lcb"] >= noise_floor)]
    # Rank survivors by the STABLE absolute metric (engineered_mi_lcb), not
    # uplift_lcb: when several decompositions of the same near-zero-MI source
    # qualify, the uplift ratio's LCB ordering is dominated by denominator
    # noise (see the gate comment above). engineered_mi_lcb gives a faithful
    # "strongest genuine signal first" cut for the top-K.
    winners = qualified.sort_values("engineered_mi_lcb", ascending=False).head(int(top_k))
    keep = list(winners["engineered_col"])
    if keep and eng_builders is not None:
        eng = pd.DataFrame({name: eng_builders[name]() for name in keep}, index=X.index, copy=False)
    if not keep or eng is None:
        return X.copy(deep=False), scores
    return pd.concat([X, eng[keep]], axis=1), scores


_DECOMPOSE_BLOCK_BYTES = 512 * 1024 * 1024  # candidate bytes (float32 x the three copies of the per-column estimate) one block of source columns may hold


def _decompose_block_columns(X: pd.DataFrame, cols, per_source: int) -> "int | None":
    """Source columns per block when the full candidate frame would take more than a quarter of the available host memory (``MLFRAME_NUMERIC_DECOMPOSE_BLOCK_COLS``
    forces a block size), else ``None`` (one frame, as before)."""
    import os

    forced = os.environ.get("MLFRAME_NUMERIC_DECOMPOSE_BLOCK_COLS", "").strip()
    if forced.isdigit() and int(forced) > 0:
        return int(forced)
    n_src = len(_numeric_cols(X, cols))
    per_col = len(X) * max(1, per_source) * 4 * 3  # float32 candidates, held as the frame, its array copy and the concat
    try:
        # a quarter of the available RAM, but never more than ``_DECOMPOSE_BLOCK_BYTES``: with a quarter of 9.6 GB the 100000 x 400 fit took two blocks of 285 columns and held 2.8 GB; blocks of 60 columns (512 MB)
        # hold 0.76 GB and ran 19 percent faster (13.5 s against 11.0 s steady, same 5 result columns): the candidates are independent, so the block size changes the memory and the cache behaviour, not the result
        budget = min(host_memory()[0] // 4, _DECOMPOSE_BLOCK_BYTES)
    except Exception as exc:
        log_throttle(logger, "_numeric_decompose_fe.except_428", logging.INFO, "numeric decompose blocks: available RAM unreadable (%r); one block", exc)
        return None
    if n_src * per_col <= budget:
        return None
    return max(1, budget // max(1, per_col))


def _decompose_block_on_device(X: pd.DataFrame, sub: Sequence[str], precisions: Sequence[float], digit_positions: Sequence[int], dt: Any) -> "np.ndarray | None":
    """The column-major host matrix :func:`_decompose_block_frame` fills, built on the device from the source columns the frame store holds (``_fe_cells_device.elementwise_cells_rows``, the same arithmetic as
    ``apply_rounding`` / ``apply_digit_extract``) in (candidate, row) order and copied back in one transfer as the column-major matrix; ``None`` when the store does not hold every source column (or there is no
    usable device): the host fill runs. 500 sources x 7 candidates of 30000 rows were 0.4 s of host fill per block."""
    from ._fe_frame_device_store import _enabled

    if not _enabled():
        return None
    try:
        import cupy as cp

        from ._fe_cells_device import elementwise_cells_rows

        specs = [(c, "round", p) for c in sub for p in precisions] + [(c, "digit", k) for c in sub for k in digit_positions]
        rows = elementwise_cells_rows(cp, X, specs, dt)
        if rows is None:
            return None
        return cast("np.ndarray", cp.asnumpy(rows).T)  # (candidates, rows) C order on the device is the (rows, candidates) column-major matrix on the host
    except Exception as exc:  # no device or an allocation failure: the host fill builds the block
        from ._oom_retry import reraise_oom

        reraise_oom(exc)
        logger.debug("numeric decompose block not built on the device (%s: %s)", type(exc).__name__, exc)
        return None


def _decompose_block_frame(X: pd.DataFrame, sub: Sequence[str], precisions: Sequence[float], digit_positions: Sequence[int]) -> "pd.DataFrame | None":
    """The rounding then digit columns of the source columns ``sub`` (the columns and order of ``concat([generate_rounding_features, generate_digit_features])``), written into ONE column-major matrix of the
    criterion dtype and wrapped as a frame without a copy; ``None`` when there is no column.

    The scorer reads the frame as ``to_numpy(dtype=criterion)``: from the two generator frames (criterion-dtype rounding blocks and double digit blocks) that was an interleave of every column, 0.77 s of 1491
    columns of 30000 rows on the main thread; from one matrix it is the matrix itself, in the column-major layout the interleave produced. The digits (0 to 9) are exact in either dtype, so the scorer sees the
    same numbers. Each source column is filled on the edge pool (the kernels release the GIL)."""
    if not len(sub) or not (len(precisions) or len(digit_positions)):
        return None
    from ._edge_pool import map_on_edge_pool

    dt = _crit_np_dtype()
    names = [engineered_name_rounding(c, p) for c in sub for p in precisions] + [engineered_name_digit(c, k) for c in sub for k in digit_positions]
    dev = _decompose_block_on_device(X, sub, precisions, digit_positions, dt)
    if dev is not None:
        return pd.DataFrame(dev, index=X.index, columns=names, copy=False)
    mat = np.empty((len(X), len(names)), dtype=dt, order="F")
    n_round = len(sub) * len(precisions)

    def _fill(i: int) -> None:
        """Columns of source ``sub[i]``: its rounding columns at ``i * len(precisions)`` on, its digit columns at ``n_round + i * len(digit_positions)`` on."""
        x = X[sub[i]].to_numpy()
        for j, p in enumerate(precisions):
            mat[:, i * len(precisions) + j] = apply_rounding(x, p)
        for j, k in enumerate(digit_positions):
            mat[:, n_round + i * len(digit_positions) + j] = apply_digit_extract(x, k)

    list(map_on_edge_pool(_fill, list(range(len(sub)))))
    return pd.DataFrame(mat, index=X.index, columns=names, copy=False)


def _decompose_scores_in_blocks(X, y, cols, precisions, digit_positions, block_cols: int, *, n_boot, sample_fraction, seed, nbins):
    """``(scores, builders)`` of the rounding + digit candidates scored block by block of source columns: each candidate's bootstrap statistics depend only on it, its
    source, ``y`` and the seeded resamples, so the rows are the one-frame ones; they are put back in the one-frame candidate order and sorted the same way.
    ``builders[name]()`` rebuilds a candidate column (the generators' own expression). ``(None, {})`` when there is no candidate."""
    num = _numeric_cols(X, cols)
    frames = []
    for i in range(0, len(num), int(block_cols)):
        sub = num[i : i + int(block_cols)]
        eng = _decompose_block_frame(X, sub, precisions, digit_positions)
        if eng is None:
            continue
        frames.append(score_decompose_by_bootstrap_mi(X[sub], eng, y, n_boot=n_boot, sample_fraction=sample_fraction, seed=seed, nbins=nbins))
        del eng
    builders: dict = {}
    for c in num:
        for p in precisions:
            builders[engineered_name_rounding(c, p)] = lambda c=c, p=p: apply_rounding(X[c].to_numpy(), p)
    for c in num:
        for k in digit_positions:
            builders[engineered_name_digit(c, k)] = lambda c=c, k=k: apply_digit_extract(X[c].to_numpy(), k)
    if not frames:
        return None, builders
    allrows = pd.concat(frames, ignore_index=True).set_index("engineered_col", drop=False)
    order = [name for name in builders if name in allrows.index]
    scores = allrows.loc[order].reset_index(drop=True).sort_values("uplift_lcb", ascending=False).reset_index(drop=True)
    return scores, builders


def hybrid_numeric_decompose_fe_with_recipes(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    cols: Optional[Sequence[str]] = None,
    precisions: Sequence[float] = (1, 0.1, 0.01, 0.001),
    digit_positions: Sequence[int] = (0, 1, 2),
    top_k: int = 5,
    n_boot: int = 10,
    sample_fraction: float = 0.8,
    seed: int = 0,
    nbins: int = 10,
    min_uplift_lcb: float = 1.0,
) -> tuple[pd.DataFrame, list[str], list[EngineeredRecipe], pd.DataFrame]:
    """Same as :func:`hybrid_numeric_decompose_fe` but additionally returns a
    list of recipes - one per appended column - so ``MRMR.transform`` can
    recompute each decomposition on test data without re-running the bootstrap
    MI gate. Each recipe is pure arithmetic on X (no y), so replay is
    leakage-free by construction.

    Returns ``(X_augmented, appended, recipes, scores)``.
    """
    from .engineered_recipes import (
        build_numeric_rounding_recipe,
        build_digit_extract_recipe,
    )

    X_aug, scores = hybrid_numeric_decompose_fe(
        X,
        y,
        cols=cols,
        precisions=precisions,
        digit_positions=digit_positions,
        top_k=top_k,
        n_boot=n_boot,
        sample_fraction=sample_fraction,
        seed=seed,
        nbins=nbins,
        min_uplift_lcb=min_uplift_lcb,
    )
    appended = [c for c in X_aug.columns if c not in X.columns]
    recipes = []
    for name in appended:
        parsed = _parse_engineered_name(name)
        if parsed is None:
            log_throttle(
                logger,
                "numeric_decompose_fe_cannot_parse_column",
                logging.WARNING,
                "hybrid_numeric_decompose_fe_with_recipes: cannot parse " "kind/param from column name %r; skipping recipe build.",
                name,
            )
            continue
        kind, src, param = parsed
        if kind == "numeric_rounding":
            recipes.append(
                build_numeric_rounding_recipe(
                    name=name,
                    src_name=src,
                    precision=float(param),
                )
            )
        else:  # digit_extract
            recipes.append(
                build_digit_extract_recipe(
                    name=name,
                    src_name=src,
                    digit_position=int(param),
                )
            )
    return X_aug, appended, recipes, scores


def build_numeric_rounding_recipe(
    *,
    name: str,
    src_name: str,
    precision: float,
) -> EngineeredRecipe:
    """Frozen recipe for ``round(X[src_name] / precision) * precision``. Replay
    is pure arithmetic on the source column - no y reference, no fitted state,
    so transform() is leakage-free and train/test exact."""
    from .engineered_recipes import EngineeredRecipe

    p = float(precision)
    if p <= 0.0:
        raise ValueError(f"numeric_rounding precision must be > 0; got {p!r}")
    return EngineeredRecipe(
        name=name,
        kind="numeric_rounding",
        src_names=(str(src_name),),
        extra={"precision": p},
    )


def build_digit_extract_recipe(
    *,
    name: str,
    src_name: str,
    digit_position: int,
) -> EngineeredRecipe:
    """Frozen recipe for ``floor(X[src_name] * 10^k) mod 10`` (the k-th decimal
    digit). Replay is pure arithmetic on the source column - no y reference."""
    from .engineered_recipes import EngineeredRecipe

    return EngineeredRecipe(
        name=name,
        kind="digit_extract",
        src_names=(str(src_name),),
        extra={"digit_position": int(digit_position)},
    )
