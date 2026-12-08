"""Fingerprint, host-key and store-dir helpers of the Param-Oracle, carved out of _param_oracle.py (1k-LOC budget).

``mlframe.utils._param_oracle`` re-exports every name here, so existing imports keep working.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Any, Mapping, Sequence

from mlframe.utils.log_throttle import log_throttle
from mlframe.utils.numeric_floors import SD_FLOOR

# Same logger name as the parent module so log capture by name keeps matching.
logger = logging.getLogger("mlframe.utils._param_oracle")

# Continuous fingerprint dimensions used for k-NN distance. Categorical /
# string dims (dtype_kind) are matched exactly, not by euclidean distance.
_CONTINUOUS_FP_DIMS = (
    "n",
    "p",
    "sparsity",
    "mean_abs_skew",
    "mean_kurtosis",
    "cardinality_mean",
    "mean_abs_corr",
)

# Dims that span orders of magnitude (sizes / counts) use LOG bucketing.
# Dims bounded in [0, 1] (fractions / correlations) would collapse to a
# single bucket under log10 (everything < 1 -> 0.0), so they use LINEAR
# bucketing at 0.1 resolution instead. Unbounded-but-not-size dims
# (skew, excess kurtosis) also use linear bucketing since they straddle 0.
_LOG_BUCKET_DIMS = ("n", "p", "cardinality_mean")
_LINEAR_BUCKET_DIMS = ("sparsity", "mean_abs_corr", "mean_abs_skew", "mean_kurtosis")


# ---------------------------------------------------------------------------
# Host key + store path (reuse pyutilz.performance.kernel_tuning.cache patterns)
# ---------------------------------------------------------------------------

def _host_key() -> str:
    """Per-host key. Reuses ``kernel_tuning_cache.hw_fingerprint`` when
    pyutilz is importable (same CPU+GPU+cc string that keys the kernel
    cache); falls back to the node name otherwise so the oracle still
    works without pyutilz."""
    try:
        from pyutilz.performance.kernel_tuning.cache import hw_fingerprint
        return str(hw_fingerprint())
    except Exception as e:
        logger.debug("hw_fingerprint() failed, falling back to platform.node(): %s", e)
        import hashlib
        import platform

        # The host name is hashed: this key is stored with every measurement row, and a store that is shared or committed must not carry the machine's name.
        return "node_" + hashlib.sha256((platform.node() or "unknown").encode("utf-8")).hexdigest()[:16]


def default_store_dir() -> str:
    """Resolve the Param-Oracle store directory.

    Mirrors ``kernel_tuning_cache.cache_dir`` layout: honours
    ``$PYUTILZ_KERNEL_CACHE_DIR`` (then ``~/.pyutilz``) and lives in a
    ``param_oracle/`` subdir so it sits beside, but never inside, the
    kernel-tuning JSONs.
    """
    override = os.environ.get("PYUTILZ_KERNEL_CACHE_DIR", "").strip()
    base = override if override else os.path.join(os.path.expanduser("~"), ".pyutilz")
    path = os.path.join(base, "param_oracle")
    os.makedirs(path, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Fingerprint helpers (stat-only)
# ---------------------------------------------------------------------------

_NAN_BUCKET = "nan"  # bucket value for an unmeasurable dimension


def _round_bucket(bucket):
    """Round a numeric bucket to 6 places; pass the ``_NAN_BUCKET`` marker through unchanged.

    ``linear_bucket`` returns the marker string for an unmeasurable value, and ``round`` of a string raised TypeError (a latent crash on NaN dims).
    """
    return bucket if isinstance(bucket, str) else round(bucket, 6)


def log_bucket(v: float) -> float | str:
    """Log-scale bucketiser for size-like dims (n, p, cardinality).

    ``round(log10(max(v, 1)) * 2) / 2`` -- half-decade buckets. Maps
    n=1000 and n=1050 to the same bucket (3.0), which is the size-stability
    property KernelTuningCache gets from its ``axis_N_max`` region caps.

    NOTE: only correct for dims that span orders of magnitude. Bounded
    fractional dims (sparsity, correlation, all in [0, 1]) collapse to 0.0
    here -- use :func:`linear_bucket` for those.
    """
    try:
        f = float(v)
    except (TypeError, ValueError) as _exc:
        logger.debug("log_bucket fell back to its default after %s", type(_exc).__name__)
        return 0.0
    if not math.isfinite(f):
        return _NAN_BUCKET  # keep the 'unmeasurable' marker in the key; 0.0 erased it (audit 29-F3)
    return round(math.log10(max(abs(f), 1.0)) * 2.0) / 2.0


def linear_bucket(v: float, resolution: float = 0.1) -> float | str:
    """Linear bucketiser for bounded / signed dims (correlation, sparsity,
    skew, excess kurtosis) where log10 would destroy resolution.

    Rounds to the nearest ``resolution`` step. A redundant dataset
    (corr~0.99 -> 1.0) and a clean one (corr~0.02 -> 0.0) land in DISTINCT
    buckets, which is exactly what the scorer-selection demo needs.
    """
    try:
        f = float(v)
    except (TypeError, ValueError) as _exc:
        logger.debug("linear_bucket fell back to its default after %s", type(_exc).__name__)
        return 0.0
    if not math.isfinite(f):
        return _NAN_BUCKET  # keep the 'unmeasurable' marker in the key; 0.0 erased it (audit 29-F3)
    return round(f / resolution) * resolution


def _as_2d_numeric(obj: Any):
    """Best-effort coercion of a DataFrame / Series / ndarray-like to a 2D
    numpy float array plus its raw column count. Returns (arr2d, n, p,
    dtype_kind) or None if the object is not array-like."""
    import numpy as np

    # polars / pandas DataFrame -> numpy
    arr = None
    dtype_kind = "f"
    n = p = 0
    _true_rows = None  # set only when the frame is pre-sampled below
    # Duck-type pandas/polars without importing them.
    if hasattr(obj, "to_numpy") and hasattr(obj, "shape"):
        try:
            # Bound the dense copy first: strided rows (deterministic, so the key is stable) before to_numpy (audit 29-F2).
            rows_total = int(obj.shape[0])
            cols_total = int(obj.shape[1]) if len(obj.shape) > 1 else 1
            max_rows = max(_FINGERPRINT_MIN_ROWS, _FINGERPRINT_MAX_CELLS // max(cols_total, 1))
            step = max(1, rows_total // max_rows) if rows_total > max_rows else 1
            if step > 1:
                sampled = obj.gather_every(step) if hasattr(obj, "gather_every") else obj.iloc[::step]
                raw = sampled.to_numpy()
                _true_rows = rows_total
            else:
                raw = obj.to_numpy()
                _true_rows = None
        except Exception as e:  # fallback: np.asarray below is tried when to_numpy fails
            logger.debug("to_numpy() conversion failed: %s", e)
            raw = None
        if raw is not None:
            arr = raw
    if arr is None:
        if isinstance(obj, np.ndarray):
            arr = obj
        else:
            try:
                arr = np.asarray(obj)
            except Exception as exc:
                logger.warning("_param_oracle: np.asarray(obj) failed, cannot compute stats for %r: %s", type(obj).__name__, exc)
                return None
    if arr.dtype == object or arr.dtype.kind in "USV":
        # object / string / bytes / void arrays: treat as categorical-ish, don't try numeric stats (astype(float64) would raise).
        dtype_kind = "O"
    else:
        dtype_kind = arr.dtype.kind
    if arr.ndim == 0:
        return None
    if arr.ndim == 1:
        n = int(arr.shape[0])
        p = 1
        arr2d = arr.reshape(-1, 1)
    else:
        n = int(arr.shape[0])
        arr2d = arr.reshape(n, -1)
        # The width is the one the statistics are computed over: reshape flattens every trailing dim, so shape[1] under-reported a
        # 3-D input's width (audit 29-F26).
        p = int(arr2d.shape[1])
    if _true_rows is not None:
        n = _true_rows  # the identity is the TRUE shape; arr2d holds only the strided sample
    return arr2d, n, p, dtype_kind


# The fingerprint is a handful of summary scalars, and every one of them converges long before the whole frame
# has been read. Computing them over the full frame made a function documented as "stat-only" and "cheap"
# materialize the caller's data as dense float64 plus roughly eight full (n, p) temporaries simultaneously --
# an OOM on the 100GB frames this project sizes for, in a helper whose result is a dict of eight numbers.
#
# Cells rather than rows, so a very wide frame is bounded too: 4M cells is ~32MB per float64 temporary.
_FINGERPRINT_MAX_CELLS = 4_000_000
_FINGERPRINT_MIN_ROWS = 1_000
# np.corrcoef materializes a (p, p) matrix; past this many columns it dominates everything else in the function.
_FINGERPRINT_MAX_CORR_COLS = 256


def _subsample_rows(arr2d, n: int, p: int):
    """Deterministic strided row sample bounding the work to ``_FINGERPRINT_MAX_CELLS``.

    Strided rather than random so the same input always fingerprints identically -- this value is a cache key.
    """
    if n <= _FINGERPRINT_MIN_ROWS:
        return arr2d
    max_rows = max(_FINGERPRINT_MIN_ROWS, _FINGERPRINT_MAX_CELLS // max(p, 1))
    if n <= max_rows:
        return arr2d
    return arr2d[:: max(1, n // max_rows)][:max_rows]


def _pick_fingerprint_candidate(args: Sequence[Any], kwargs: Mapping[str, Any]):
    """Return the first usable 2-D numeric view among the arguments, else the first flat categorical one, else None."""
    candidate = None
    flat_categorical = None  # first 1-D non-numeric argument (a string array, a ``columns=[...]`` list): used only when nothing better exists
    for a in list(args) + list(kwargs.values()):
        info = _as_2d_numeric(a)
        if info is None or info[1] <= 0:
            continue
        if info[3] == "O" and info[2] == 1:
            if flat_categorical is None:
                flat_categorical = info
            continue
        candidate = info
        break
    return candidate if candidate is not None else flat_categorical


def _moment_stats(a, finite_mask) -> tuple[float, float]:
    """Mean absolute skew and mean excess kurtosis over the columns with enough finite, non-constant values."""
    import numpy as np

    # Per-column moments, NaN-robust, computed VECTORISED across all columns
    # at once (a per-column Python loop was the cProfile hotspot). Columns
    # with < 3 finite values or ~zero variance contribute 0 to skew/kurtosis.
    # ``finite_mask`` is reused from above rather than recomputing the identical np.isfinite(a).
    n_finite = finite_mask.sum(axis=0)  # per-column finite count
    a0 = np.where(finite_mask, a, 0.0)  # NaNs -> 0 so they don't poison sums
    safe_cnt = np.where(n_finite > 0, n_finite, 1)
    col_mean = a0.sum(axis=0) / safe_cnt
    dev = np.where(finite_mask, a - col_mean, 0.0)
    # Centred moments accumulated from ONE squared-deviation array instead of separate z, z**3 and z**4
    # temporaries: three full (n, p) allocations become one, and the values are unchanged.
    dev2 = dev * dev
    var = dev2.sum(axis=0) / safe_cnt
    sd = np.sqrt(var)
    valid = (n_finite >= 3) & (sd > SD_FLOOR)
    sd_safe = np.where(sd > SD_FLOOR, sd, 1.0)
    skew_per_col = (dev2 * dev).sum(axis=0) / safe_cnt / sd_safe**3
    kurt_per_col = (dev2 * dev2).sum(axis=0) / safe_cnt / sd_safe**4 - 3.0  # excess kurtosis
    if valid.any():
        mean_abs_skew = float(np.mean(np.abs(skew_per_col[valid])))
        mean_kurtosis = float(np.mean(kurt_per_col[valid]))
    else:
        mean_abs_skew = 0.0
        mean_kurtosis = 0.0
    return mean_abs_skew, mean_kurtosis


def _mean_column_cardinality(a, finite_mask) -> float:
    """Mean number of distinct finite values per column, over the columns with at least 3 finite values."""
    import numpy as np

    # Cardinality stays per-column (np.unique sorts each column); only count
    # columns with >= 3 finite values so degenerate cols don't skew the mean.
    cards: list[float] = []
    for j in range(a.shape[1]):
        col = a[:, j]
        col = col[finite_mask[:, j]]
        if col.size < 3:
            continue
        cards.append(float(np.unique(col).size))
    # NaN when no column could be measured, for the same reason as `mean_abs_corr` below: 0.0 reads as "no
    # cardinality", which is a claim about the data rather than an admission that the probe failed.
    cardinality_mean = float(np.mean(cards)) if cards else float("nan")
    return cardinality_mean


def _mean_abs_corr(a, finite_mask) -> float:
    """Mean absolute off-diagonal correlation of the (column-capped) sample; NaN when the probe fails."""
    import numpy as np

    # Mean absolute off-diagonal correlation (redundancy signal). Guard for
    # p==1 and degenerate columns.
    mean_abs_corr = 0.0
    if a.shape[1] >= 2:
        # np.corrcoef builds a (p, p) matrix; on a wide frame that alone dwarfs everything else here, and the
        # summary this feeds is a single mean absolute off-diagonal correlation.
        n_corr_cols = min(a.shape[1], _FINGERPRINT_MAX_CORR_COLS)
        with np.errstate(invalid="ignore", divide="ignore"):
            filled = np.where(finite_mask[:, :n_corr_cols], a[:, :n_corr_cols], np.nan)
            # Use pairwise complete via column-mean imputation (cheap, stat-only).
            col_means = np.nanmean(filled, axis=0)
            col_means = np.where(np.isfinite(col_means), col_means, 0.0)
            inds = np.where(np.isfinite(filled), filled, col_means)
            try:
                corr = np.corrcoef(inds, rowvar=False)
                if corr.ndim == 2 and corr.shape[0] >= 2:
                    iu = np.triu_indices_from(corr, k=1)
                    vals = corr[iu]
                    vals = vals[np.isfinite(vals)]
                    if vals.size:
                        mean_abs_corr = float(np.mean(np.abs(vals)))
            except Exception as e:
                # NaN, not 0.0. This value is part of the dataset FINGERPRINT the oracle keys and scores
                # against, and 0.0 is a legal, meaningful reading -- "these columns are uncorrelated" -- so
                # substituting it on failure does not degrade the fingerprint, it FALSIFIES it, and the oracle
                # can then return hyperparameters tuned for a differently-shaped dataset. NaN is not a value any
                # real frame produces, so a fingerprint carrying one is visibly incomplete.
                logger.warning(
                    "param_oracle: mean absolute correlation failed (%s: %s); recording it as NaN so the "
                    "fingerprint reads as INCOMPLETE rather than as an uncorrelated dataset.",
                    type(e).__name__,
                    e,
                )
                mean_abs_corr = float("nan")
    return mean_abs_corr


def default_fingerprint(args: Sequence[Any], kwargs: Mapping[str, Any]) -> dict:
    """Stat-only fingerprint of the first array/DataFrame-like positional or
    keyword argument.

    Returns a dict of scalars ONLY -- never any raw data::

        {n, p, dtype_kind, sparsity, mean_abs_skew, mean_kurtosis,
         cardinality_mean, mean_abs_corr}

    Robust to non-numeric / object columns, NaNs, and tiny inputs. Used as
    the default ``fingerprint_fn``; callers with domain knowledge can pass
    their own.
    """
    import numpy as np

    candidate = _pick_fingerprint_candidate(args, kwargs)

    if candidate is None:
        return {
            "n": 0, "p": 0, "dtype_kind": "?", "sparsity": 0.0,
            "mean_abs_skew": 0.0, "mean_kurtosis": 0.0,
            "cardinality_mean": 0.0, "mean_abs_corr": 0.0,
        }

    arr2d, n, p, dtype_kind = candidate
    # ``n`` and ``p`` stay the TRUE shape -- they are part of the fingerprint's identity. Only the statistics
    # below are computed on a bounded sample.
    if arr2d.shape[0] == n:  # not pre-sampled above
        arr2d = _subsample_rows(arr2d, n, p)

    if dtype_kind == "O":
        # Object/categorical: only cheap structural stats.
        try:
            card = float(np.mean([len(np.unique(arr2d[:, j].astype(str))) for j in range(arr2d.shape[1])]))
        except Exception as e:
            log_throttle(logger, "_param_oracle.default_fingerprint", logging.WARNING, "categorical cardinality computation failed: %s", e)
            card = 0.0
        return {
            "n": n, "p": p, "dtype_kind": "O", "sparsity": 0.0,
            "mean_abs_skew": 0.0, "mean_kurtosis": 0.0,
            "cardinality_mean": card, "mean_abs_corr": 0.0,
        }

    a = arr2d.astype(np.float64, copy=False)
    finite_mask = np.isfinite(a)
    total = a.size if a.size else 1  # a zero-size sample makes every ratio below 0/0; 1 keeps them at 0.0 rather than NaN
    n_zero = int(np.sum(finite_mask & (a == 0.0)))
    n_nan = int(np.sum(~finite_mask))
    sparsity = float((n_zero + n_nan) / total)

    mean_abs_skew, mean_kurtosis = _moment_stats(a, finite_mask)
    cardinality_mean = _mean_column_cardinality(a, finite_mask)
    mean_abs_corr = _mean_abs_corr(a, finite_mask)

    return {
        "n": n,
        "p": p,
        "dtype_kind": str(dtype_kind),
        "sparsity": sparsity,
        "mean_abs_skew": mean_abs_skew,
        "mean_kurtosis": mean_kurtosis,
        "cardinality_mean": cardinality_mean,
        "mean_abs_corr": mean_abs_corr,
    }


def bucketize_fingerprint(fp: Mapping[str, Any]) -> dict:
    """Map a raw fingerprint dict to its log-bucketed form. Continuous dims
    are log-bucketed; categorical (dtype_kind) is passed through verbatim.
    This is the key used for exact-match lookup and persistence."""
    out: dict[str, Any] = {}
    for k, v in fp.items():
        if k == "dtype_kind":
            out[k] = str(v)
        elif k in _LOG_BUCKET_DIMS:
            out[k] = log_bucket(v)
        elif k in _LINEAR_BUCKET_DIMS:
            out[k] = _round_bucket(linear_bucket(v))
        else:
            # Unknown extra dim: linear-bucket if numeric (safe for both
            # bounded and size-ish unknowns at 0.1 res), else pass through.
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[k] = _round_bucket(linear_bucket(v))
            else:
                out[k] = v
    return out
