"""Dealing with outliers in ML pipelines."""

from __future__ import annotations

# ----------------------------------------------------------------------------------------------------------------------------
# LOGGING
# ----------------------------------------------------------------------------------------------------------------------------

import logging

logger = logging.getLogger(__name__)

# ----------------------------------------------------------------------------------------------------------------------------
# Normal Imports
# ----------------------------------------------------------------------------------------------------------------------------


from typing import Any, Optional

from sklearn.ensemble import IsolationForest

# imblearn is optional at module import time — older installations are often
# broken against new sklearn (parse_version moved). `reject_outliers` imports
# it lazily so the rest of the module stays usable.
try:
    from imblearn import FunctionSampler  # noqa: F401
    from imblearn.pipeline import Pipeline as _ImbPipeline
    _HAS_IMBLEARN = True
except (ImportError, AttributeError):  # pragma: no cover
    # ImportError: imblearn not installed at all. AttributeError: version-skew against sklearn internals
    # (e.g. a moved/removed sklearn.utils.parse_version) that older imblearn releases probe at import time.
    _HAS_IMBLEARN = False
    _ImbPipeline = None

from sklearn.impute import SimpleImputer

# ----------------------------------------------------------------------------------------------------------------------------
# Core
# ----------------------------------------------------------------------------------------------------------------------------


def reject_outliers(
    X: Any,
    y: Any,
    model: Optional[Any] = None,
    verbose: bool = True,
    random_state: Optional[int] = 0,
) -> tuple[Any, Any]:
    """Function used to resample the dataset by dropping the outliers. Should be a part of imblearn Pipeline:

    from imblearn import FunctionSampler
    from imblearn.pipeline import Pipeline
    pipe = Pipeline([("out", FunctionSampler(func=reject_outliers, validate=False)), ("est", clf)])

    LEAKAGE WARNING: this function fits ``model`` on whatever ``X`` it is given and immediately predicts on that same
    ``X`` (a transductive fit+predict on one array). Used the recommended way -- wrapped in an ``imblearn.FunctionSampler``
    inside a CV ``Pipeline`` -- ``X`` is refit per fold automatically and this is safe. Called directly on a
    train+val/test-combined array, the outlier model is instead fit using held-out rows, so which points get flagged as
    outliers (and dropped) is influenced by data the caller intends to hold out -- fit it ONLY on the current fold's
    train rows, never on a frame that also contains val/test rows.

    ``random_state`` seeds the default ``IsolationForest`` (default 0, so the kept rows are reproducible run to run; pass ``None`` for a fresh draw);
    it is ignored when ``model`` is given. The default pipeline's ``SimpleImputer`` drops all-NaN columns internally, which does not affect the returned rows.
    """

    if model is None:
        if not _HAS_IMBLEARN:
            raise ImportError("imblearn is required for the default reject_outliers pipeline; install imblearn or pass `model=`.")
        model = _ImbPipeline([("imp", SimpleImputer()), ("est", IsolationForest(random_state=random_state))])

    model.fit(X)
    y_pred = model.predict(X)
    idx = y_pred == 1

    if verbose:
        logger.info("Outlier rejection: received %s samples, kept %s", len(X), idx.sum())

    return X[idx], y[idx]


# ----------------------------------------------------------------------------------------------------------------------------
# Salvaged from training_old.py (outlier scoring helpers)
# ----------------------------------------------------------------------------------------------------------------------------

import numpy as np

try:
    import numba
    from numba import njit, prange

    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False
    prange = range
    numba = None

    from mlframe._numba_fallback import njit


def compute_outlier_detector_score(detector: Any, X: Any) -> np.ndarray:
    """Map sklearn anomaly-detector .predict output (+1/-1) to binary 0/1 score.

    NaN-safe: replaces NaNs in result with 0 (inlier-by-default).
    """
    is_inlier = detector.predict(X)
    is_inlier = np.asarray(is_inlier)
    score = (is_inlier == -1).astype(float)
    score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
    return np.asarray(score)


@njit(cache=True, parallel=True)
def count_num_outofranges(X: np.ndarray, mins: np.ndarray, maxs: np.ndarray) -> np.ndarray:
    """For each row of X, count how many features fall outside [mins, maxs].

    Per-row independent integer reduction parallelised over rows via prange; the per-row count is order-invariant so the result is bit-identical to the
    serial loop regardless of thread scheduling (measured 3-3.8x at n=10M across d in {4,8,30}, 2026-06-14).
    """
    n, d = X.shape
    out = np.zeros(n, dtype=np.int64)
    for i in prange(n):
        c = 0
        for j in range(d):
            v = X[i, j]
            if v < mins[j] or v > maxs[j]:
                c += 1
        out[i] = c
    return out


@njit(parallel=True)
def _nanminmax_cols(X: np.ndarray):
    """Per-column NaN-ignoring min and max in ONE fused pass (replaces two full np.nanmin + np.nanmax sweeps).

    Returns ``(mins, maxs)`` bit-identical to ``np.nanmin(X, axis=0)`` / ``np.nanmax(X, axis=0)``: an all-NaN column yields +inf/-inf seeds
    that collapse to NaN to mirror numpy's empty-slice result. Halves the memory traffic (one sweep, not two) and parallelises over row chunks;
    the per-column min/max reduction is order-invariant so the result is independent of thread scheduling (measured ~2-3x at n=10M, 2026-06-15).
    """
    n, d = X.shape
    nt = numba.get_num_threads()
    lmins = np.full((nt, d), np.inf)
    lmaxs = np.full((nt, d), -np.inf)
    lseen = np.zeros((nt, d), dtype=np.bool_)
    chunk = (n + nt - 1) // nt
    for t in prange(nt):
        s = t * chunk
        e = s + chunk
        if e > n:
            e = n
        for i in range(s, e):
            for j in range(d):
                v = X[i, j]
                if v == v:  # not NaN
                    lseen[t, j] = True
                    if v < lmins[t, j]:
                        lmins[t, j] = v
                    if v > lmaxs[t, j]:
                        lmaxs[t, j] = v
    mins = np.empty(d, dtype=X.dtype)
    maxs = np.empty(d, dtype=X.dtype)
    for j in range(d):
        mn = np.inf
        mx = -np.inf
        seen = False
        for t in range(nt):
            if lseen[t, j]:
                seen = True
            if lmins[t, j] < mn:
                mn = lmins[t, j]
            if lmaxs[t, j] > mx:
                mx = lmaxs[t, j]
        # All-NaN column: no non-NaN value seen (a column of only +inf is NOT empty) — collapse to NaN like numpy's empty-slice nanmin/nanmax.
        if not seen:
            mn = np.nan
            mx = np.nan
        mins[j] = mn
        maxs[j] = mx
    return mins, maxs


@njit
def _nanminmax_cols_serial(X: np.ndarray):
    """Serial per-column NaN-ignoring min/max in one pass; bit-identical to ``_nanminmax_cols`` but without the per-thread reduce buffer + join.

    The parallel kernel's thread-spawn + (nt, d) buffer allocation + reduction join lose to a plain serial sweep on small frames; the dispatcher in
    ``compute_naive_outlier_score`` routes small ``n*d`` here (crossover ~20k measured 2026-07: serial 46-83% faster below, parallel wins above)."""
    n, d = X.shape
    mins = np.full(d, np.inf, dtype=X.dtype)
    maxs = np.full(d, -np.inf, dtype=X.dtype)
    seen = np.zeros(d, dtype=np.bool_)
    for i in range(n):
        for j in range(d):
            v = X[i, j]
            if v == v:  # not NaN
                seen[j] = True
                if v < mins[j]:
                    mins[j] = v
                if v > maxs[j]:
                    maxs[j] = v
    for j in range(d):
        # All-NaN column: collapse to NaN like numpy's empty-slice nanmin/nanmax (mirrors the parallel kernel).
        if not seen[j]:
            mins[j] = np.nan
            maxs[j] = np.nan
    return mins, maxs


# Below this n*d the serial nanminmax sweep beats the parallel one (thread-spawn + reduce-buffer overhead dominates); measured crossover ~20k (2026-07).
_NANMINMAX_PARALLEL_MIN_ELEMS = 20_000


def _as_floating(a: np.ndarray) -> np.ndarray:
    """``a`` as an ndarray, unchanged when it is already float16/32/64 and cast to float64 otherwise (ints, bools, objects)."""
    arr = np.asarray(a)
    if arr.dtype.kind != "f":
        return arr.astype(np.float64)
    # numba has no float16 typing, so the kernels would fail on a half-precision frame: widen it to float32 (audit 26-F11).
    return arr.astype(np.float32) if arr.dtype == np.float16 else arr


def compute_naive_outlier_score(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Percentage of features in each X_test row outside train min/max bounds.

    Returns a float array in [0, 1] of length len(X_test).
    """
    # Floating inputs keep their dtype: the min/max sweep and the range comparisons are exact in float32 (float32 -> float64 is lossless), so a float64
    # copy of two full frames would change nothing but the memory. Only non-floating inputs are cast.
    X_train = _as_floating(X_train)
    X_test = _as_floating(X_test)
    if X_train.ndim == 1:
        X_train = X_train.reshape(-1, 1)
    if X_test.ndim == 1:
        X_test = X_test.reshape(-1, 1)
    # The njit kernel indexes train mins/maxs by X_test's feature columns; a feature-count mismatch reads out-of-bounds and returns silent garbage.
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(f"compute_naive_outlier_score: X_train has {X_train.shape[1]} features but X_test has {X_test.shape[1]}; feature counts must match.")
    # An empty train fold has no rows to derive mins/maxs from: nanmin/nanmax silently collapse to NaN, and every
    # subsequent X_test comparison against NaN is False -- reporting "no outliers anywhere" instead of raising, the
    # opposite of the intended out-of-range detection. Fail loudly instead of returning a silently-wrong all-zero score.
    if X_train.shape[0] == 0:
        raise ValueError("compute_naive_outlier_score: X_train has 0 rows; cannot compute train min/max bounds from an empty fold.")
    if _HAS_NUMBA:
        if X_train.shape[0] * X_train.shape[1] < _NANMINMAX_PARALLEL_MIN_ELEMS:
            mins, maxs = _nanminmax_cols_serial(X_train)
        else:
            mins, maxs = _nanminmax_cols(X_train)
    else:
        mins = np.nanmin(X_train, axis=0)
        maxs = np.nanmax(X_train, axis=0)
    d = X_test.shape[1]
    counts = count_num_outofranges(X_test, mins, maxs)
    return np.asarray(counts.astype(np.float64) / max(d, 1))


__all__ = ["reject_outliers", "compute_outlier_detector_score", "count_num_outofranges", "compute_naive_outlier_score"]
