"""Accuracy-truth gate for engineered-feature candidates.

The MI-based FE acceptance gates (``_confirm_predictor`` conditional-MI, the
``score_features_by_mi_uplift`` binned-MI uplift) are fooled by the bias
inflation of plug-in MI: a Fourier / chirp / Hermite transform of a strong raw
signal gets an *inflated* MI estimate and outranks (and evicts) the raw column
even when it adds no real predictive value. This gates candidates on the
**multivariate downstream uplift** - does adding the engineered feature SET to
its raw source measurably improve a held-out linear probe? - the accuracy
ground truth, not a single-feature geometry heuristic.

Applied to the engineered columns AFTER ``_run_fe_step`` returns them (i.e. the
final screening candidates), NOT inside the generators - the generators are
reused for internal scorer routing, so filtering there corrupts the routing that
finds the genuine signal. At the post-FE-step level the routing has already run;
this only filters which engineered columns COMPETE in the screen, so a genuine
win (He2 on quadratic, the routed adaptive Fourier on an oscillation) is kept
and a hijacker (Fourier/chirp/He of a monotone / MNAR / leak column) is dropped
so it cannot evict the raw signal from support_.

Verified to separate all four cases (Hermite/Fourier x win/hijack) where a
single MI or R^2 metric cannot.
"""
from __future__ import annotations

from ._content_hasher import new_content_hasher
from functools import partial
import logging
import threading

import numpy as np
from mlframe.utils.env_flags import TRUE_VALUES, env_reader
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype
from mlframe._array_buffer import array_buffer
from ._fast_host_ops import ContentMemo

from mlframe._numba_parallel_guard import parallel_kernel_entry

logger = logging.getLogger(__name__)

# Minimum held-out score uplift (engineered over its raw source) to keep a candidate. Set just above the variance-reduced CV noise floor: with 10-fold averaging the per-column noise band is ~+-0.015, so this separates pure-noise / redundant columns (~0) from real signal while a genuine win clears it by an order of magnitude (~0.4).
_FE_UPLIFT_MIN: float = 0.015

# Content-keyed cache of the per-fold X_base-only CV scores (the ``_score(X_base)`` baseline).
# Several engineered SIBLINGS derived from the SAME raw source (x__He2, x__He3, x__T2, x__L2,
# ...) call ``measure_feature_uplift`` with an IDENTICAL X_base/y/seed - the baseline is
# deterministic (same KFold/StratifiedKFold split given the same seed) and was being refit
# from scratch for every sibling. Keyed on the exact inputs that determine the split + the
# baseline fit (X_base bytes, y bytes, classification, n_splits, seed); bounded FIFO like
# ``_INFER_CLS_MEMO`` above.
_BASELINE_CV_MEMO: dict = {}
_BASELINE_CV_MEMO_MAXSIZE = 64
# This and _INFER_CLS_MEMO below used the unlocked
# `if len(cache) > N: cache.pop(next(iter(cache)))` eviction idiom - see _unified_fe_gate.py's
# _FE_GATE_MEMO_LOCK note for the full rationale (same race class, same fix).
_FE_GATE_MEMO_LOCK = threading.Lock()

# Probe exceptions that took the fail-open branch of ``measure_feature_uplift`` (the candidate is kept because its uplift could not be measured). The count is process-wide and only grows; a fit reads the
# difference between its end and its start into ``fit_meta_['fe_probe_failures']``, so a probe that fails on every candidate is visible instead of looking like a gate that kept everything on merit.
_PROBE_FAILURES = 0
_PROBE_FAILURES_LOCK = threading.Lock()
# ``MLFRAME_FE_PROBE_STRICT=1`` makes a probe exception propagate instead of keeping the candidate: for tests and CI, where a failing probe is a defect to see, not a case to absorb.
_probe_strict_reader = env_reader("MLFRAME_FE_PROBE_STRICT")


def probe_failure_count() -> int:
    """How many probe exceptions took the fail-open branch in this process so far."""
    with _PROBE_FAILURES_LOCK:
        return _PROBE_FAILURES


def _note_probe_failure(exc: BaseException) -> None:
    """Count one fail-open probe exception, or re-raise it when ``MLFRAME_FE_PROBE_STRICT`` is on."""
    global _PROBE_FAILURES
    if (_probe_strict_reader() or "").strip().lower() in TRUE_VALUES:
        raise exc
    with _PROBE_FAILURES_LOCK:
        _PROBE_FAILURES += 1


def _baseline_cv_key(X_base: np.ndarray, y: np.ndarray, *, classification: bool, n_splits: int, seed: int, groups: np.ndarray | None = None):
    """Content-hash cache key for the ``X_base``-only CV baseline, or ``None`` when the
    inputs cannot be hashed cheaply (falls back to always recomputing - never crashes)."""
    try:
        # `h.update(a.data)` consumes the buffer; `.tobytes()` first materialises a full copy of it, and this key is
        # rebuilt for EVERY engineered sibling, so the copies are paid per candidate against the whole X_base.
        # blake2b rather than `hash(bytes)` because a 64-bit truncation that collides returns the WRONG cached
        # baseline silently; the dtype is part of the key because same-shape float32 and int32 buffers are the same
        # bytes and would otherwise share an entry.
        # (``_fe_resident_operands._content_hash`` deliberately accepts a 64-bit key: a collision there costs one stale operand upload at ~2**-64, not a cached score.)
        h = new_content_hasher()
        h.update(array_buffer(X_base))
        h.update(b"|y|")
        h.update(array_buffer(y))
        if groups is not None:
            h.update(b"|g|")
            h.update(array_buffer(np.ascontiguousarray(groups)))
        return (
            X_base.shape, X_base.dtype.str,
            y.shape, y.dtype.str,
            h.digest(),
            bool(classification), int(n_splits), int(seed),
        )
    except Exception as e:  # fallback: unhashable inputs skip the baseline cache, the baseline is recomputed
        logger.debug("_baseline_cv_key: could not hash X_base/y cheaply, falling back to always recomputing: %s", e)
        return None


def _newton_probe_enabled() -> bool:
    """Whether the binary probe may use the Newton fit (``MLFRAME_GATE_NEWTON=0`` keeps the scikit-learn fit for every fold)."""
    import os

    return os.environ.get("MLFRAME_GATE_NEWTON", "1") != "0"


def _held_out_probe_score(Xfull, *, tr, va, y_enc, classification, binary):
    """Fit a standardized logistic/linear probe on this fold's train rows ``tr`` of ``Xfull`` and return its score on the held-out rows ``va`` (ROC-AUC for binary, the hit rate for multiclass, R^2 for regression)."""
    from mlframe.metrics.core import fast_r2_score, fast_roc_auc

    from ._fe_accuracy_gate_newton_ktc import fit_logistic_ridge_newton_auto as fit_logistic_ridge_newton
    from ._linear_probes import ScaledLogistic, ScaledRidge

    # The train-fold mean and (population) standard deviation, a zero spread mapped to 1 as StandardScaler does; the scikit-learn transformer cost about half of a probe in input validation and its incremental moments.
    Xtr = Xfull[tr]
    mu = Xtr.mean(axis=0, dtype=np.float64)  # Intentional float64: the moment accumulators
    sd = Xtr.std(axis=0, dtype=np.float64)  # Intentional float64: the moment accumulators
    sd = np.where(sd > 10.0 * np.finfo(np.float64).eps * np.maximum(np.abs(mu), 1.0), sd, 1.0)
    Xt = ((Xtr - mu) / sd).astype(Xfull.dtype, copy=False)
    Xv = ((Xfull[va] - mu) / sd).astype(Xfull.dtype, copy=False)
    if classification:
        if binary and _newton_probe_enabled():
            # Unique optimum of a strictly convex fit: Newton reaches it at about half the scikit-learn call cost; no convergence -> the scikit-learn fit below decides.
            _fit = fit_logistic_ridge_newton(Xt, y_enc[tr], 1.0)
            if _fit is not None:
                _w, _b = _fit
                # Intentional float64: the Newton weights are double precision, so the held-out score is computed in that precision
                with parallel_kernel_entry():  # the AUC ranks with a parallel numba kernel: one thread in it at a time when candidates are probed concurrently
                    # Intentional float64: the Newton weights are double precision, so the held-out score is computed in that precision
                    return fast_roc_auc(y_enc[va], 1.0 / (1.0 + np.exp(-(np.asarray(Xv, dtype=np.float64) @ _w + _b))))
        m = ScaledLogistic(C=1.0, max_iter=200).fit(Xt, y_enc[tr])
        if binary:
            with parallel_kernel_entry():
                return fast_roc_auc(y_enc[va], m.predict_proba(Xv)[:, 1])
        # Multiclass accuracy (fraction correct); accuracy_ratio is CAP-AR (2*AUC-1),
        # a different quantity, so compute the exact hit-rate directly.
        return float(np.mean(y_enc[va] == m.predict(Xv)))
    from ._fe_probe_ridge_ktc import fit_ridge_closed_form_auto as fit_ridge_closed_form

    _ridge = fit_ridge_closed_form(Xt, y_enc[tr], 1.0)
    if _ridge is not None:
        # Intentional float64: the closed-form weights are double precision, so the held-out score is computed in that precision
        return fast_r2_score(y_enc[va], np.asarray(Xv, dtype=np.float64) @ _ridge[0] + _ridge[1])
    return fast_r2_score(y_enc[va], ScaledRidge(alpha=1.0).fit(Xt, y_enc[tr]).predict(Xv))


def _probe_splits(X_base: np.ndarray, y: np.ndarray, *, classification: bool, n_splits: int, seed: int, groups: np.ndarray | None):
    """Fold iterator of the uplift probe as ``(split_iter, y_enc, binary, n_splits)``, or ``None`` when the classes or the smallest class cannot support ``n_splits >= 2`` folds.

    Group-disjoint ``GroupKFold`` when at least two groups exist, otherwise stratified (classification) or plain shuffled ``KFold`` (regression). ``n_splits`` is returned clamped to what the folds support.
    """
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    if classification:
        classes, y_enc = np.unique(y, return_inverse=True)
        if classes.size < 2:
            return None
        binary = classes.size == 2
        n_splits = min(n_splits, int(np.min(np.bincount(y_enc))))
        if n_splits < 2:
            return None
        if groups is not None and np.unique(groups).size >= 2:
            n_splits = min(n_splits, int(np.unique(groups).size))
            split_iter = GroupKFold(n_splits=n_splits).split(X_base, y_enc, groups)
        else:
            split_iter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X_base, y_enc)
        return split_iter, y_enc, binary, n_splits
    y_enc = y.astype(_crit_np_dtype())
    if groups is not None and np.unique(groups).size >= 2:
        n_splits = min(n_splits, int(np.unique(groups).size))
        split_iter = GroupKFold(n_splits=n_splits).split(X_base, y_enc, groups)
    else:
        split_iter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X_base)
    return split_iter, y_enc, False, n_splits


def measure_feature_uplift(
    X_base: np.ndarray,
    X_eng: np.ndarray,
    y: np.ndarray,
    *,
    classification: bool,
    n_splits: int = 10,
    seed: int = 0,
    groups: np.ndarray | None = None,
) -> float | None:
    """Held-out uplift of a linear probe fitted on ``[X_base | X_eng]`` versus
    ``X_base`` alone. Positive => the engineered set adds generalisable signal.
    Returns the mean held-out score delta (AUC binary / accuracy multiclass /
    R^2 regression), or ``None`` when the uplift CANNOT be measured (degenerate
    input, too few rows/classes, or a probe exception). ``None`` is the fail-OPEN
    sentinel: callers must KEEP the engineered column when they cannot assess it
    (a probe that errors must not silently evict a candidate - the documented
    contract of ``keep_engineered_over_source``). A genuine measured zero uplift
    still returns ``0.0`` (and is correctly dropped).

    ``groups`` (per-row group ids) makes the probe folds group-disjoint (``GroupKFold``): with i.i.d. folds an engineered column that
    memorises group identity looks like held-out uplift on panel data and survives the gate."""
    X_base = np.asarray(X_base, dtype=_crit_np_dtype())
    X_eng = np.asarray(X_eng, dtype=_crit_np_dtype())
    y = np.asarray(y).ravel()
    if X_base.ndim == 1:
        X_base = X_base[:, None]
    if X_eng.ndim == 1:
        X_eng = X_eng[:, None]
    n = X_base.shape[0]
    if n != X_eng.shape[0] or n != y.size or n < 40 or X_eng.shape[1] == 0:
        return None
    yf = y.astype(_crit_np_dtype(), copy=False) if y.dtype.kind in ("f", "i", "u", "b") else np.zeros(n, dtype=_crit_np_dtype())
    finite = np.isfinite(X_base).all(1) & np.isfinite(X_eng).all(1) & np.isfinite(yf)
    if int(finite.sum()) < 40:
        return None
    X_base, X_eng, y = X_base[finite], X_eng[finite], y[finite]
    if groups is not None:
        groups = np.asarray(groups).ravel()
        groups = groups[finite] if groups.shape[0] == finite.shape[0] else None

    probe = _probe_splits(X_base, y, classification=classification, n_splits=n_splits, seed=seed, groups=groups)
    if probe is None:
        return None
    split_iter, y_enc, binary, n_splits = probe

    X_aug = np.concatenate([X_base, X_eng], axis=1)
    deltas = []
    # Siblings derived from the SAME raw source share an IDENTICAL X_base/y_enc/seed, so the
    # X_base-only baseline CV score is deterministic across sibling calls - cache it keyed on
    # the exact content that determines the split + fit (see ``_baseline_cv_key``).
    _bkey = _baseline_cv_key(X_base, y_enc, classification=classification, n_splits=n_splits, seed=seed, groups=groups)
    # The memo lock covers the lookup and the store only: holding it across the whole cross-validation serialised every probe, and the baseline is deterministic, so two threads that
    # miss together just compute the same list twice.
    with _FE_GATE_MEMO_LOCK:
        _bcache = _BASELINE_CV_MEMO.get(_bkey) if _bkey is not None else None
    _base_scores: list[float] = []
    try:
        _fold_i = 0
        for tr, va in split_iter:
            if classification and np.unique(y_enc[tr]).size < 2:
                continue

            _score = partial(_held_out_probe_score, tr=tr, va=va, y_enc=y_enc, classification=classification, binary=binary)

            aug_score = _score(X_aug)
            if _bcache is not None and _fold_i < len(_bcache):
                base_score = _bcache[_fold_i]
            else:
                base_score = _score(X_base)
                _base_scores.append(base_score)
            _fold_i += 1
            deltas.append(aug_score - base_score)
    except Exception as exc:  # the probe must never break a fit, unless MLFRAME_FE_PROBE_STRICT is on
        logger.warning("measure_feature_uplift: probe failed (%s); fail-open (None)", exc)
        _note_probe_failure(exc)
        return None
    if not deltas:
        return None
    if _bkey is not None and _bcache is None and _base_scores:
        with _FE_GATE_MEMO_LOCK:
            if len(_BASELINE_CV_MEMO) > _BASELINE_CV_MEMO_MAXSIZE:
                # evict-ok: memo; a miss recomputes the value
                _BASELINE_CV_MEMO.pop(next(iter(_BASELINE_CV_MEMO)))
            _BASELINE_CV_MEMO.setdefault(_bkey, _base_scores)  # a thread that missed together with this one may have stored the same list first
    return float(np.mean(deltas))


_INFER_CLS_MEMO: dict = {}


def infer_classification(y: np.ndarray) -> bool:
    """Cheap classification-vs-regression guess from y's dtype + cardinality.

    Content-memoised: y is a fit-constant asked about by several independent gates per fit, and the
    cardinality probe is a full-n ``np.unique`` sort each time (measured ~0.7s/fit at 1M rows across the
    STRICT gates). The content-signature hash is ~20x cheaper than the sort; bounded FIFO."""
    y = np.asarray(y).ravel()
    if y.dtype.kind in ("b", "O", "U", "S"):
        return True
    _key = None
    try:
        from mlframe.utils.disk_cache import hash_array_content

        _key = (y.shape, str(y.dtype), hash_array_content(y))
    except Exception as e:
        logger.warning("classification-inference memo key computation failed: %s", e)
        _key = None
    from ._y_encoding import FEW_CLASSES_MAX, _has_more_distinct_than  # a prefix already proves "many distinct": no full-n sort for a continuous target

    with _FE_GATE_MEMO_LOCK:
        if _key is not None:
            _hit = _INFER_CLS_MEMO.get(_key)
            if _hit is not None:
                return bool(_hit)
        finite = y[np.isfinite(y)] if y.dtype.kind == "f" else y
        if finite.size == 0:
            return True
        _limit = max(FEW_CLASSES_MAX, int(0.05 * finite.size)) if y.dtype.kind in ("i", "u") else max(FEW_CLASSES_MAX, int(0.02 * finite.size))
        _res = not _has_more_distinct_than(finite, _limit)
        if _key is not None:
            if len(_INFER_CLS_MEMO) > 8:
                # evict-ok: memo; a miss recomputes the value
                _INFER_CLS_MEMO.pop(next(iter(_INFER_CLS_MEMO)))
            _INFER_CLS_MEMO[_key] = bool(_res)
    return bool(_res)


def class_mi_fe_applicable(y: np.ndarray) -> bool:
    """True iff the MI-floor FE operators (pairwise-modular, integer-lattice, row-argmax, conditional-gate) can score a candidate against y.

    These detectors gate every candidate on plug-in class-MI (``_mi_classif_batch``). A 1D CLASSIFICATION y feeds the kernel directly as raw
    discrete labels. A CONTINUOUS 1D y is now ALSO eligible: the caller quantile-bins it once via ``bin_y_for_class_mi`` into a proper discrete
    variable before scoring, so the kernel sees a meaningful low-cardinality target (the prior int64-cast collapsed a continuous y to ~n bogus
    classes -> inflated-garbage MI, ballooned cost, even a segfault / the conditional-gate tau-sweep HANG). Only a 2D y (multilabel / multi-target
    regression) stays skipped: quantile-binning a label MATRIX is out of scope, and the kernel cannot consume it (silently returns 0 -> dead
    signal). Applicable iff y is 1D (classification OR continuous); the operator handles the binning internally for the continuous case."""
    arr = np.asarray(y)
    if arr.ndim > 1 and arr.shape[-1] > 1:
        return False
    return arr.ndim <= 1


_BIN_Y_MEMO = ContentMemo(max_entries=4)


def bin_y_for_class_mi(y: np.ndarray, nbins: int = 10) -> np.ndarray:
    """Return int64 class labels for the MI-floor FE operators' ``_mi_classif_batch`` relevance path, given a 1D y.

    CLASSIFICATION / already-discrete y (``infer_classification`` true) passes through as ``np.asarray(y).astype(np.int64)`` - BIT-IDENTICAL to
    the prior per-operator cast, so the discrete path does not move. A CONTINUOUS 1D y is quantile-binned into ``nbins`` bins (``pd.qcut``,
    ``duplicates='drop'``) so the kernel sees a meaningful discrete target instead of ~n collapsed int64 classes; this is mlframe's standard
    continuous-y relevance binning (mirrors the MRMR core ``pd.qcut(..., q=nbins, labels=False, duplicates='drop')`` in ``_fit_impl_core``).
    Binned ONCE per fit by the caller and reused across the whole candidate scan (the operators take the returned labels unchanged). On a qcut
    failure (heavy ties / NaN) it falls back to the int64 cast so the fit still runs (signal may degrade, never crashes). ``nbins`` should be the
    MRMR instance's ``quantization_nbins`` so the operator binning matches the core's relevance binning."""
    arr = np.asarray(y).ravel()
    if arr.dtype.kind == "f" and arr.size >= 200_000:
        # The same fit-constant target is binned by several stages with a fresh copy each time: memoise on its content.
        return _BIN_Y_MEMO.get_or_compute(f"bin_y:{int(nbins)}", arr, lambda a: _bin_y_for_class_mi_uncached(a, nbins))
    return _bin_y_for_class_mi_uncached(arr, nbins)


def _bin_y_for_class_mi_uncached(y: np.ndarray, nbins: int) -> np.ndarray:
    """The binning itself, without the memo (see :func:`bin_y_for_class_mi`)."""
    import pandas as pd

    arr = np.asarray(y).ravel()
    if infer_classification(arr):
        if arr.dtype.kind in ("O", "U", "S"):
            # Non-numeric class labels (string/object dtype, e.g. 'A'..'E') cannot be cast to int64
            # directly - numpy tries to parse each label as a decimal integer literal and raises
            # ``ValueError: invalid literal for int() with base 10``. Factorize to dense 0..k-1 integer
            # codes instead. Numeric/bool classification labels keep the direct cast unchanged.
            return np.asarray(np.unique(arr, return_inverse=True)[1]).astype(np.int64)
        if arr.dtype.kind == "f" and not bool(np.all(np.isfinite(arr) & (arr == np.floor(np.where(np.isfinite(arr), arr, 0.0))))):
            # fractional or NaN labels: the integer cast would merge distinct classes (0.2 and 0.7 both to 0) or turn NaN into the int64 minimum
            return np.asarray(np.unique(arr, return_inverse=True)[1]).astype(np.int64).ravel()
        return arr.astype(np.int64)
    try:
        binned = np.asarray(pd.qcut(arr, q=int(nbins), labels=False, duplicates="drop"), dtype=_crit_np_dtype())
        nan_rows = np.isnan(binned)
        if nan_rows.any():
            # a NaN target row has no quantile bin: it gets its own class after the last bin instead of the int64 minimum
            binned = np.where(nan_rows, (np.nanmax(binned) + 1.0) if not nan_rows.all() else 0.0, binned)
        return binned.astype(np.int64)
    except Exception as exc:  # pragma: no cover - degenerate continuous y (heavy ties / NaN)
        logger.debug("bin_y_for_class_mi: qcut failed (%s); falling back to int64 cast", exc)
        return arr.astype(np.int64)


def keep_engineered_over_source(
    src_vals: np.ndarray,
    eng_mat: np.ndarray,
    y: np.ndarray,
    *,
    threshold: float = _FE_UPLIFT_MIN,
    max_probe_n: int = 5000,
    seed: int = 0,
) -> bool:
    """True if the engineered column SET ``eng_mat`` adds held-out downstream
    uplift over its raw source column(s) ``src_vals`` - i.e. worth keeping
    rather than evicting the raw signal. Subsamples to ``max_probe_n`` rows.
    Fail-open (True) on degenerate input so the gate never silently drops
    everything."""
    src_vals = np.asarray(src_vals, dtype=_crit_np_dtype())
    eng_mat = np.asarray(eng_mat, dtype=_crit_np_dtype())
    if src_vals.ndim == 1:
        src_vals = src_vals[:, None]
    if eng_mat.ndim == 1:
        eng_mat = eng_mat[:, None]
    y = np.asarray(y).ravel()
    n = src_vals.shape[0]
    if n != eng_mat.shape[0] or n != y.size or eng_mat.shape[1] == 0:
        return True
    # Missingness-aware fail-closed: if the raw source carries non-trivial missingness, the signal often LIVES in the NaN pattern (MNAR). The held-out probe drops NaN rows and cannot assess that, so a Fourier/Hermite/chirp of such a column must NOT be allowed to out-rank the raw column or its is_missing__/missingness_* FE - drop it. (Those missingness FE columns are exempt: their source name is not a raw column, so the caller never routes them here.)
    if float(np.mean(~np.isfinite(np.asarray(src_vals, dtype=_crit_np_dtype())))) > 0.02:
        return False
    if n > max_probe_n:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, max_probe_n, replace=False)
        src_vals, eng_mat, y = src_vals[idx], eng_mat[idx], y[idx]
    uplift = measure_feature_uplift(src_vals, eng_mat, y, classification=infer_classification(y))
    # Fail-open: a probe that COULD NOT measure uplift (None) must KEEP the column
    # (the docstring contract) - never silently evict on an unmeasurable probe.
    return True if uplift is None else uplift >= threshold
