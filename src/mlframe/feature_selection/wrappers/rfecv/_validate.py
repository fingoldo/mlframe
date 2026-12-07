"""Input-validation + sanitisation chain for ``RFECV.fit``.

Carved out of ``_rfecv_fit``'s pre-while setup. Runs four operations
in order on ``X`` and emits the post-fix shapes:

1. WARN on ``p >= 5000`` features with no ``max_nfeatures`` cap.
2. WARN on ``max_runtime_mins < 1 second`` (units confusion).
3. WARN on ``cv >= n_samples`` (effective LeaveOneOut on small data).
4. Drop zero-variance / all-null columns BEFORE recording
   ``feature_names_in_`` so a constant column can't land in
   ``support_`` and trip transform-time column-set drift.
5. Drop exact-duplicate columns (numeric + categorical) so RFECV's
   voting doesn't split a duplicated feature's importance across copies.
5b. Drop near-exact correlation duplicates (|Spearman| >= near_dup_corr_threshold):
   a monotone scaled/shifted replica the bit-exact hash misses (drop_near_dup_corr).
6. Drop ID-like sequence columns: near-unique + affine-spaced row-id /
   index / counter columns carry zero generalisable signal but a tree
   estimator memorises them via split-frequency bias (drop_id_like_sequences).
7. Honour ``must_exclude``: drop named columns at fit entry so they
   never enter the optimiser's universe.
7. Optional leakage scan: Pearson |corr(X, y)| >= leakage_corr_threshold
   trips one of {warn, raise, exclude} per ``leakage_action``.

Re-imported at the parent's module bottom so historical
``from ._fit import _sanitize_X_inputs`` keeps resolving
transparently.
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger("mlframe.feature_selection.wrappers.rfecv")


def _plausibly_id_like_numeric(ser: pd.Series) -> bool:
    """True for integer dtypes and for float columns whose finite values are all whole numbers; a genuinely continuous float is high-cardinality by nature, not an ID."""
    from pandas.api.types import is_float_dtype, is_integer_dtype

    if is_integer_dtype(ser):
        return True
    if not is_float_dtype(ser):
        return False
    vals = ser.dropna().to_numpy(dtype=float)
    vals = vals[np.isfinite(vals)]
    return vals.size > 0 and bool(np.all(vals == np.round(vals)))


def _id_like_verdict(ser: pd.Series, n_rows: int):
    """Returns ``(kind, nunique, n_valid)`` when an ID-like numeric column deserves a warning, else ``None``.

    ``kind`` is 'monotonic' (row-index / autoincrement, unique fraction > 0.5), 'hash-like' (value range > 100*n, unique fraction > 0.5) or
    'high-cardinality' (any other integer-valued column, which must clear the stricter 0.9 unique fraction because a count-like measure with
    many distinct values is legitimately ordinal).
    """
    vals = ser.dropna().to_numpy(dtype=float)
    n_valid = int(vals.size)
    if n_valid == 0:
        return None
    nu = int(np.unique(vals).size)
    frac = nu / n_valid
    if frac <= 0.5:
        return None
    d = np.diff(vals)
    if d.size and (bool(np.all(d > 0)) or bool(np.all(d < 0))):
        return "monotonic", nu, n_valid
    if float(vals.max() - vals.min()) > 100.0 * n_rows:
        return "hash-like", nu, n_valid
    if frac > 0.9:
        return "high-cardinality", nu, n_valid
    return None


def _id_like_description(ser: pd.Series, verdict) -> str:
    """One-line description of an ``_id_like_verdict`` result for the warning: kind, dtype, distinct count, valid rows and unique fraction."""
    kind, nunique, n_valid = verdict
    return f"{kind}; dtype={ser.dtype}; nunique={nunique}; n={n_valid}; unique_frac={nunique / n_valid:.3f}"


def _warn_fit_preconditions(self, X):
    """Warn on fit preconditions that leave the search unbounded or degenerate: p >> n without a cap, sub-second runtime, cv >= n_samples."""
    # p >> n with no max_nfeatures cap - MBH search space is O(p) and each iter is a CV fit, so runtime is unbounded.
    # W9: unconditional (was gated on verbose, default 0, so this never fired under default settings) -
    # a one-time O(1) per-fit diagnostic, not per-iteration noise, matching the unconditional leakage-scan
    # warning a few paragraphs below in this same file.
    if X.shape[1] >= 5000 and self.max_nfeatures is None:
        logger.warning(
            "RFECV: p=%d features with no max_nfeatures cap. The "
            "MBH search space is O(p) and each iter is a CV fit; runtime "
            "is unbounded. Set max_nfeatures=300 (or use "
            "stability_selection=True / importance_getter='knockoff' "
            "for sub-second selection on this scale).",
            X.shape[1],
        )

    # max_runtime_mins below 1 second is almost certainly a units-confusion mistake.
    if self.max_runtime_mins is not None:
        if self.max_runtime_mins < 0:
            raise ValueError(f"max_runtime_mins must be >= 0; got {self.max_runtime_mins}")
        if 0 < self.max_runtime_mins < (1.0 / 60.0):  # W9: unconditional, see rationale above
            logger.warning(
                "RFECV: max_runtime_mins=%.4f is < 1 second. Did you mean "
                "to pass seconds instead of minutes? RFECV will likely "
                "exit after iter 1 with an under-fit selection.",
                self.max_runtime_mins,
            )

    # cv >= n_samples (LeaveOneOut on small data) gives 1-sample test folds where most metrics are undefined.
    if isinstance(self.cv, int) and self.cv >= X.shape[0]:  # W9: unconditional, see rationale above
        logger.warning(
            "RFECV: cv=%d >= n_samples=%d (effectively LeaveOneOut). "
            "Per-fold test set has 1 sample; ROC AUC and many other "
            "metrics are undefined and will produce NaN scores. Use "
            "cv <= n_samples / 5 for stable scoring.",
            self.cv, X.shape[0],
        )


def _drop_exact_duplicate_columns(self, X, _group_protected):
    """Drop columns bit-identical to an earlier kept column, skipping columns in a user feature group."""
    if isinstance(X, pd.DataFrame) and X.shape[1] > 1:
        try:
            from pandas.util import hash_array as _hash_array

            _hashes: dict[tuple, str] = {}
            _to_drop = []
            for _col in X.columns:
                if _col in _group_protected:
                    continue
                _ser = X[_col]
                _dtype = _ser.dtype
                if pd.api.types.is_numeric_dtype(_dtype) or pd.api.types.is_bool_dtype(_dtype):
                    _arr = _ser.to_numpy()
                    _kind = "num"
                elif isinstance(_dtype, pd.CategoricalDtype) or _dtype == object or pd.api.types.is_string_dtype(_dtype):  # noqa: E721 - pandas dtype `== object` comparison is intended
                    # Hash the VALUES (not factorize codes): a relabeled categorical, or a numeric column equal to another column's codes, is a different feature.
                    _arr = pd.util.hash_pandas_object(_ser, index=False).to_numpy()
                    _kind = "obj"
                else:
                    continue
                # Fixed-size digest key: bytes(hash_array) was an n x 8-byte copy per kept column (p x n x 8 total).
                _key = (_kind, len(_arr), hashlib.blake2b(np.ascontiguousarray(_hash_array(_arr)).data, digest_size=16).digest())
                _kept = _hashes.get(_key)
                if _kept is not None and X[_kept].equals(_ser):
                    _to_drop.append(_col)
                elif _kept is None:
                    _hashes[_key] = _col
            if _to_drop:
                if getattr(self, "verbose", 0):
                    logger.info(
                        "RFECV: dropping %d duplicate column(s) (exact-equal "
                        "to another column already kept) before fit: %s. "
                        "Pass them via ``feature_groups`` if you want "
                        "all-or-nothing group decisions.",
                        len(_to_drop), _to_drop,
                    )
                X = X.drop(columns=_to_drop)
        except (TypeError, ValueError):
            # Non-hashable dtype - skip dedup.
            pass
    return X


def _sanitize_X_inputs(self, X, y):
    """Apply validation warnings + the four destructive sanitise passes.

    Returns the (possibly modified) ``X``. ``y`` is not modified;
    the leakage scan is read-only. Comments preserved verbatim from
    the prior in-line shape so the bug-class context stays attached
    to each step.
    """
    _warn_fit_preconditions(self, X)

    # must_exclude runs FIRST: an excluded column must not take part in the dedup passes (a kept column that duplicates an excluded one would be dropped
    # as the "copy" and vanish with it), and a name auto-dropped as constant/duplicate is still a valid must_exclude name, not a typo.
    X = _drop_must_exclude_columns(self, X)

    # Drop zero-variance / all-null columns BEFORE recording ``feature_names_in_``. Otherwise a constant column can land in support_ and
    # downstream pipeline steps that silently drop it (e.g. SimpleImputer with keep_empty_features=False) cause transform-time column-set
    # drift. Vectorised across ALL dtypes via DataFrame.nunique() so constant categorical / string / bool columns are also caught.
    # E6: also treat numeric columns with variance < 1e-12 as zero-variance (e.g. constant floats with numerical
    # noise around the same value, or near-constant categorical encodings). Pre-fix used strict nunique<=1 only and missed these.
    X = _drop_degenerate_columns(self, X)

    # Drop exact-duplicate columns (numeric AND categorical). Without this, RFECV's voting splits the importance of a duplicated feature across all copies,
    # biasing selection toward isolated noise features whose FI isn't diluted. ``pandas.util.hash_array`` is dtype-agnostic and treats NaN as a single sentinel,
    # so a real ``-1.234e308`` value no longer collides with NaN the way the prior ``np.nan_to_num(...).tobytes()`` path did; categorical columns are factorised
    # to integer codes before hashing so two semantically-identical category sequences with different ordered category dictionaries still dedup.
    # Columns the user declared in ``feature_groups`` are EXEMPT from every dedup pass: the group exists precisely to keep a set of
    # (often collinear / near-identical) columns together for the all-or-nothing decision, so silently dropping its members would
    # both break that contract and make the finalize-time group expansion see only the surviving member. The docstrings below promise
    # "pass them via feature_groups" - this is where that promise is honoured.
    _group_protected: set = set()
    _fg = getattr(self, "feature_groups", None)
    if _fg:
        for _members in _fg.values():
            _group_protected.update(_members)
    # 32-F9: pinned columns are exempt from the dup / near-dup / ID-like drops too (same contract as the E1 leakage fix).
    _group_protected.update(getattr(self, "must_include", None) or [])

    X = _drop_exact_duplicate_columns(self, X, _group_protected)

    # Drop near-exact correlation duplicates: a column that is a (near-)monotone copy of one already kept - a scaled / shifted / tiny-noise-perturbed replica
    # (``100*x``, ``x + 1e-3*eps``). The exact-dup hash above misses these because the values differ bit-for-bit; yet RFECV's voting still splits the replica's
    # importance across the copies, biasing selection toward isolated noise and admitting the redundant copy into ``support_``. We use SPEARMAN (rank) correlation
    # so any monotone rescale is caught regardless of slope/offset, keep the FIRST column of each near-duplicate pair (column order), and drop the rest. The guard
    # is NARROW BY CONSTRUCTION: the 0.999 default fires only on a NEAR-PERFECT monotone replica - a legitimately-distinct correlated pair (corr ~0.7, even ~0.95
    # collinear-cluster mates) sits far below it and BOTH members survive, so it cannot drop a weak recoverable signal. Reducing a genuine high-VIF cluster to a
    # representative remains the redundancy-aware CorrelatedFeaturesSelector wrapper's job (cluster_reduce=True); this is only the exact/near-exact replica case. Default on;
    # opt out via drop_near_dup_corr=False.
    X = _drop_near_duplicate_columns(self, X, _group_protected)

    # Drop ID-like sequence columns: a near-unique column whose sorted distinct values are (near-)perfectly affine-spaced is an enumerated row-id / index /
    # counter (or affine of one). It carries ZERO generalisable signal - the values ARE the sample order - yet a tree estimator memorises it via split-frequency
    # bias and admits it into support_, where it cannot generalise. Dropping it is as safe as dropping a constant. The guard is NARROW BY CONSTRUCTION: it requires
    # both near-uniqueness AND a near-zero spacing coefficient-of-variation, so a continuous real signal (a Normal column has sorted-gap CV ~O(1)) and a hash-style
    # random id (irregular gaps) are NEVER caught - it cannot drop a weak recoverable signal (which is either low-cardinality-binnable or continuous, both with
    # high spacing CV). Default on; opt out via drop_id_like_sequences=False.
    if getattr(self, "drop_id_like_sequences", True) and isinstance(X, pd.DataFrame) and X.shape[1] > 0:
        _n = X.shape[0]
        _ratio_thr = float(getattr(self, "id_like_ratio_threshold", 0.999))
        _cv_thr = float(getattr(self, "id_like_spacing_cv", 1e-3))
        X = _screen_id_like_columns(self, _n, X, _group_protected, _ratio_thr, _cv_thr)

    # E5: warn on high-cardinality integer / int-encoded
    # columns that look like hashes / IDs. They pass Pearson leak (low corr),
    # but tree FI inflates them via split-frequency bias. Knockoffs assume
    # Gaussian and become meaningless. Integer dtype (or integer-valued float), n_rows >= 50, and unique fraction > 0.5 for monotonic / large-range
    # (hash-like) columns or > 0.9 for other integer columns; see _id_like_verdict.
    _warn_suspicious_high_cardinality(X)

    # Target-leakage early warning: Pearson correlation between each numeric feature and y.
    # Common leak shapes: ID columns that encode the target, post-hoc enrichments, target-encoded categoricals computed on the full set.
    _suspicious: list = []
    X = _screen_target_leakage(self, X, y, _suspicious)

    return X


def _drop_degenerate_columns(self, X):
    """Drop all-null and constant columns."""
    if isinstance(X, pd.DataFrame) and X.shape[1] > 0:
        try:
            nunique = X.nunique(dropna=True)
            degenerate = nunique[nunique <= 1].index.tolist()
            # Add near-zero-variance numeric columns.
            from pandas.api.types import is_numeric_dtype as _is_num
            for _c in X.columns:
                if _c in degenerate:
                    continue
                if _is_num(X[_c]):
                    try:
                        _v = float(np.nanvar(X[_c].to_numpy(dtype=float, na_value=np.nan)))
                    except (TypeError, ValueError):
                        continue
                    # A variance that overflowed to inf is not near-zero; plain ``*`` (not ``**``) so an overflowing mean gives inf instead of OverflowError.
                    _m = float(np.nanmean(X[_c].to_numpy(dtype=float, na_value=np.nan)))
                    if np.isfinite(_v) and _v <= 1e-18 * _m * _m:
                        degenerate.append(_c)
        except TypeError:
            # Fallback for exotic dtypes that nunique() can't hash.
            degenerate = []
            for col in X.columns:
                series = X[col]
                if series.isna().all():
                    degenerate.append(col)
                else:
                    try:
                        if series.nunique(dropna=True) <= 1:
                            degenerate.append(col)
                    except TypeError:
                        continue
        # 32-F9: a pinned (must_include) column is never dropped here; _resolve_must_include would otherwise blame the user's list.
        _pinned = set(getattr(self, "must_include", None) or [])
        if _pinned:
            degenerate = [_c for _c in degenerate if _c not in _pinned]
        if degenerate:
            if getattr(self, "verbose", 0):
                logger.info(
                    "RFECV: dropping %d zero-variance / all-null column(s) "
                    "before fit so they cannot leak into ``support_`` or "
                    "trip a transform-time column-set drift later: %s",
                    len(degenerate), degenerate,
                )
            X = X.drop(columns=degenerate)
    return X


def _drop_near_duplicate_columns(self, X, _group_protected):
    """Drop columns that are near-duplicates of another by correlation."""
    if getattr(self, "drop_near_dup_corr", True) and isinstance(X, pd.DataFrame) and X.shape[1] > 1 and X.shape[0] >= 50:
        _thr = float(getattr(self, "near_dup_corr_threshold", 0.999))
        from pandas.api.types import is_numeric_dtype as _is_num_dup

        _num_cols = [c for c in X.columns if _is_num_dup(X[c]) and c not in _group_protected]
        if len(_num_cols) > 1:
            try:
                _rc = X[_num_cols].corr(method="spearman").abs().to_numpy()
            except (TypeError, ValueError):
                _rc = None
            if _rc is not None and _rc.shape[0] == len(_num_cols):
                # NaN masks per column: a column whose missingness pattern differs from an earlier-kept column is NOT a pure monotone
                # replica - it carries a real value where the other is missing (or vice versa), a genuine semantic distinction.
                # Spearman pairwise-drops the differing rows and can round to >= the threshold over the shared tail, so without this
                # guard a column differing only by a single NaN-vs-real entry gets falsely deduplicated against the other.
                _nan_masks = [X[_c].isna().to_numpy() for _c in _num_cols]
                _dup_drop: list = []
                _kept_idx: list = []
                for _i in range(len(_num_cols)):
                    _is_dup = False
                    for _j in _kept_idx:
                        _v = _rc[_i, _j]
                        if _v >= _thr and np.array_equal(_nan_masks[_i], _nan_masks[_j]):
                            _is_dup = True
                            break
                    if _is_dup:
                        _dup_drop.append(_num_cols[_i])
                    else:
                        _kept_idx.append(_i)
                if _dup_drop:
                    if getattr(self, "verbose", 0):
                        logger.info(
                            "RFECV: dropping %d near-duplicate column(s) (|Spearman| >= %s to an earlier-kept column -- a monotone scaled/shifted replica) "
                            "before fit so RFECV's voting does not split the replica's importance and admit the redundant copy into ``support_``: %s. "
                            "Set drop_near_dup_corr=False to keep them, or feature_groups=... for all-or-nothing group decisions.",
                            len(_dup_drop), _thr, _dup_drop,
                        )
                    X = X.drop(columns=_dup_drop)
    return X


def _screen_id_like_columns(self, _n, X, _group_protected, _ratio_thr, _cv_thr):
    """Drop ID-like columns."""
    if _n >= 50:
        from pandas.api.types import is_numeric_dtype as _is_num_id
        _id_like: list = []
        for _c in X.columns:
            if _c in _group_protected or not _is_num_id(X[_c]):
                continue
            _ser = X[_c]
            try:
                _nu = int(_ser.nunique(dropna=True))
            except (TypeError, ValueError):
                continue
            if _nu < _ratio_thr * _n:
                continue
            try:
                _vsort = np.sort(_ser.dropna().to_numpy(dtype=float))
            except (TypeError, ValueError):
                continue
            _vsort = _vsort[np.isfinite(_vsort)]
            if _vsort.size < 50:
                continue
            _d = np.diff(_vsort)
            _d = _d[_d > 0]
            if _d.size < max(10, 0.5 * _vsort.size):
                continue
            _md = float(_d.mean())
            if _md <= 0:
                continue
            if float(_d.std()) / _md <= _cv_thr:
                _id_like.append(_c)
        if _id_like:
            if getattr(self, "verbose", 0):
                logger.info(
                    "RFECV: dropping %d ID-like sequence column(s) (near-unique + affine-spaced row-id / index / counter) "
                    "before fit so they cannot leak into ``support_`` via tree split-frequency bias: %s. "
                    "Set drop_id_like_sequences=False to keep them.",
                    len(_id_like), _id_like,
                )
            X = X.drop(columns=_id_like)
    return X


def _drop_must_exclude_columns(self, X):
    """Drop the must_exclude columns at fit entry."""
    if self.must_exclude and isinstance(X, pd.DataFrame):
        _drop = [c for c in self.must_exclude if c in X.columns]
        if _drop:
            if getattr(self, "verbose", 0):
                logger.info(
                    "RFECV: must_exclude drops %d column(s) at fit entry: %s",
                    len(_drop), _drop,
                )
            X = X.drop(columns=_drop)
        # E15: must_exclude names that don't appear in X
        # are usually typos. Raise OR warn loudly so the user can fix; default
        # is to raise when ``must_exclude_strict=True`` (NEW, default True).
        _missing = [c for c in self.must_exclude if c not in (list(X.columns) + _drop)]
        if _missing:
            if getattr(self, "must_exclude_strict", True):
                raise ValueError(
                    f"RFECV: must_exclude contains {len(_missing)} name(s) not in X: " f"{_missing[:20]}. Set must_exclude_strict=False to silently ignore."
                )
            else:
                logger.warning(
                    "RFECV: must_exclude has %d name(s) not in X (silently ignored): %s",
                    len(_missing), _missing[:20],
                )
    return X


def _warn_suspicious_high_cardinality(X):
    """Warn about suspicious high-cardinality integer columns."""
    if isinstance(X, pd.DataFrame) and X.shape[0] >= 50:  # W9: unconditional, see rationale above
        from pandas.api.types import is_numeric_dtype as _is_num
        _suspicious_hicard: list = []
        _n = X.shape[0]
        for _c in X.columns:
            if not _is_num(X[_c]) or not _plausibly_id_like_numeric(X[_c]):
                continue
            try:
                _verdict = _id_like_verdict(X[_c], _n)
            except (TypeError, ValueError):
                continue
            if _verdict is not None:
                _suspicious_hicard.append((_c, _id_like_description(X[_c], _verdict)))
            if len(_suspicious_hicard) >= 10:
                break
        if _suspicious_hicard:
            logger.warning(
                "RFECV: %d numeric column(s) have cardinality > 0.5*n (looks "
                "like ID / hash / unencoded high-card categorical; 'monotonic' = row-index / autoincrement in row order): %s. Tree "
                "FI will inflate them; knockoffs assume Gaussian and will "
                "fail on these. Consider must_exclude or target-encoding.",
                len(_suspicious_hicard), _suspicious_hicard[:10],
            )


_UNSCANNABLE = object()


def _leak_corr_or_none(col, y_arr):
    """Pearson correlation of one column with ``y_arr`` over their finite rows; None when too few rows or a constant column, ``_UNSCANNABLE`` when the column cannot become float."""
    try:
        x_arr = col.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError):  # best-effort: a non-numeric column is reported as unscannable, not scored
        return _UNSCANNABLE
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.sum() < 10 or float(np.nanstd(x_arr[mask])) < 1e-12:
        return None
    return float(np.corrcoef(x_arr[mask], y_arr[mask])[0, 1])


def _screen_target_leakage(self, X, y, _suspicious):
    """Drop columns whose correlation with the target suggests leakage."""
    if self.leakage_corr_threshold is not None and isinstance(X, pd.DataFrame) and X.shape[0] >= 30:
        try:
            _y_arr = np.asarray(y, dtype=float).ravel()
            if _y_arr.size == X.shape[0] and not np.all(np.isnan(_y_arr)):
                _y_std = float(np.nanstd(_y_arr))
                if _y_std > 1e-12:
                    # Use is_numeric_dtype so pandas nullable extension dtypes (Int8/.../Float64) and boolean dtypes also enter the
                    # leakage scan; select_dtypes(include="number") silently skips them.
                    from pandas.api.types import is_numeric_dtype, is_bool_dtype

                    _numeric_cols = [c for c in X.columns if is_numeric_dtype(X[c]) or is_bool_dtype(X[c])]
                    _unscanned = []
                    for _c in _numeric_cols:
                        _corr = _leak_corr_or_none(X[_c], _y_arr)
                        if _corr is _UNSCANNABLE:
                            _unscanned.append(_c)
                        elif _corr is not None and abs(_corr) >= float(self.leakage_corr_threshold):
                            _suspicious.append((_c, round(_corr, 4)))
                    if _unscanned:
                        logger.warning("RFECV leakage screen: %d numeric column(s) could not be converted to float and were not scanned: %s", len(_unscanned), _unscanned[:10])
                    # The outer try/except catches only TypeError/ValueError raised by the corr computation, NOT our intentional 'raise'
                    # action - so we collect findings here and raise OUTSIDE the try.
        except (TypeError, ValueError):
            pass
        if _suspicious:
            _msg = (
                f"RFECV: {len(_suspicious)} feature(s) have "
                f"|Pearson(X, y)| >= {self.leakage_corr_threshold}, "
                f"likely target leakage. Inspect: {_suspicious[:20]}. "
                f"To suppress, set leakage_corr_threshold=None or "
                f"list these in must_exclude."
            )
            _action = getattr(self, "leakage_action", "warn")
            # E1: must_include OVERRIDES leakage exclusion / raise. The pre-fix path dropped a pinned feature
            # without warning, then _resolve_must_include raised a misleading "must_include contains entries not in X". The user
            # explicitly asked for these columns; if they leak, surface via warning but keep the column in.
            _must_include_set = set(self.must_include or [])
            _pinned_leaky = [(c, corr) for c, corr in _suspicious if c in _must_include_set]
            _non_pinned_leaky_cols = [c for c, _ in _suspicious if c not in _must_include_set and c in X.columns]
            if _pinned_leaky:
                logger.warning(
                    "RFECV: must_include pins %d leaky column(s) %s (|corr| >= %s); "
                    "they remain in the fit. Remove from must_include if unintended.",
                    len(_pinned_leaky), _pinned_leaky[:20], self.leakage_corr_threshold,
                )
            if _action == "raise":
                if _non_pinned_leaky_cols:
                    raise ValueError(_msg + " (leakage_action='raise')")
                # Else: all offenders are pinned; downgrade to warn (handled above) and proceed.
            elif _action == "exclude":
                if _non_pinned_leaky_cols:
                    logger.warning("%s (leakage_action='exclude' - dropping these columns)", _msg)
                    X = X.drop(columns=_non_pinned_leaky_cols)
            else:
                logger.warning(_msg)
    return X
