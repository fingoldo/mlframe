"""MRMR fit-time artifact retention + export for cross-selector reuse.

Carved out of ``_mrmr_fit_impl.py`` per the >1k-LOC sibling-module rule. The
in-fit screen builds three reusable intermediates that subsequent selectors
typically recompute from scratch:

* per-column bin assignments (the integer-binned matrix produced by
  ``categorize_dataset``);
* per-column bin counts;
* per-feature direct MI(X_j, y), populated as the screen evaluates candidates
  and surfaced as Symmetric Uncertainty via the marginal entropies.

A common pipeline pattern is ``MRMR(n_features_to_keep=K).fit(X, y)`` ->
``ShapProxiedFS(precomputed=...).fit(X_narrowed, y)``: the second selector
benefits from MRMR's relevance ranking (skip / replace its own univariate
F-statistic pre-screen) and could in principle reuse the bins for any MI-based
filter that doesn't natively re-quantise. The retention is opt-in via
``MRMR(retain_artifacts=True)`` so the legacy memory-footprint path is
byte-identical when the flag is False.

The export schema is documented in ``_ARTIFACT_SCHEMA``.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from mlframe.utils.log_throttle import log_throttle
from mlframe.feature_selection.filters._lazy_host_codes import size_of

logger = logging.getLogger(__name__)


def _assert_nonneg_codes(codes: np.ndarray, what: str) -> None:
    """Fail loudly at the source if a binned-code column carries a negative value before ``np.bincount``.

    The upstream NaN-shift in ``categorize_dataset`` guarantees non-negative codes; a negative one means that shift regressed.
    Without this guard ``np.bincount`` raises an opaque ``ValueError: 'list' argument must have no negative elements`` /
    ``negative dimensions are not allowed`` that gives no hint of the real cause.
    """
    if codes.size and codes.min() < 0:
        raise ValueError(
            f"compute_mrmr_artifacts: {what} contains negative bin code(s) (min={int(codes.min())}); "
            "the NaN +1 shift in categorize_dataset must keep all codes >= 0 before bincount. This indicates an upstream binning regression."
        )


# Schema: the dict returned by ``MRMR.export_artifacts`` and consumed by
# ``ShapProxiedFS(precomputed=...)``. Keys are stable string identifiers;
# consumers MUST tolerate missing optional keys (forward compat).
_ARTIFACT_SCHEMA = {
    # REQUIRED keys
    "feature_names": "list[str], length=n_features_in_, ordered to match X_train.columns at MRMR.fit() time",
    "su_to_target": "np.ndarray, shape=(n_features_in_,), dtype=double. Symmetric Uncertainty SU(X_j, y) in [0, 1]. NaN where SU could not be computed (e.g. constant column).",
    "mi_to_target": "np.ndarray, shape=(n_features_in_,), dtype=double. Direct MI(X_j, y) in nats. NaN where MI was not cached during the screen (e.g. cardinality-bias-rejected features).",
    "mrmr_kept_indices": "list[int], positional indices into feature_names of the MRMR-selected subset (== self.support_.tolist() for the raw columns; engineered features are not included).",
    # OPTIONAL keys
    "bins": "dict[str, np.ndarray] | None, mapping feature_name -> per-row binned values (dtype quantization_dtype). Present when retain_bins=True (default), absent or None otherwise.",
    "nbins_per_feature": "dict[str, int] | None, mapping feature_name -> bin count. Present together with 'bins'.",
    "n_samples_at_fit": "int, the row count at which the artifacts were computed (consumers should warn / discard on shape mismatch).",
    "schema_version": "int, currently 1. Bumped if a future change breaks back-compat for consumers.",
    "target_index_used": "int, the data-space column index of the target the SU / MI vectors were computed against. A multi-target fit uses the first target only.",
}

# Current schema revision. Consumers in different mlframe versions may inspect
# this to fall back gracefully if the producer is older.
ARTIFACT_SCHEMA_VERSION = 1


def _fill_marginals_and_su(
    *,
    feature_names_in: Any,
    name_to_data_col: dict,
    data: np.ndarray,
    nbins: np.ndarray,
    cached_MIs: dict,
    hist_by_col: dict,
    h_y: float,
    mi_to_target: np.ndarray,
    su_to_target: np.ndarray,
    retain_bins: bool,
    bins_dict: dict | None,
    nbins_dict: dict | None,
    dtype: Any,
) -> None:
    """Fill ``mi_to_target`` and ``su_to_target`` in place, and the export dicts when ``retain_bins`` is set.

    Carved out of ``compute_mrmr_artifacts`` to keep it under its length ceiling. Every value written here is the one the inline loop
    wrote: the histogram counts come from the batched pass where it covered the column and from a per-column ``np.bincount`` otherwise,
    and the entropy reduction stays in float so no reported number shifts in its last bits.

    Args:
        feature_names_in: the fit-time feature names, in their original column order.
        name_to_data_col: feature name to its column index in the binned ``data`` matrix; a missing name is skipped.
        data: the binned design matrix every column is read from.
        nbins: per-column bin count, indexed by data column.
        cached_MIs: the screen's MI cache, keyed by ``(col_idx,)``.
        hist_by_col: per-column bin counts from the batched pass, keyed by data column.
        h_y: the target's marginal entropy, in nats.
        mi_to_target: output array, filled by original feature index.
        su_to_target: output array, filled by original feature index.
        retain_bins: whether the exported bins are being collected.
        bins_dict: output mapping of feature name to its exported bin codes, or None when not retaining.
        nbins_dict: output mapping of feature name to its bin count, or None when not retaining.
        dtype: the dtype the exported bin codes are cast to.
    """
    for orig_idx, name in enumerate(feature_names_in):
        data_col = name_to_data_col.get(name)
        if data_col is None:
            # Column dropped or renamed by categorize_dataset (rare; the
            # original-frame name should be preserved for raw columns).
            continue

        # Direct MI from the cached screen output: keyed by (col_idx,) tuple.
        mi = cached_MIs.get((data_col,))
        if mi is None:
            # The cardinality-bias pre-screen at _screen_predictors.py:375 can
            # reject a column before computing MI; we leave NaN so consumers
            # know the value is missing rather than zero.
            mi_val = np.nan
        else:
            mi_val = float(mi)
        mi_to_target[orig_idx] = mi_val

        # Marginal H(X_j) from the binned column.
        x_nb = int(nbins[data_col])
        _row = hist_by_col.get(int(data_col))
        if _row is None:  # the batched pass skipped this column; fall back to the per-column histogram
            x_bins = data[:, data_col]
            _assert_nonneg_codes(x_bins, f"feature column {name!r} x_bins")
            x_counts = np.bincount(x_bins, minlength=x_nb).astype(np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
        else:
            x_counts = np.asarray(_row[:x_nb] if x_nb <= _row.shape[0] else np.pad(_row, (0, x_nb - _row.shape[0])), dtype=np.float64)  # Intentional float64: count statistic for the MI artifact
        x_total = float(x_counts.sum())
        if x_total > 0:
            x_p = x_counts / x_total
            x_p_nz = x_p[x_p > 0]
            h_x = float(-np.sum(x_p_nz * np.log(x_p_nz)))
        else:
            h_x = 0.0

        # SU(X, y) = 2 * I(X, y) / (H(X) + H(y)). Use the cached MI when
        # available; degrade to NaN when either MI is missing or both entropies
        # are zero (constant column AND constant target).
        denom = h_x + h_y
        if (not np.isnan(mi_val)) and denom > 1e-12:
            _su_raw = 2.0 * mi_val / denom
            if not (-1e-9 <= _su_raw <= 1.0 + 1e-9):
                # SU outside [0, 1] is impossible for consistent inputs: the cached MI and these marginal entropies disagree (different
                # binning, a stale cache entry, or estimator bias). Keep the clamp, but do not let it pass as a real 0 or 1.
                log_throttle(
                    logger, "mrmr_artifacts_su_out_of_range", logging.WARNING,
                    "compute_mrmr_artifacts: SU for %r is %.6g, outside [0, 1] (cached MI %.6g vs H(X)+H(y)=%.6g); clamped",
                    name, _su_raw, mi_val, denom,
                )
            su_to_target[orig_idx] = max(0.0, min(1.0, _su_raw))
        # else: leave NaN

        if retain_bins:
            # Read the column here rather than above: the batched histogram pass means the entropy no longer needs it, so gathering it
            # for every feature would pay the strided read back for the common case that exports nothing.
            # np.ascontiguousarray already allocates a fresh, unaliased buffer for a non-contiguous
            # slice like this one (verified: ``.base is`` the slice is False) - copies the column out
            # of the shared ``data`` matrix so a later in-place edit (e.g. DCD aggregate append)
            # cannot corrupt the export. A trailing ``.copy()`` would only duplicate that same buffer.
            assert bins_dict is not None and nbins_dict is not None  # retain_bins guarantees both were allocated above
            _export_col = data[:, data_col]
            _assert_nonneg_codes(_export_col, f"feature column {name!r} export bins")
            bins_dict[name] = np.ascontiguousarray(_export_col, dtype=dtype)
            nbins_dict[name] = x_nb


def compute_mrmr_artifacts(
    *,
    data: np.ndarray,
    cols: list[str],
    nbins: np.ndarray,
    target_indices: np.ndarray,
    cached_MIs: dict,
    feature_names_in: list[str],
    support_original: np.ndarray,
    retain_bins: bool,
    dtype: type = np.int32,
) -> dict[str, Any]:
    """Build the artifact dict from in-fit state, called inside MRMR.fit() when
    ``retain_artifacts=True``.

    Parameters
    ----------
    data : np.ndarray, shape (n_samples, n_cols_in_data_space)
        The integer-binned matrix produced by ``categorize_dataset``. Includes
        the target column at ``target_indices[0]`` plus all candidate features
        (raw + engineered). NOT yet remapped to original-frame indices.
    cols : list[str]
        Column names matching ``data`` axis-1 (cols-space). Engineered features
        carry synthetic names; the consumer can filter these via
        ``set(cols) & set(feature_names_in)``.
    nbins : np.ndarray, shape (n_cols_in_data_space,), dtype int
        Per-column bin count.
    target_indices : np.ndarray, shape (1 or k,), dtype int
        Index of the target column inside ``data``.
    cached_MIs : dict[tuple[int, ...], float]
        Direct-MI cache populated by the screen; key=(col_idx_in_cols_space,),
        value=MI(X_col, y) in nats. Pairs / higher-order tuples are ignored.
    feature_names_in : list[str]
        Original-frame column names; the artifact axes mirror this order.
    support_original : np.ndarray, shape (n_selected,), dtype int
        ``self.support_`` - positional indices into ``feature_names_in`` of the
        MRMR-kept raw features.
    retain_bins : bool
        When True, copy the binned columns into the export dict (memory cost:
        roughly ``n_samples * n_features_in * dtype-bytes``). When False, only
        the SU / MI vectors are returned.
    dtype : numpy dtype
        Match the screen's working dtype so cached MI numbers are comparable
        across fits.

    Returns
    -------
    dict
        Conforms to ``_ARTIFACT_SCHEMA`` above.
    """
    n_features_in = len(feature_names_in)
    n_samples = int(data.shape[0])

    # Map ORIGINAL-frame column name -> position inside ``cols`` (data-space).
    # categorize_dataset reorders columns when categoricals exist, so this
    # cannot be assumed to be identity.
    name_to_data_col = {c: i for i, c in enumerate(cols)}

    # Target marginal entropy: H(y). Computed once and reused below.
    y_idx = int(target_indices[0])
    if size_of(target_indices) > 1:
        logger.warning(
            "compute_mrmr_artifacts: %d targets; su_to_target / mi_to_target are computed against the first target only (column index %d)",
            int(size_of(target_indices)), y_idx,
        )
    y_bins = data[:, y_idx]
    y_nbins = int(nbins[y_idx])
    _assert_nonneg_codes(y_bins, "target column y_bins")
    y_counts = np.bincount(y_bins, minlength=y_nbins).astype(np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    y_total = float(y_counts.sum())
    if y_total > 0:
        y_p = y_counts / y_total
        y_p_nz = y_p[y_p > 0]
        h_y = float(-np.sum(y_p_nz * np.log(y_p_nz)))
    else:
        h_y = 0.0

    mi_to_target = np.full(n_features_in, np.nan, dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    su_to_target = np.full(n_features_in, np.nan, dtype=np.float64)  # Intentional float64: accumulator or output buffer; statistic at float64
    bins_dict: dict[str, np.ndarray] | None = {} if retain_bins else None
    nbins_dict: dict[str, int] | None = {} if retain_bins else None

    # One parallel pass for every retained column's bin counts, instead of a strided gather plus an np.bincount per feature from Python.
    # Counts only: the entropy's float reduction stays below, so every reported H(X) and SU keeps its exact value.
    _hist_cols = [name_to_data_col[nm] for nm in feature_names_in if name_to_data_col.get(nm) is not None]
    _hist_by_col: dict = {}
    if _hist_cols:
        from ._mrmr_artifact_entropy_ktc import column_histograms_auto as column_histograms

        _hist_width = int(max(int(nbins[c]) for c in _hist_cols))
        _hist_rows = column_histograms(data, _hist_cols, _hist_width)
        _hist_by_col = {int(c): _hist_rows[j] for j, c in enumerate(_hist_cols)}

    _fill_marginals_and_su(
        feature_names_in=feature_names_in, name_to_data_col=name_to_data_col, data=data, nbins=nbins, cached_MIs=cached_MIs,
        hist_by_col=_hist_by_col, h_y=h_y, mi_to_target=mi_to_target, su_to_target=su_to_target, retain_bins=retain_bins,
        bins_dict=bins_dict, nbins_dict=nbins_dict, dtype=dtype,
    )

    artifacts: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "feature_names": list(feature_names_in),
        "su_to_target": su_to_target,
        "mi_to_target": mi_to_target,
        "mrmr_kept_indices": [int(i) for i in np.asarray(support_original).tolist()],
        "n_samples_at_fit": n_samples,
        "target_index_used": y_idx,
    }
    if retain_bins:
        artifacts["bins"] = bins_dict
        artifacts["nbins_per_feature"] = nbins_dict
    return artifacts


def validate_artifact_dict(artifacts: dict | None, n_samples: int | None = None) -> bool:
    """Cheap sanity check on a precomputed artifact dict received from a
    consumer (ShapProxiedFS / future selectors). Returns True if the dict is
    structurally valid AND carries at minimum a usable SU vector. Logs a
    warning and returns False on any failure - callers should then fall back
    to recomputing from scratch.

    Also rejects a dict from a newer ``schema_version`` than this reader knows, and ``bins`` without ``nbins_per_feature`` (or the
    reverse). ``n_samples``, when the caller passes its own row count, must equal ``n_samples_at_fit``.
    """
    if artifacts is None or not isinstance(artifacts, dict):
        return False
    su = artifacts.get("su_to_target")
    names = artifacts.get("feature_names")
    if su is None or names is None:
        logger.warning("Precomputed artifact dict missing required keys (su_to_target / feature_names); " "ignoring and recomputing from scratch.")
        return False
    try:
        su_arr = np.asarray(su)
    except Exception as e:  # pragma: no cover - defensive
        logger.warning("Precomputed artifact su_to_target could not be converted to an array (%s); ignoring and recomputing from scratch.", e)
        return False
    if su_arr.ndim != 1 or su_arr.shape[0] != len(names):
        logger.warning(
            "Precomputed artifact su_to_target shape %s does not match feature_names len %d; " "ignoring and recomputing from scratch.",
            su_arr.shape,
            len(names),
        )
        return False
    _version = artifacts.get("schema_version")
    if _version is not None and int(_version) > ARTIFACT_SCHEMA_VERSION:
        logger.warning(
            "Precomputed artifact schema_version %s is newer than this reader's %d; ignoring and recomputing from scratch.", _version, ARTIFACT_SCHEMA_VERSION,
        )
        return False
    if (artifacts.get("bins") is None) != (artifacts.get("nbins_per_feature") is None):
        logger.warning("Precomputed artifact has only one of bins / nbins_per_feature; ignoring and recomputing from scratch.")
        return False
    _fit_n = artifacts.get("n_samples_at_fit")
    if n_samples is not None and _fit_n is not None and int(_fit_n) != int(n_samples):
        logger.warning(
            "Precomputed artifacts were computed on %s rows but the caller has %d; ignoring and recomputing from scratch.", _fit_n, int(n_samples),
        )
        return False
    return True
