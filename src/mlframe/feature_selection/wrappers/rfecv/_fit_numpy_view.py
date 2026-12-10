"""Numpy mirror of an all-numeric RFECV input frame (the double precision twin fed to estimators).

Split out of ``_fit.py`` to keep the facade under its LOC budget; the names are re-exported there unchanged.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from mlframe.utils.log_throttle import log_throttle

logger = logging.getLogger("mlframe.feature_selection.wrappers.rfecv")


_NUMPY_VIEW_MAX_BYTES = 2 * 2**30  # Intentional float64: eager float64 conversion below this size, the pandas path above it


def _numpy_view_of_numeric_X(_force_pandas, X, X_estimator, col_pos):
    """Build the numpy view of an all-numeric pandas X for estimators that prefer it."""
    if (not _force_pandas) and isinstance(X, pd.DataFrame):
        try:
            from pandas.api.types import is_numeric_dtype as _is_num, is_bool_dtype as _is_bool
            # All columns must be numeric/bool AND have a finite-supporting dtype. NaN is fine (LightGBM /
            # tree handles it; float64 carries NaN bit-identically); object / category / string disqualify.
            _all_numeric = bool(len(X.columns)) and all(_is_num(X[c]) or _is_bool(X[c]) for c in X.columns)
        except Exception as e:
            logger.warning("all-numeric dtype check failed, assuming not all-numeric: %s", e)
            _all_numeric = False
        if _all_numeric and int(X.shape[0]) * int(X.shape[1]) * 8 > _NUMPY_VIEW_MAX_BYTES:
            # The float64 twin lives next to X for the whole fit; above the gate the pandas path (no second copy) is used instead.
            log_throttle(
                logger, "rfecv_numpy_view_too_large", logging.INFO,
                "RFECV: not building the float64 numpy view of X (%d x %d = %.1f GB, gate %.1f GB); fitting from the pandas frame",  # Intentional float64: the statistic is computed in double
                int(X.shape[0]), int(X.shape[1]), int(X.shape[0]) * int(X.shape[1]) * 8 / 2**30, _NUMPY_VIEW_MAX_BYTES / 2**30,
            )
            _all_numeric = False
        if _all_numeric:
            try:
                # ``to_numpy(dtype=float64)`` materialises pyarrow-backed nullable numerics into a plain C
                # float64 array too (pd.NA -> nan); the try/except + shape guard below rejects any dtype
                # that fails to cast cleanly, so those callers transparently keep the pandas path.
                # Intentional float64: estimator input contract: the wrapped sklearn estimator receives float64 regardless of the FE policy.
                _np = np.ascontiguousarray(X.to_numpy(dtype=np.float64))
                # Intentional float64: estimator input contract: the wrapped sklearn estimator receives float64 regardless of the FE policy.
                if _np.shape == (int(X.shape[0]), int(X.shape[1])) and _np.dtype == np.float64:
                    X_estimator = _np
                    col_pos = {name: i for i, name in enumerate(X.columns)}
            except (TypeError, ValueError):
                X_estimator = None
                col_pos = None
    return X_estimator, col_pos
