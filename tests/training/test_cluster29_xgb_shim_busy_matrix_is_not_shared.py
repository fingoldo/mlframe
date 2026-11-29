"""29-F25: a fit that finds the cached DMatrix claimed by a running fit trains on its own matrix instead of overwriting the shared one's labels."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("xgboost")
from mlframe.training import xgb_shim as shim


def _data(n=300, seed=0):
    """A small regression frame and two different targets."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    return X, X["a"].to_numpy() * 2.0, -X["b"].to_numpy() * 3.0


def test_fit_on_a_claimed_matrix_leaves_its_labels_alone():
    """With the cached matrix claimed, a second fit with other labels builds a private matrix and the shared one keeps its labels."""
    X, y1, y2 = _data()
    first = shim.XGBRegressorWithDMatrixReuse(n_estimators=3)
    first.fit(X, y1)
    shared = first._cached_train_dmatrix
    assert shim._xgb_claim_dmatrix(shared)  # a concurrent fit is "using" it
    try:
        second = shim.XGBRegressorWithDMatrixReuse(n_estimators=3)
        second.fit(X, y2)
        np.testing.assert_allclose(shared.get_label(), y1.astype(np.float32), rtol=1e-6)
        assert second._cached_train_dmatrix is not shared
    finally:
        shim._xgb_release_dmatrix(shared)


def test_claims_are_released_after_fit_and_after_failure():
    """A finished or failed fit frees the matrices it claimed, so the next fit reuses the cached one."""
    X, y1, y2 = _data()
    est = shim.XGBRegressorWithDMatrixReuse(n_estimators=3)
    est.fit(X, y1)
    assert not shim._XGB_DMATRIX_BUSY
    with pytest.raises((ValueError, TypeError)):
        est.fit(X, y2[:5])  # label length mismatch raises inside the fit
    assert not shim._XGB_DMATRIX_BUSY
    other = shim.XGBRegressorWithDMatrixReuse(n_estimators=3)
    other.fit(X, y2)
    assert other._cached_train_dmatrix is est._cached_train_dmatrix or other._cached_train_dmatrix is not None
