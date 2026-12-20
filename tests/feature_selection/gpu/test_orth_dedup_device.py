"""Device route of the orthogonal source dedup (``_orth_dedup_device.dedup_classes_on_device``).

The route classifies the columns and builds the |corr| of the dense block on the card for a block without NaN; the kept list must be the host's, a column
with some NaN must send the call back to the host passes, and a constant or all-NaN column must be classified as on the host.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_dedup_device as DD
from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_dedup import _dedup_collinear_source_cols


def _frame(n: int = 6000, k: int = 40, seed: int = 0) -> pd.DataFrame:
    """Float32 frame with exact linear copies, near-duplicates above 0.999, a constant and an all-NaN column."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, k), dtype=np.float32)
    for j in range(0, 12, 3):
        A[:, j + 1] = A[:, j] * 2 + 1
        A[:, j + 2] = A[:, j] + 0.02 * rng.standard_normal(n, dtype=np.float32)
    A[:, 20] = 5.0
    A[:, 21] = np.nan
    return pd.DataFrame(A, columns=[f"c{i}" for i in range(k)])


@pytest.fixture
def device_route(monkeypatch):
    """Frame store on; records what each device-route call returned."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    results: list = []
    real = DD.dedup_classes_on_device

    def _spy(*a, **kw):
        """Forward to the real route and record its result."""
        out = real(*a, **kw)
        results.append(out)
        return out

    monkeypatch.setattr(DD, "dedup_classes_on_device", _spy)
    return results


def _kept(monkeypatch, X: pd.DataFrame, backend: str) -> list:
    """Kept list of the dedup with the pairwise-correlation backend forced to ``backend``."""
    monkeypatch.setenv("MLFRAME_FE_DEDUP_CORR_BACKEND", backend)
    return _dedup_collinear_source_cols(X, list(X.columns), corr_threshold=0.999)


def test_device_route_keeps_the_host_columns(monkeypatch, device_route):
    """Same kept list as the host passes, with the device route taken (not falling back)."""
    X = _frame()
    host = _kept(monkeypatch, X, "numpy")
    dev = _kept(monkeypatch, X, "cupy")
    assert any(r is not None for r in device_route), "the device route did not run"
    assert dev == host
    for j in range(0, 12, 3):
        assert f"c{j + 1}" not in dev and f"c{j + 2}" not in dev
    assert "c21" in dev, "an all-NaN column passes through"


def test_device_classes_match_the_host_classification(monkeypatch):
    """The classes are the host pass's (constant and all-NaN columns pass through) and the |corr| block is the dense columns' corrcoef."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_dedup import _classify_dedup_columns

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    monkeypatch.setenv("MLFRAME_FE_DEDUP_CORR_BACKEND", "cupy")
    monkeypatch.setattr(DD, "_CENTER", {})  # the centering kernel is compiled afresh for this test and dropped after it
    X = _frame(k=24)
    cols = list(X.columns)
    out = DD.dedup_classes_on_device(X, cols, None)
    assert out is not None
    classes, dense_idx, abs_corr = out
    assert classes[20] == classes[21] == "pass_through"
    dense_cols = [c for c, k in zip(cols, classes) if k == "dense"]
    assert len(dense_cols) == len(dense_idx) == abs_corr.shape[0]
    ref = np.abs(np.corrcoef(X[dense_cols].to_numpy(np.float64), rowvar=False))
    np.testing.assert_allclose(abs_corr, ref, atol=2e-5)
    assert classes == _classify_dedup_columns(X, cols, None)[0]
    assert "k" in DD._CENTER, "the dense block was not centred by the cached kernel"


def test_partial_nan_column_falls_back_to_the_host(monkeypatch, device_route):
    """A column with some NaN makes the route decline and the host's pairwise-complete passes give the result."""
    X = _frame()
    X.iloc[::7, 5] = np.nan
    host = _kept(monkeypatch, X, "numpy")
    device_route.clear()
    dev = _kept(monkeypatch, X, "cupy")
    assert device_route and all(r is None for r in device_route)
    assert dev == host
