"""Device twin of the triplet family's ``_quantile_codes`` (``_quantile_codes_columns_device.quantile_codes_columns``): the same codes as the host for continuous,
few-level, tied, signed-zero, constant and NaN columns, and the triplet scorer's coder takes the device route."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests._cuda_require import require_cuda_device

cp = pytest.importorskip("cupy")
require_cuda_device()

from mlframe.feature_selection.filters import _orthogonal_triplet_fe as T
from mlframe.feature_selection.filters._quantile_codes_columns_device import quantile_codes_columns


def _frame(n: int = 4000, k: int = 24, seed: int = 0) -> pd.DataFrame:
    """Continuous columns plus the cases the coder branches on."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, k)).astype(np.float32)
    A[:, 1] = rng.integers(0, 3, n)  # few levels
    A[:, 2] = rng.integers(0, 10, n)  # exactly nbins levels at nbins=10
    A[:, 3] = rng.integers(0, 11, n)  # one level more: quantile edges
    A[:, 4] = np.round(A[:, 4], 1)  # heavy ties
    A[:, 5] = 0.0  # constant
    A[::11, 6] = np.nan  # a non-finite value: the host coder
    A[:, 7] = np.where(A[:, 7] > 0, 0.0, -0.0)  # signed zeros
    A[:, 8] = rng.exponential(size=n).astype(np.float32) * 1e6
    return pd.DataFrame(A, columns=[f"c{i}" for i in range(k)])


@pytest.fixture(autouse=True)
def _device_on(monkeypatch):
    """Frame store on and the device coder forced past the size crossover."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")


@pytest.mark.parametrize("nbins", [4, 10])
def test_device_codes_equal_the_host_codes(nbins, monkeypatch):
    """Every column's codes and dtype equal ``_quantile_codes`` of the same column, with the counting kernel compiled afresh for the test."""
    import mlframe.feature_selection.filters._quantile_codes_columns_device as D

    monkeypatch.setattr(D, "_COUNT", {})
    X = _frame()
    names = list(X.columns)
    dev = quantile_codes_columns(X, names, nbins)
    assert dev is not None, "the device route did not run"
    for c in names:
        host = T._quantile_codes(X[c].to_numpy(dtype=np.float32), nbins)
        assert dev[c].dtype == host.dtype
        np.testing.assert_array_equal(dev[c], host, err_msg=c)
    assert int(dev["c6"].max()) == nbins, "the NaN rows keep their own code"
    assert "k" in D._COUNT


def test_the_triplet_coder_takes_the_device_route(monkeypatch):
    """``_codes_of_columns`` returns the device result when it applies and the host codes when the device declines; both equal."""
    X = _frame(k=12)
    names = list(X.columns)
    seen: list = []
    import mlframe.feature_selection.filters._quantile_codes_columns_device as D

    real = D.quantile_codes_columns
    monkeypatch.setattr(D, "quantile_codes_columns", lambda *a, **k: (lambda r: (seen.append(r is not None), r)[1])(real(*a, **k)))
    dev = T._codes_of_columns(X, names, 4)
    assert seen == [True]
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "0")
    host = T._codes_of_columns(X, names, 4)
    assert seen == [True, False]
    for c in names:
        np.testing.assert_array_equal(dev[c], host[c], err_msg=c)


def test_a_block_of_a_frame_the_store_declines_is_uploaded_from_the_host(monkeypatch):
    """When the frame store declines (a wide frame over its budget), the requested columns go up from the host and the codes equal the host coder's."""
    import mlframe.feature_selection.filters._fe_frame_device_store as S
    import mlframe.feature_selection.filters._quantile_codes_columns_device as D

    monkeypatch.setattr(S, "frame_matrix", lambda *a, **k: None)
    uploads = []
    real = D._uploaded_rows

    def counted(cp_, X_, names_, n_):
        """The real upload, its column count recorded."""
        uploads.append(len(names_))
        return real(cp_, X_, names_, n_)

    monkeypatch.setattr(D, "_uploaded_rows", counted)
    X = _frame()
    names = ["c0", "c3", "c4", "c6", "c9"]
    dev = quantile_codes_columns(X, names, 10)
    assert dev is not None and uploads == [5]
    for c in names:
        np.testing.assert_array_equal(dev[c], T._quantile_codes(X[c].to_numpy(dtype=np.float32), 10), err_msg=c)
