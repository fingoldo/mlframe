"""``frame_column_hashes`` gives the same integers on the device (columns already in the frame store) and on the host, so the memo keys built from it match whichever side
hashed; the dedup and basis memo keys are the same with the frame resident or not."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests._cuda_require import require_cuda_device

cp = pytest.importorskip("cupy")
require_cuda_device()

from mlframe.feature_selection.filters import _column_content_hash as H
from mlframe.feature_selection.filters._fe_frame_device_store import clear_frame_store, frame_matrix


def _frame(n: int = 5000, k: int = 150) -> pd.DataFrame:
    """Float32 columns with NaN holes, two equal columns and one double column."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"c{i}" for i in range(k)])
    X.iloc[::7, 3] = np.nan
    X["c5"] = X["c4"]
    return X


def _device_calls(monkeypatch) -> list:
    """Records each frame hash the device computed (a ``None`` result, the store not holding the columns, is not recorded)."""
    calls: list = []
    real = H._frame_hashes_device

    def _spy(*a, **k):
        """Forward to the device hash and record a computed result."""
        out = real(*a, **k)
        if out is not None:
            calls.append(1)
        return out

    monkeypatch.setattr(H, "_frame_hashes_device", _spy)
    return calls


@pytest.mark.parametrize("rows", [None, np.arange(0, 5000, 3)])
def test_device_hashes_equal_the_host_hashes(monkeypatch, rows):
    """Not resident: the host hashes; resident: the device hashes; both equal ``column_hashes_host`` of the same columns, and equal columns hash alike."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    X = _frame()
    names = list(X.columns)
    clear_frame_store()
    calls = _device_calls(monkeypatch)
    host = H.frame_column_hashes(X, names, rows)
    assert not calls, "a frame the store does not hold must not be uploaded for a key"
    ref = H.column_hashes_host(np.ascontiguousarray(X.to_numpy() if rows is None else X.to_numpy()[rows]))
    assert np.array_equal(host, ref)
    assert frame_matrix(X, names, None) is not None  # the fit's families put the frame in the store
    dev = H.frame_column_hashes(X, names, rows)
    assert calls, "the resident frame was not hashed on the device"
    assert np.array_equal(dev, host)
    assert np.array_equal(dev[4], dev[5]) and not np.array_equal(dev[4], dev[6])
    clear_frame_store()


def test_a_non_float_column_is_left_to_the_caller():
    """An integer or object column has no float hash here: the caller keys it its own way."""
    X = _frame(n=100, k=8)
    X["i"] = np.arange(100)
    assert H.frame_column_hashes(X, ["c0", "i"]) is None
    assert H.frame_column_hashes(X, ["c0", "c1"]) is not None


def test_memo_keys_match_with_the_frame_resident_or_not(monkeypatch):
    """The dedup and basis memo keys do not depend on which side hashed the columns, and a changed value changes them."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_basis_memo import _basis_memo_key
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_dedup import _dedup_cache_key

    X = _frame()
    X["i"] = np.arange(len(X))
    names = list(X.columns)
    clear_frame_store()
    k_dedup, k_basis = _dedup_cache_key(X, names, 0.99), _basis_memo_key(X, names, (2, 3), "auto", True, 0.999, None, "signal")
    calls = _device_calls(monkeypatch)
    assert frame_matrix(X, [c for c in names if c != "i"], None) is not None
    assert _dedup_cache_key(X, names, 0.99) == k_dedup
    assert _basis_memo_key(X, names, (2, 3), "auto", True, 0.999, None, "signal") == k_basis
    assert calls, "the resident frame's keys were not hashed on the device"
    Y = X.copy()
    Y.iloc[10, 0] = 99.0
    assert _dedup_cache_key(Y, names, 0.99) != k_dedup and _basis_memo_key(Y, names, (2, 3), "auto", True, 0.999, None, "signal") != k_basis
    clear_frame_store()


@pytest.mark.parametrize("rows", [None, np.arange(1, 5000, 4)])
def test_mixed_widths_and_strided_columns_hash_as_on_the_host(monkeypatch, rows):
    """Float32 and double columns in one call, and stored columns that are strided device views (read through a contiguous copy), give the host integers."""
    X = _frame(n=5000, k=40)
    X["d"] = np.linspace(-3.0, 3.0, len(X))  # a double column among the float32 ones
    names = list(X.columns)
    views = H._float_views(X, names)
    wide = cp.asarray(np.ascontiguousarray(np.stack([v.astype(np.float64) for v in views], axis=1)))  # (n, k): its columns are strided views
    stored = [wide[:, j].astype(cp.float32) if j % 2 else wide[:, j] for j in range(len(names))]
    stored = [s if j % 3 else wide[:, j] for j, s in enumerate(stored)]  # every third column a strided double view
    from mlframe.feature_selection.filters import _fe_frame_device_store as S

    monkeypatch.setattr(S, "frame_columns", lambda *a, **k: stored)
    dev = H._frame_hashes_device(X, names, views, rows)
    host = np.empty((len(names), 2), dtype=np.uint64)
    for j, s in enumerate(stored):
        col = cp.asnumpy(s)
        H._row_hashes_njit(np.ascontiguousarray(col if rows is None else col[rows])[None, :], host[j : j + 1])
    assert dev is not None and np.array_equal(dev, host)
