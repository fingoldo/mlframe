"""A registered engineered matrix is rebuilt on the device from the stored raw columns: the same cells as the host expansion, and the engineered columns do not cross the bus."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_cells_device as cells
from mlframe.feature_selection.filters import _fe_frame_device_store as store
from mlframe.feature_selection.filters._orthogonal_univariate_fe import generate_univariate_basis_features


def _data(n: int = 6000, p: int = 8):
    """A float32 frame, its target and the basis expansion of its columns."""
    r = np.random.default_rng(5)
    X = pd.DataFrame(r.standard_normal((n, p)).astype(np.float32), columns=[f"x{j}" for j in range(p)])
    y = (X["x0"].to_numpy() + 0.3 * r.standard_normal(n) > 0).astype(np.int64)
    return X, y


def _count_uploads(monkeypatch) -> list:
    """Record the shapes of the host arrays copied to the device."""
    seen: list = []
    real = cp.asarray

    def counting(obj, *a, **k):
        """Record one host-to-device copy."""
        if isinstance(obj, np.ndarray):
            seen.append(obj.shape)
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    return seen


def test_registered_expansion_is_built_on_the_device_without_uploading_it(monkeypatch):
    """The device cells equal the host expansion's on every column, and only the raw columns cross the bus."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, y = _data()
    eng = generate_univariate_basis_features(X, degrees=(2, 3), basis="auto", y=y)
    host = eng.to_numpy(dtype=np.float32)
    cells.register_cells(host, X, list(eng.columns))
    seen = _count_uploads(monkeypatch)
    dev = store.upload_block(cp, host, 0, host.shape[1])
    got = cp.asnumpy(dev)
    n_rows, n_cells = host.shape
    assert (n_rows, n_cells) not in seen and not any(s == (n_rows, n_cells) for s in seen), seen
    sampled = np.unique(np.linspace(0, n_rows - 1, 257).astype(int))
    np.testing.assert_array_equal(got[sampled], host[sampled])
    np.testing.assert_allclose(got, host, rtol=1e-5, atol=1e-6)
    store.clear_frame_store()


def test_a_column_slice_and_a_selected_copy_are_built_too(monkeypatch):
    """A whole-height column slice and a ``select_columns`` copy of a registered expansion are served by the device build."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, y = _data()
    eng = generate_univariate_basis_features(X, degrees=(2, 3), basis="auto", y=y)
    host = eng.to_numpy(dtype=np.float32)
    cells.register_cells(host, X, list(eng.columns))
    part = store.device_block(host[:, 3:9])
    assert part is not None
    assert np.allclose(cp.asnumpy(part), host[:, 3:9], rtol=1e-5, atol=1e-6, equal_nan=True)
    idx = np.array([1, 4, 5, 10])
    sub = store.select_columns(host, idx)
    again = store.device_block(sub)
    assert again is not None
    assert np.allclose(cp.asnumpy(again), host[:, idx], rtol=1e-5, atol=1e-6, equal_nan=True)
    store.clear_frame_store()


def test_a_host_matrix_that_differs_from_the_cells_is_uploaded(monkeypatch):
    """An edited host matrix does not match the device build on the probe rows: nothing is served."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, y = _data()
    eng = generate_univariate_basis_features(X, degrees=(2, 3), basis="auto", y=y)
    host = eng.to_numpy(dtype=np.float32)
    host[0, 0] += 1.0
    cells.register_cells(host, X, list(eng.columns))
    assert store.device_block(host[:, 0:4]) is None
    store.clear_frame_store()


def test_rounding_and_digit_cells_are_built_on_the_device(monkeypatch):
    """The rounding and digit columns of the numeric decomposition equal the host columns exactly, with nothing but the raw columns crossing the bus."""
    from mlframe.feature_selection.filters._numeric_decompose_fe import generate_digit_features, generate_rounding_features

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, _ = _data()
    X["x1"] = np.where(np.arange(len(X)) % 7 == 0, np.nan, X["x1"]).astype(np.float32)
    eng = pd.concat([generate_rounding_features(X, precisions=(1, 0.1, 0.01)), generate_digit_features(X, digit_positions=(0, 1, 2))], axis=1)
    host = np.ascontiguousarray(eng.to_numpy(dtype=np.float32))
    cells.register_cells(host, X, list(eng.columns))
    seen = _count_uploads(monkeypatch)
    dev = store.upload_block(cp, host, 0, host.shape[1])
    assert host.shape not in seen, seen
    np.testing.assert_array_equal(np.nan_to_num(cp.asnumpy(dev), nan=-1.0), np.nan_to_num(host, nan=-1.0))
    part = store.device_block(host[:, 5:14])
    assert part is not None
    np.testing.assert_array_equal(np.nan_to_num(cp.asnumpy(part), nan=-1.0), np.nan_to_num(host[:, 5:14], nan=-1.0))
    store.clear_frame_store()
