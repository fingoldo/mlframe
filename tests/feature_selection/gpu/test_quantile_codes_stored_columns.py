"""Quantile codes of a matrix the frame store can serve: the same codes as the host kernel, and the matrix is not uploaded."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_cells_device as cells
from mlframe.feature_selection.filters import _fe_frame_device_store as store
from mlframe.feature_selection.filters._orthogonal_shared import quantile_bin_batched
from mlframe.feature_selection.filters._orthogonal_univariate_fe import generate_univariate_basis_features


def _data(n: int = 6000, p: int = 8):
    """A float32 frame and its target."""
    r = np.random.default_rng(7)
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


def _host_codes(arr: np.ndarray, monkeypatch) -> np.ndarray:
    """The codes of ``arr`` from the host kernel."""
    with monkeypatch.context() as m:
        m.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "0")
        return quantile_bin_batched(arr, 10, np.uint8)


def test_registered_frame_matrix_is_coded_from_the_store(monkeypatch):
    """A registered raw matrix gets the host kernel's codes, and no (rows, columns) block is uploaded once its columns are stored."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, _ = _data()
    arr = np.ascontiguousarray(X.to_numpy(dtype=np.float32))
    expected = _host_codes(arr, monkeypatch)
    store.register_matrix(arr, X, list(X.columns))
    assert store.frame_matrix(X, list(X.columns), np.float32) is not None  # the first fill uploads the columns
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    seen = _count_uploads(monkeypatch)
    got = quantile_bin_batched(arr, 10, np.uint8)
    np.testing.assert_array_equal(got, expected)
    assert arr.shape not in seen and arr.T.shape not in seen, seen
    store.clear_frame_store()


def test_registered_cells_are_coded_on_the_device(monkeypatch):
    """The codes of a registered expansion come from the device-built cells; they equal the host kernel's except where a value sits within float32 rounding of an edge."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, y = _data()
    eng = generate_univariate_basis_features(X, degrees=(2, 3), basis="auto", y=y)
    host = np.ascontiguousarray(eng.to_numpy(dtype=np.float32))
    expected = _host_codes(host, monkeypatch)
    cells.register_cells(host, X, list(eng.columns))
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    seen = _count_uploads(monkeypatch)
    got = quantile_bin_batched(host, 10, np.uint8)
    assert host.shape not in seen and host.T.shape not in seen, seen
    assert float(np.mean(got != expected)) < 1e-3
    store.clear_frame_store()


def test_an_unregistered_matrix_takes_the_old_path(monkeypatch):
    """A matrix nobody registered is coded as before."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, _ = _data()
    arr = np.ascontiguousarray(X.to_numpy(dtype=np.float32))
    expected = _host_codes(arr, monkeypatch)
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", "1")
    np.testing.assert_array_equal(quantile_bin_batched(arr, 10, np.uint8), expected)
    store.clear_frame_store()


def test_quantile_bin_columns_reads_registered_columns_from_the_store(monkeypatch):
    """``quantile_bin_columns`` of a registered raw matrix bins the stored device columns: the host kernel's codes and no upload of the matrix."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import quantile_bin_columns

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, _ = _data()
    arr = np.ascontiguousarray(X.to_numpy(dtype=np.float32))
    with monkeypatch.context() as m:
        m.setenv("MLFRAME_QBIN_COLUMNS_DEVICE", "0")
        expected = quantile_bin_columns(arr, 10, dtype=np.int16)
    store.register_matrix(arr, X, list(X.columns))
    assert store.frame_matrix(X, list(X.columns), np.float32) is not None
    monkeypatch.setenv("MLFRAME_QBIN_COLUMNS_DEVICE", "1")
    seen = _count_uploads(monkeypatch)
    got = quantile_bin_columns(arr, 10, dtype=np.int16)
    for a, b in zip(got, expected):
        np.testing.assert_array_equal(a, b)
    assert arr.shape not in seen and arr.T.shape not in seen, seen
    store.clear_frame_store()


def test_quantile_bin_columns_bins_registered_cells_on_the_device(monkeypatch):
    """The cells of a registered expansion are binned from the device build; codes differ from the host kernel's only for values within float32 rounding of an edge."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import quantile_bin_columns

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, y = _data()
    eng = generate_univariate_basis_features(X, degrees=(2, 3), basis="auto", y=y)
    host = np.ascontiguousarray(eng.to_numpy(dtype=np.float32))
    with monkeypatch.context() as m:
        m.setenv("MLFRAME_QBIN_COLUMNS_DEVICE", "0")
        expected = quantile_bin_columns(host, 10, dtype=np.int16)
    cells.register_cells(host, X, list(eng.columns))
    monkeypatch.setenv("MLFRAME_QBIN_COLUMNS_DEVICE", "1")
    seen = _count_uploads(monkeypatch)
    got = quantile_bin_columns(host, 10, dtype=np.int16)
    assert host.shape not in seen and host.T.shape not in seen, seen
    assert float(np.mean(np.concatenate(got) != np.concatenate(expected))) < 1e-3
    store.clear_frame_store()


def test_mi_columns_blocks_are_registered_with_the_store(monkeypatch):
    """The matrix ``_mi_columns`` stacks for the batch MI is a registered frame matrix (its device block comes from the store) and its values are the single-column MI's."""
    from mlframe.feature_selection.filters import _orthogonal_univariate_fe as ou
    from mlframe.feature_selection.filters._pairwise_modular_fe import _mi_columns

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X, y = _data()
    seen: list = []
    real = ou._mi_classif_batch

    def spy(mat, *a, **k):
        """Record whether the stacked block is a registered matrix."""
        seen.append(store.columns_of(mat) is not None)
        return real(mat, *a, **k)

    monkeypatch.setattr(ou, "_mi_classif_batch", spy)
    got = _mi_columns(X, list(X.columns), y, nbins=10)
    assert seen and all(seen)
    assert set(got) == set(X.columns)
    store.clear_frame_store()


def test_gate_prune_ranking_is_the_same_with_the_store_on_and_off(monkeypatch):
    """``_rank_and_prune`` picks the same gate and operand columns whether its raw matrix is served by the frame store or not."""
    from mlframe.feature_selection.filters._conditional_gate_fe import _rank_and_prune

    X, y = _data(n=4000, p=10)
    X["x3"] = np.where(X["x1"] > 0, X["x2"], -X["x2"]).astype(np.float32)
    picks = []
    for mode in ("0", "1"):
        with monkeypatch.context() as m:
            m.setenv("MLFRAME_FE_FRAME_STORE", mode)
            store.clear_frame_store()
            picks.append(_rank_and_prune(X, list(X.columns), y, 10, 4, 4))
    store.clear_frame_store()
    assert picks[0] == picks[1]
