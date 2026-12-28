"""``device_block_rows`` serves a registered block as ``(columns, rows)`` rows (stacked from the stored columns, no strided transpose), the MDLP screen uploads a column-major block as its
transpose view, and a 1-D device value sort reserves its own size, not an argsort's."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _device_sort_safe as dss
from mlframe.feature_selection.filters import _fe_cells_device as cells
from mlframe.feature_selection.filters import _fe_frame_device_store as store
from mlframe.feature_selection.filters.discretization import _mdlp_edges_gpu as mdlp


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Switch the store on and start and end with it empty."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    yield
    store.clear_frame_store()


def _frame(n: int = 3001, p: int = 9) -> pd.DataFrame:
    """A float32 frame over one matrix, a NaN in one column."""
    rng = np.random.default_rng(2)
    A = rng.standard_normal((n, p)).astype(np.float32)
    A[::11, 4] = np.nan
    return pd.DataFrame(A, columns=[f"c{i}" for i in range(p)])


def test_rows_of_a_registered_frame_block_equal_the_transposed_block_and_are_stacked(monkeypatch):
    """The rows equal ``device_block(...).T`` bit for bit, are C-contiguous, and come from ``frame_matrix(rows=True)``."""
    X = _frame()
    host = X.to_numpy(dtype=np.float32)
    store.register_matrix(host, X, list(X.columns))
    asked = []
    real = store.frame_matrix

    def _spy(frame, names, dtype=None, rows=False):
        """Record whether the rows layout was asked for."""
        asked.append(rows)
        return real(frame, names, dtype, rows=rows)

    monkeypatch.setattr(store, "frame_matrix", _spy)
    got = store.device_block_rows(host[:, 2:7])
    assert got is not None and got.shape == (5, host.shape[0]) and got.flags.c_contiguous
    assert asked == [True]
    ref = cp.asnumpy(store.device_block(host[:, 2:7])).T
    np.testing.assert_array_equal(np.nan_to_num(cp.asnumpy(got), nan=-7.0), np.nan_to_num(ref, nan=-7.0))


def test_rows_of_an_engineered_block_equal_the_transposed_block():
    """An engineered (cells) block is served as rows through the tiled transpose, equal to its ``(n, w)`` build."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import generate_univariate_basis_features

    r = np.random.default_rng(5)
    X = pd.DataFrame(r.standard_normal((4000, 6)).astype(np.float32), columns=[f"x{j}" for j in range(6)])
    y = (X["x0"].to_numpy() > 0).astype(np.int64)
    eng = generate_univariate_basis_features(X, degrees=(2, 3), basis="auto", y=y)
    host = eng.to_numpy(dtype=np.float32)
    cells.register_cells(host, X, list(eng.columns))
    block = store.device_block(host[:, 3:9])
    rows = store.device_block_rows(host[:, 3:9])
    assert block is not None and rows is not None and rows.flags.c_contiguous
    np.testing.assert_array_equal(cp.asnumpy(rows), cp.asnumpy(block).T)


def test_unregistered_block_is_not_served():
    """A block of a matrix nothing registered gives ``None`` (the caller uploads)."""
    host = _frame().to_numpy(dtype=np.float32)
    assert store.device_block_rows(host[:, 0:3]) is None


def test_mdlp_block_rows_uploads_a_column_major_block_as_its_transpose(monkeypatch):
    """A column-major host block goes up as its transpose view: no host gather (``take_columns``) and the rows equal the columns."""
    rng = np.random.default_rng(4)
    arr = np.asfortranarray(rng.standard_normal((5000, 12)).astype(np.float32))

    def _no_gather(*a, **k):
        """The column-major route must not gather on the host."""
        raise AssertionError("take_columns called")

    monkeypatch.setattr(mdlp, "take_columns", _no_gather)
    got = mdlp._block_rows(cp, arr, 3, 10)
    assert got.shape == (7, 5000) and got.flags.c_contiguous
    np.testing.assert_array_equal(cp.asnumpy(got), arr[:, 3:10].T)


def test_one_dimensional_value_sort_reserves_its_own_size(monkeypatch):
    """``device_sort`` of a 1-D array holds the value-sort room (in place: about its size), not the argsort estimate, and sorts correctly."""
    needs = []
    real = dss.sort_room

    def _spy(a, need=None):
        """Record the room asked for."""
        needs.append(need)
        return real(a, need)

    monkeypatch.setattr(dss, "sort_room", _spy)
    monkeypatch.setattr(dss, "_torch_chosen", lambda a, axis: False)
    a = cp.asarray(np.random.default_rng(1).integers(0, 1 << 40, 2_000_000, dtype=np.uint64))
    ref = np.sort(cp.asnumpy(a))
    out = dss.device_sort(a, in_place=True)
    np.testing.assert_array_equal(cp.asnumpy(out), ref)
    assert needs == [dss.value_sort_need_bytes(a, in_place=True)]
    assert needs[0] < dss._sort_need_bytes(a) // 4
    b = cp.asarray(np.random.default_rng(2).standard_normal(100_000).astype(np.float32))
    dss.device_sort(b)
    assert needs[-1] == dss.value_sort_need_bytes(b, in_place=False)


def test_a_frame_the_store_cannot_hold_skips_the_column_comparison(monkeypatch):
    """A registered block of a frame too large for the store returns ``None`` before the sampled comparison of its columns (the comparison was 0.49 s of a 100000 x 10000 fit for blocks the store
    then declined); a frame that fits is still compared."""
    X = _frame()
    host = X.to_numpy(dtype=np.float32)
    store.register_matrix(host, X, list(X.columns))
    compared = []
    real = store.matches_frame
    monkeypatch.setattr(store, "matches_frame", lambda *a: (compared.append(1), real(*a))[1])
    monkeypatch.setattr(store, "frame_fits", lambda *a, **_kwargs: False)
    assert store.device_block_rows(host[:, 2:7]) is None
    assert compared == []
    monkeypatch.undo()
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    monkeypatch.setattr(store, "matches_frame", lambda *a: (compared.append(1), real(*a))[1])
    assert store.device_block_rows(host[:, 2:7]) is not None
    assert compared == [1]
