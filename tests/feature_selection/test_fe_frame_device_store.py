"""The frame store keeps a view of the frame's column on the device once, serves it by identity, and never serves a copy, a refilled column or a dead owner's entry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_frame_device_store as fs


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Switch the store on and start and end with it empty."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    fs.clear_frame_store()
    yield
    fs.clear_frame_store()


def _frame(n: int = 3001, p: int = 6) -> pd.DataFrame:
    """A frame built from one float32 matrix, so its columns are strided views of one block."""
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.standard_normal((n, p)).astype(np.float32), columns=[f"c{i}" for i in range(p)])


def _count_uploads(monkeypatch) -> list:
    """Record the shapes of the host arrays copied to the device."""
    seen: list = []
    real = cp.asarray

    def counting(obj, *a, **k):
        """Record one host copy of column data (the uint64 address table of the one-launch row split is metadata, not a column upload)."""
        if isinstance(obj, np.ndarray) and obj.dtype != np.uint64:
            seen.append(obj.shape)
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    return seen


def test_views_upload_once_in_one_block_and_hit_afterwards(monkeypatch):
    """Six columns go up as ONE (6, n) copy, equal to the host values; asking again (fresh views of the same frame) uploads nothing."""
    X = _frame()
    seen = _count_uploads(monkeypatch)
    got = fs.frame_columns([X[c].to_numpy() for c in X.columns])
    assert got is not None and seen == [(6, 3001)], seen
    for j, g in enumerate(got):
        np.testing.assert_array_equal(cp.asnumpy(g), X.iloc[:, j].to_numpy())
    again = fs.frame_columns([X[c].to_numpy() for c in reversed(list(X.columns))])
    assert seen == [(6, 3001)], "a column held by the store was uploaded again"
    assert again is not None and again[0] is got[5]


def test_frame_matrix_equals_host_matrix_and_casts_to_the_asked_dtype():
    """The device matrix of some columns equals ``frame[names].to_numpy(dtype)``."""
    X = _frame()
    names = ["c4", "c1", "c3"]
    dev = fs.frame_matrix(X, names, np.float64)
    assert dev is not None and dev.dtype == np.float64
    np.testing.assert_array_equal(cp.asnumpy(dev), X[names].to_numpy(dtype=np.float64))


def test_copies_are_not_served():
    """A matrix copy (it owns its buffer) is not a view of a frame: the store declines it."""
    X = _frame()
    assert fs.frame_columns([X[c].to_numpy().copy() for c in X.columns]) is None


def test_a_column_refilled_in_place_is_uploaded_again():
    """The sampled probe notices an in-place refill, so the stale device column is not returned."""
    X = _frame()
    first = fs.frame_columns([X["c2"].to_numpy()])
    X.iloc[:, 2] = 7.0
    second = fs.frame_columns([X["c2"].to_numpy()])
    assert second is not None and first is not None
    np.testing.assert_array_equal(cp.asnumpy(second[0]), np.full(len(X), 7.0, dtype=np.float32))


def test_a_dead_owner_drops_its_entries():
    """When the frame is collected its entries go and their bytes are released."""
    X = _frame()
    fs.frame_columns([X[c].to_numpy() for c in X.columns])
    assert fs._BYTES[0] > 0
    del X
    import gc

    gc.collect()
    assert fs._BYTES[0] == 0 and not fs._STORE


def test_off_when_switched_off(monkeypatch):
    """With ``MLFRAME_FE_FRAME_STORE=0`` every call declines."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "0")
    X = _frame()
    assert fs.frame_columns([X["c0"].to_numpy()]) is None
    assert fs.frame_matrix(X, ["c0"], np.float32) is None
    assert not fs.frame_fits(10, 10)


def test_by_default_a_frame_is_served_when_it_fits_the_budget_and_not_when_it_does_not(monkeypatch):
    """Unset, the store serves a frame whose cells fit its budget (a share of the device memory) and declines a larger one; ``1`` forces any size."""
    monkeypatch.delenv("MLFRAME_FE_FRAME_STORE")
    X = _frame()
    assert fs.frame_matrix(X, ["c0", "c1"], np.float32) is not None
    monkeypatch.setattr(fs, "_budget", lambda _cp: 1000)
    assert not fs.frame_fits(len(X), X.shape[1])
    assert fs.frame_matrix(X, ["c0", "c1"], np.float32) is None
    host = X.to_numpy(dtype=np.float32).copy()
    fs.register_matrix(host, X, list(X.columns))
    assert fs.device_block(host[:, :2]) is None
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    assert fs.frame_fits(len(X), X.shape[1])


def _host_matrix(X: pd.DataFrame) -> np.ndarray:
    """The registered float32 host copy of the whole frame."""
    host = X.to_numpy(dtype=np.float32)
    fs.register_matrix(host, X, list(X.columns))
    return host


def test_upload_block_of_a_registered_matrix_comes_from_the_store_and_equals_the_host_block(monkeypatch):
    """A column slice of a registered host matrix is read through the frame's stored columns: values equal the host block, the second ask crosses the bus no more."""
    X = _frame()
    host = _host_matrix(X)
    seen = _count_uploads(monkeypatch)
    first = fs.upload_block(cp, host, 1, 5)
    np.testing.assert_array_equal(cp.asnumpy(first), host[:, 1:5])
    assert first.flags.c_contiguous
    uploads = list(seen)
    np.testing.assert_array_equal(cp.asnumpy(fs.upload_block(cp, host, 2, 4)), host[:, 2:4])
    assert seen == uploads, "columns held by the store crossed the bus again"


def test_a_selected_copy_stays_registered_under_its_names(monkeypatch):
    """``select_columns`` copies columns of a registered matrix and the copy still reads through the store: no new upload, the right columns."""
    X = _frame()
    host = _host_matrix(X)
    fs.upload_block(cp, host, 0, 6)
    seen = _count_uploads(monkeypatch)
    sub = fs.select_columns(host, [4, 1, 3])
    np.testing.assert_array_equal(cp.asnumpy(fs.upload_block(cp, sub, 0, 3)), X[["c4", "c1", "c3"]].to_numpy())
    assert seen == [], seen


def test_a_transposed_stack_is_served_too():
    """The column-major matrix the categoriser builds (a transposed stack of the columns) is a registered owner's view; its slices map to the right columns."""
    X = _frame()
    host = np.ascontiguousarray(np.stack([X[c].to_numpy() for c in X.columns])).T
    fs.register_matrix(host, X, list(X.columns))
    assert np.array_equal(cp.asnumpy(fs.upload_block(cp, host, 2, 5)), host[:, 2:5], equal_nan=True)
    assert fs.device_block(host[:, 2:5]) is not None


def test_a_matrix_edited_after_registration_is_uploaded_not_served():
    """A host matrix whose sampled rows no longer equal the frame's (a filled NaN, an in-place edit) is uploaded as it is."""
    X = _frame()
    host = X.to_numpy(dtype=np.float32).copy()
    fs.register_matrix(host, X, list(X.columns))
    host[:] = 7.0
    assert fs.device_block(host[:, 1:3]) is None
    np.testing.assert_array_equal(cp.asnumpy(fs.upload_block(cp, host, 1, 3)), host[:, 1:3])


def test_unregistered_copies_and_row_slices_are_not_served():
    """Only whole-height column slices of a registered matrix map to frame columns."""
    X = _frame()
    host = _host_matrix(X)
    assert fs.device_block(host.copy()[:, 0:2]) is None
    assert fs.device_block(host[10:50, 0:2]) is None
    assert fs.device_block(host.astype(np.float64)[:, 0:2]) is None


def test_registry_is_inert_when_the_store_is_off(monkeypatch):
    """Switched off, registration records nothing and the block is uploaded as before."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "0")
    X = _frame()
    host = _host_matrix(X)
    assert fs.device_block(host[:, 0:3]) is None
    np.testing.assert_array_equal(cp.asnumpy(fs.upload_block(cp, host, 0, 3)), host[:, 0:3])


def _site_results(monkeypatch, mode: str) -> tuple:
    """``(bootstrap LCBs, KSG MI, partition edges, host bytes uploaded)`` of the three raw-column sites for one frame with the store ``mode``."""
    from mlframe.feature_selection.filters._orthogonal_bootstrap_mi_fe import baseline_lcb_by_bootstrap_mi
    from mlframe.feature_selection.filters._orthogonal_ksg_mi_fe import _ksg_mi_frame
    from mlframe.feature_selection.filters.discretization._partition_edges_gpu import quantile_order_stats_device

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", mode)
    fs.clear_frame_store()
    X = _frame(60000, 24)
    y = (X["c0"].to_numpy() + np.random.default_rng(2).standard_normal(len(X)) > 0).astype(np.int64)
    sent = [0]
    real = cp.asarray

    def counting(obj, *a, **k):
        """Count the host bytes of one copy to the device."""
        if isinstance(obj, np.ndarray):
            sent[0] += obj.nbytes
        return real(obj, *a, **k)

    monkeypatch.setattr(cp, "asarray", counting)
    boot = baseline_lcb_by_bootstrap_mi(X, y, n_boot=4)
    ksg = _ksg_mi_frame(X, y, n_neighbors=3, random_state=0)
    host = np.ascontiguousarray(np.stack([X[c].to_numpy() for c in X.columns])).T
    fs.register_matrix(host, X, list(X.columns))
    edges = quantile_order_stats_device(host, 10)
    assert edges is not None
    return boot, ksg, edges[0], sent[0]


def test_bootstrap_ksg_and_partition_share_the_frames_stored_columns(monkeypatch):
    """The three raw-column sites return the same values with the store on, and the frame crosses the bus once instead of three times."""
    off = _site_results(monkeypatch, "0")
    on = _site_results(monkeypatch, "1")
    for a, b in zip(off[:3], on[:3]):
        np.testing.assert_array_equal(a, b)
    frame_bytes = 60000 * 24 * 4
    assert off[3] >= 2 * frame_bytes  # without the store the stages upload the frame separately; two of them read one candidate block, which the resident cache serves once while the card has room
    assert on[3] < 1.5 * frame_bytes + (4 << 20), (off[3], on[3])


def test_one_shot_engineered_frame_does_not_enter_the_store(monkeypatch):
    """The KSG scorer of an engineered frame (one-shot columns) uploads them without storing: the raw columns the store holds are not pushed out by them, and the values equal the stored form's."""
    from mlframe.feature_selection.filters._orthogonal_ksg_mi_fe import _ksg_mi_frame

    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    fs.clear_frame_store()
    X = _frame(20000, 6)
    y = (X["c0"].to_numpy() > 0).astype(np.int64)
    kept = _ksg_mi_frame(X, y, n_neighbors=3, random_state=0, stored=False)
    assert fs._BYTES[0] == 0 and not fs._STORE
    stored = _ksg_mi_frame(X, y, n_neighbors=3, random_state=0)
    assert fs._BYTES[0] > 0
    np.testing.assert_array_equal(kept, stored)


def test_tagged_subsample_copies_share_the_stored_columns(monkeypatch):
    """Stage frames that are copies of one subsample (each with a memory of its own) carry the rows signature in ``attrs``; the second copy reads the first's device columns, a copy whose values differ is uploaded."""
    X = _frame()
    first = X.iloc[:2000].reset_index(drop=True)
    second = X.iloc[:2000].reset_index(drop=True)
    for frame in (first, second):
        frame.attrs[fs.ROWS_ATTR] = "rows-A"
    host = _host_matrix(first)
    seen = _count_uploads(monkeypatch)
    a = fs.frame_matrix(first, ["c1", "c2"], np.float32)
    uploads = list(seen)
    assert uploads, "the first read must upload"
    b = fs.frame_matrix(second[["c2", "c1"]], ["c2", "c1"], np.float32)
    assert seen == uploads, "an equal copy of the subsample crossed the bus again"
    np.testing.assert_array_equal(cp.asnumpy(b), second[["c2", "c1"]].to_numpy())
    other = first.copy()
    other["c1"] = other["c1"] + 1.0
    other.attrs[fs.ROWS_ATTR] = "rows-A"
    got = fs.frame_matrix(other, ["c1"], np.float32)
    np.testing.assert_array_equal(cp.asnumpy(got)[:, 0], other["c1"].to_numpy())
    assert a is not None and host is not None


def test_column_scan_reads_the_tagged_subsample_columns_from_the_store(monkeypatch):
    """The device column scan of a tagged subsample copy takes the columns the store holds (uploaded through another copy of the subsample) and uploads nothing; the verdicts equal the host scan's."""
    from mlframe.feature_selection.filters import _column_scan as scan

    monkeypatch.setenv("MLFRAME_COLUMN_SCAN_DEVICE", "1")
    fs.clear_frame_store()
    X = _frame()
    X.iloc[5, 2] = np.nan
    first = X.copy()
    second = X.copy()
    for frame in (first, second):
        frame.attrs[fs.ROWS_ATTR] = "rows-S"
    names = list(X.columns)
    assert fs.frame_matrix(first, names, np.float32) is not None
    seen = _count_uploads(monkeypatch)
    cols = [second[c].to_numpy() for c in names]
    f, lo, hi = scan.scan_columns(cols, fs.frame_tags(second, names))
    assert not seen, f"the scan uploaded {seen}"
    hf, hlo, hhi = scan._scan_host(cols)
    np.testing.assert_array_equal(f, hf)
    np.testing.assert_array_equal(lo[f], hlo[f])
    np.testing.assert_array_equal(hi[f], hhi[f])


def test_rows_form_is_the_transpose_of_the_matrix_form(monkeypatch):
    """``frame_matrix(..., rows=True)`` is the ``(k, n)`` device matrix of the same stored columns: its transpose equals the ``(n, k)`` form and the frame crosses the bus once for both."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    fs.clear_frame_store()
    X = _frame()
    names = ["c3", "c0", "c5"]
    seen = _count_uploads(monkeypatch)
    cols_form = fs.frame_matrix(X, names, np.float32)
    uploads = list(seen)
    rows_form = fs.frame_matrix(X, names, np.float32, rows=True)
    assert seen == uploads, "the second form uploaded again"
    assert rows_form.shape == (3, len(X))
    np.testing.assert_array_equal(cp.asnumpy(rows_form).T, cp.asnumpy(cols_form))
    np.testing.assert_array_equal(cp.asnumpy(rows_form), X[names].to_numpy().T)


def test_a_column_that_does_not_cast_makes_the_store_decline_not_raise():
    """A nullable column with a missing value cannot be cast to float32 on its own: the store returns ``None`` and the caller builds the host matrix."""
    X = _frame()
    X["n"] = pd.array(np.where(np.arange(len(X)) % 5 == 0, None, 1), dtype="Int64")
    assert fs.frame_matrix(X, ["c0", "n"], np.float32) is None


def test_lookup_only_takes_stored_columns_and_never_uploads(monkeypatch):
    """``lookup_only`` returns ``None`` (uploading nothing) unless every column is stored, then the stored device columns."""
    X = _frame()
    views = [X[c].to_numpy() for c in X.columns]
    seen = _count_uploads(monkeypatch)
    assert fs.frame_columns(views, lookup_only=True) is None
    assert seen == [] and not fs._STORE
    fs.frame_columns(views[:3])
    uploads = list(seen)
    assert fs.frame_columns(views, lookup_only=True) is None, "a column that is not stored was reported as found"
    got = fs.frame_columns(views[:3], lookup_only=True)
    assert got is not None and seen == uploads
    np.testing.assert_array_equal(cp.asnumpy(got[1]), views[1])
