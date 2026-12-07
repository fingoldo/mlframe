"""Copula MI and xi take a block that is already on the device even where only the host-resident verdict chose the device: the block is never uploaded a second time."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_copula_gpu as copula_gpu
from mlframe.feature_selection.filters import _orthogonal_copula_mi_fe as copula_fe
from mlframe.feature_selection.filters import _orthogonal_xi_fe as xi_fe
from mlframe.feature_selection.filters import _orthogonal_xi_gpu as xi_gpu


def _only_host_resident(n, **kw):
    """A verdict that has a measurement for host-resident data only."""
    return kw.get("data_in_residency") != "device"


@pytest.mark.parametrize("scorer", ["copula", "xi"])
def test_device_block_is_not_uploaded_again(monkeypatch, scorer):
    """With a resident ``(k, n)`` block the scorer answers from it and uploads no host array of the block's size."""
    rng = np.random.default_rng(0)
    n, k = 20000, 16
    X = rng.standard_normal((n, k)).astype(np.float32)
    y = (X[:, 0] + rng.standard_normal(n) > 0).astype(np.float64)
    dev = cp.ascontiguousarray(cp.asarray(X).T)
    monkeypatch.setattr(copula_gpu, "use_device", _only_host_resident)
    monkeypatch.setattr(xi_gpu, "use_device", _only_host_resident)
    sizes = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the bytes of every host array that goes up."""
        if isinstance(a, np.ndarray):
            sizes.append(a.nbytes)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    call = copula_fe._copula_mi_batch if scorer == "copula" else xi_fe.xi_correlation_batch
    out = call(X, y, device_block=dev)
    assert out.shape == (k,)
    assert max(sizes, default=0) < X.nbytes // 2


def test_plug_in_reads_the_resident_block_and_agrees_with_the_host_block(monkeypatch):
    """The plug-in MI of a resample scores the ``(n, k)`` copy of the resident block (no upload of the host block) and gives the host block's values."""
    import mlframe.feature_selection.filters._fe_gpu_strict as strict
    from mlframe.feature_selection.filters import _orth_auto_scorer_fe as auto
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _mi_classif_batch

    rng = np.random.default_rng(2)
    n, k = 20000, 24
    X = rng.standard_normal((n, k)).astype(np.float32)
    y = (X[:, 0] + rng.standard_normal(n) > 0).astype(np.int64)
    dev = cp.ascontiguousarray(cp.asarray(X).T)
    monkeypatch.setattr(strict, "fe_gpu_strict_enabled", lambda *a, **kw: True)
    operand = auto._plug_in_operand(X, dev)
    assert isinstance(operand, cp.ndarray) and operand.shape == (n, k)
    sizes = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the bytes of every host array that goes up."""
        if isinstance(a, np.ndarray):
            sizes.append(a.nbytes)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    got = np.asarray(_mi_classif_batch(operand, y, nbins=10))
    assert max(sizes, default=0) < X.nbytes // 2
    monkeypatch.undo()
    want = np.asarray(_mi_classif_batch(X, y, nbins=10))
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


def test_plug_in_operand_without_a_resident_block_is_the_host_block():
    """No device block: the host block is scored as before."""
    from mlframe.feature_selection.filters import _orth_auto_scorer_fe as auto

    X = np.zeros((10, 3), dtype=np.float32)
    assert auto._plug_in_operand(X, None) is X


def test_resample_is_cut_on_the_device_from_the_stored_columns(monkeypatch):
    """A resample of columns the frame store holds is cut on the device (the rows of the stored columns), equal to the host block, and nothing is uploaded but the index."""
    from mlframe.feature_selection.filters import _fe_frame_device_store as store
    from mlframe.feature_selection.filters import _orth_auto_scorer_fe as auto

    rng = np.random.default_rng(3)
    n, k = 12000, 10
    cols = [rng.standard_normal(n).astype(np.float32) for _ in range(k)]
    tags = [("test-rows", f"c{j}") for j in range(k)]
    assert store.frame_columns(cols, np.float32, tags) is not None
    idx = rng.integers(0, n, 3000)
    monkeypatch.setattr(auto, "_device_block_wanted", lambda n_rows: True)
    sizes = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record the bytes of every host array that goes up."""
        if isinstance(a, np.ndarray):
            sizes.append(a.nbytes)
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    got = auto._gathered_device_block(cols, tags, idx)
    assert got is not None and got.shape == (k, idx.size)
    assert max(sizes, default=0) <= idx.nbytes
    np.testing.assert_array_equal(cp.asnumpy(got), np.stack([c[idx] for c in cols]))


def test_resample_without_stored_columns_or_tags_is_left_to_the_upload(monkeypatch):
    """No tags, or columns the store does not hold: ``None``, and nothing is stored for the lookup."""
    from mlframe.feature_selection.filters import _orth_auto_scorer_fe as auto

    monkeypatch.setattr(auto, "_device_block_wanted", lambda n_rows: True)
    cols = [np.arange(500, dtype=np.float32) for _ in range(3)]
    idx = np.arange(100)
    assert auto._gathered_device_block(cols, None, idx) is None
    assert auto._gathered_device_block(cols, [("never-stored", f"c{j}") for j in range(3)], idx) is None
