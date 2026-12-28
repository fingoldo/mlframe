"""dCor and HSIC of a bootstrap resample cut their row subsample from the resident ``(k, n)`` block on the device: the scores equal the host-gather route's bit for bit, and the
device kernels receive a device array (no host gather is uploaded)."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _dcor_gpu, _hsic_gpu
from mlframe.feature_selection.filters import _orthogonal_hsic_fe_twin_gpu as hsic_twin
from mlframe.feature_selection.filters._dcor_gpu import subsample_rows_device
from mlframe.feature_selection.filters._orthogonal_dcor_fe import _dcor_batch
from mlframe.feature_selection.filters._orthogonal_hsic_fe import _hsic_batch


def _resample(n=3000, k=37, seed=0):
    """A float32 ``(n, k)`` host block with tied, offset and heavy-tailed columns, its resident ``(k, n)`` copy and integer labels."""
    rng = np.random.default_rng(seed)
    block = rng.standard_normal((n, k)).astype(np.float32)
    block[:, 1] = np.round(block[:, 1])
    block[:, 2] = (1000.0 + block[:, 2]).astype(np.float32)
    block[:, 3] = rng.standard_cauchy(n).astype(np.float32)
    y = (block[:, 0] + 0.5 * rng.standard_normal(n) > 0).astype(np.int64)
    return block, cp.asarray(np.ascontiguousarray(block.T)), y


def test_subsample_rows_device_is_the_host_gather():
    """``device_block[:, idx]`` widened on the device equals ``X[idx].T`` widened on the host."""
    block, dev, _ = _resample()
    idx = np.random.default_rng(1).choice(block.shape[0], 500, replace=False)
    got = subsample_rows_device(dev, idx, np.float64)
    assert got.dtype == cp.float64 and got.flags.c_contiguous
    np.testing.assert_array_equal(cp.asnumpy(got), np.ascontiguousarray(block[idx].T, dtype=np.float64))


@pytest.mark.parametrize("seed", [0, 3])
def test_dcor_device_block_equals_host_gather(monkeypatch, seed):
    """The device-cut route gives the scores of the host-gather route, and the device kernel is handed a device array."""
    monkeypatch.setattr(_dcor_gpu, "dcor_backend", lambda m, k: "device")
    block, dev, y = _resample(seed=seed)
    want = _dcor_batch(block, y, n_sample=500, random_state=seed)
    seen = []
    real = _dcor_gpu.dcor_columns_gpu
    monkeypatch.setattr(_dcor_gpu, "dcor_columns_gpu", lambda xs, b: (seen.append(type(xs)), real(xs, b))[1])
    got = _dcor_batch(block, y, n_sample=500, random_state=seed, device_block=dev)
    assert seen == [cp.ndarray]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("seed", [0, 3])
def test_hsic_device_block_equals_host_gather(monkeypatch, seed):
    """The device-cut route gives the biased HSIC of the host-gather route, and the device twin is handed a device array."""
    monkeypatch.setattr(_hsic_gpu, "hsic_backend", lambda m, k: "device")
    block, dev, y = _resample(seed=seed)
    want = _hsic_batch(block, y, n_sample=400, random_state=seed)
    seen = []
    real = hsic_twin.hsic_biased_columns_dev
    monkeypatch.setattr(hsic_twin, "hsic_biased_columns_dev", lambda xs, lc, denom, **_kwargs: (seen.append(type(xs)), real(xs, lc, denom, **_kwargs))[1])
    got = _hsic_batch(block, y, n_sample=400, random_state=seed, device_block=dev)
    assert seen == [cp.ndarray]
    np.testing.assert_array_equal(got, want)


def test_hsic_twin_rejects_a_non_finite_device_input():
    """A non-finite device subsample is refused (``None``) as the host one is, so the caller falls back to the host kernels."""
    xs = cp.asarray(np.array([[0.0, 1.0, np.nan, 2.0], [1.0, 2.0, 3.0, 4.0]], dtype=np.float32))
    lc = np.eye(4) - 0.25
    assert hsic_twin.hsic_biased_columns_dev(xs, lc, 9.0) is None
