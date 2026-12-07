"""The device dCor and HSIC kernels take device-resident arrays (a stage whose block already lives on the GPU) and give the values they give for the same host arrays."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _dcor_gpu, _hsic_gpu

pytestmark = pytest.mark.skipif(not cp.cuda.is_available(), reason="no usable CUDA device")


def test_dcor_columns_device_input_equals_host_input():
    """dCor moments of device arrays equal those of the same host arrays."""
    rng = np.random.default_rng(0)
    k, m = 16, 400
    xs = rng.standard_normal((k, m))
    a = rng.standard_normal((m, m))
    b = a @ a.T
    b = b - b.mean()
    host = _dcor_gpu.dcor_columns_gpu(xs, b)
    dev = _dcor_gpu.dcor_columns_gpu(cp.asarray(xs), cp.asarray(b))
    assert host is not None and dev is not None
    assert np.allclose(host[0], dev[0]) and np.allclose(host[1], dev[1])


def test_hsic_columns_device_input_equals_host_input():
    """Biased HSIC of device arrays equals that of the same host arrays."""
    rng = np.random.default_rng(1)
    k, m = 10, 400
    xs = rng.standard_normal((k, m))
    a = rng.standard_normal((m, m))
    lg = a @ a.T
    lc = lg - lg.mean(0) - lg.mean(1)[:, None] + lg.mean()
    sig = np.abs(rng.standard_normal(k)) + 0.5
    denom = float(m - 1) ** 2
    host = _hsic_gpu.hsic_biased_columns_gpu(xs, lc, sig, denom)
    dev = _hsic_gpu.hsic_biased_columns_gpu(cp.asarray(xs), cp.asarray(lc), sig, denom)
    assert host is not None and dev is not None and np.allclose(host, dev)


def test_a_float32_host_block_goes_up_as_float32_and_gives_the_moments_of_its_widened_copy(monkeypatch):
    """The float32 columns cross the bus at four bytes a value and the moments equal those of the same values passed as double."""
    rng = np.random.default_rng(3)
    k, m = 12, 400
    xs = rng.standard_normal((k, m)).astype(np.float32)
    a = rng.standard_normal((m, m))
    b = a @ a.T
    b = b - b.mean()
    expected = _dcor_gpu.dcor_columns_gpu(xs.astype(np.float64), b)
    sizes = []
    real = cp.asarray

    def spy(arr, *args, **kw):
        """Record the dtype of every host float matrix that goes up."""
        if isinstance(arr, np.ndarray) and arr.shape == (k, m):
            sizes.append(arr.dtype)
        return real(arr, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    got = _dcor_gpu.dcor_columns_gpu(xs, b)
    assert expected is not None and got is not None
    assert sizes and all(d == np.float32 for d in sizes)
    assert np.array_equal(expected[0], got[0]) and np.array_equal(expected[1], got[1])
