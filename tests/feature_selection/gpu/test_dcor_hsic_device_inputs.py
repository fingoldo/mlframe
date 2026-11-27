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
