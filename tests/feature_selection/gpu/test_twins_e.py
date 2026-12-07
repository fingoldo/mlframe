"""Device twins of the set-E host functions agree with the host functions on small random inputs (both REAL types)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from mlframe.feature_selection.filters._linear_probes import _logistic_loss_and_residual
from mlframe.feature_selection.filters._linear_probes_twin_gpu import logistic_loss_and_residual_dev
from tests._cuda_require import require_cuda_device

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("real,rtol", [("double", 1e-12), ("float", 1e-4)])
@pytest.mark.parametrize("n", [1, 257, 4000])
def test_logistic_loss_and_residual_twin_matches_host(real, rtol, n):
    """``logistic_loss_and_residual_dev`` matches the host loss and residual for sizes 1 to 4000, within the tolerance of its precision."""
    require_cuda_device()
    rng = np.random.default_rng(7 + n)
    z = rng.standard_normal(n) * 30.0
    y = rng.integers(0, 2, n).astype(np.int64)
    host_total, host_r = _logistic_loss_and_residual(z, y)
    dev_total, dev_r = logistic_loss_and_residual_dev(z, y, real=real)
    assert dev_total == pytest.approx(host_total, rel=max(rtol, 1e-10) * 10, abs=1e-6)
    np.testing.assert_allclose(cp.asnumpy(dev_r), host_r, rtol=rtol, atol=rtol)


def test_logistic_loss_twin_empty_input():
    """The device logistic loss on empty input returns a total of 0.0 and an empty residual."""
    require_cuda_device()
    total, r = logistic_loss_and_residual_dev(np.empty(0), np.empty(0, dtype=np.int64))
    assert total == 0.0
    assert r.shape == (0,)
