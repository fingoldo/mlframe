"""The device twins of the parametric transforms of the link search agree with the host functions on every family and grid."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._target_transform_ll import _PARAMETRIC, _SINH_ARG_MAX, _param_forward, _param_logjac
from mlframe.feature_selection.filters._target_transform_ll_gpu import param_forward_logjac_dev


def test_kernel_constant_is_the_host_clip_bound():
    """The kernel source writes the sinh clip bound inline: it must stay the host's ``_SINH_ARG_MAX``."""
    from mlframe.feature_selection.filters._target_transform_ll_gpu import _SRC

    assert _SINH_ARG_MAX == 30.0
    assert "{REAL}(30.0)" in _SRC


@pytest.mark.parametrize("real,rtol", [("double", 1e-10), ("float", 1e-4)])
@pytest.mark.parametrize("name", _PARAMETRIC)
@pytest.mark.parametrize("scale", [1.0, 3.5])
def test_device_forward_and_logjac_match_the_host(name, scale, real, rtol):
    """The fused launch agrees with the host transform and log-Jacobian on a grid that includes lambda 0 and the near-zero limit, for each family, scale and REAL type."""
    rng = np.random.default_rng(7)
    y = rng.standard_normal(500) * 4.0
    if name == "box_cox":
        y = np.abs(y) + 0.1
    lam = np.array([-1.0, -0.5, 0.0, 1e-9, 0.5, 1.0, 2.0])
    host_f = _param_forward(name, y, lam, scale)
    host_j = _param_logjac(name, y, lam, scale)
    dev_f, dev_j = (cp.asnumpy(a) for a in param_forward_logjac_dev(name, cp.asarray(y), cp.asarray(lam), scale, real=real))
    np.testing.assert_allclose(dev_f, host_f, rtol=rtol, atol=rtol * 1e-2, equal_nan=True)
    np.testing.assert_allclose(dev_j, host_j, rtol=rtol, atol=rtol * 1e-2, equal_nan=True)
