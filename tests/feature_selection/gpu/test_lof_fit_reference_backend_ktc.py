"""The LOF reference-fit entry: host and device agree, the dispatcher keeps the host answer when the device declines, and ``_lof_fit_reference`` returns the entry's triple."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._cuda_probe import cuda_available

from mlframe.feature_selection.filters import _lof_fe as L
from mlframe.feature_selection.filters import _lof_fit_reference_ktc as K


def _ref(n=600, p=3, seed=0):
    """A normal reference matrix in the criterion dtype."""
    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    return np.random.default_rng(seed).standard_normal((n, p)).astype(_crit_np_dtype())


@pytest.mark.skipif(not cuda_available(), reason="no usable CUDA device")
def test_device_equals_host():
    """The device (lrd, k_distance) equals the host numpy pair to 1e-4 relative; skipped without a device."""
    pytest.importorskip("cupy")
    X = _ref()
    dev = K._dev(X, 20)
    assert dev is not None
    assert np.allclose(dev, K._host(X, 20), rtol=1e-4, atol=1e-6, equal_nan=True)


def test_dispatcher_keeps_the_host_answer_when_the_device_declines(monkeypatch):
    """A device that answers None leaves the host pair, with ``k_eff`` clamped to ``n - 1``."""
    X = _ref(n=15)
    monkeypatch.setattr(K, "_dev_fn", lambda *a: None)
    lrd, kd, k_eff = L._lof_fit_reference(X, 20)
    h = L._lof_fit_reference_host(X, 20)
    assert k_eff == h[2] == 14
    np.testing.assert_allclose(lrd, h[0], rtol=1e-6)
    np.testing.assert_allclose(kd, h[1], rtol=1e-6)
