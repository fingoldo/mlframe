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
