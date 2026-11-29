"""The device sign-flip null of the interaction credit (float32) gives the host (float64) scores to a tolerance far below any decision margin, and the chooser honours its switch."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _unary_credit_null_gpu as G

cp = pytest.importorskip("cupy")


class _Design:
    """The arrays a partner design carries."""

    def __init__(self, n: int, rng: np.random.Generator, empty_form: bool) -> None:
        self.q0 = np.linalg.qr(rng.standard_normal((n, 12)))[0]
        self.blocks = [np.linalg.qr(rng.standard_normal((n, 9)))[0] for _ in range(6)]
        if empty_form:
            self.blocks[2] = np.empty((n, 0))
        r = rng.standard_normal(n)
        self.residual = r - self.q0 @ (self.q0.T @ r)


@pytest.mark.parametrize("empty_form", [False, True])
def test_device_null_scores_equal_the_host_scores(empty_form):
    """Same ``(forms, draws)`` matrix to 1e-4 absolute (float32), also with a form whose block has no column."""
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(0)
    d = _Design(4000, rng, empty_form)
    signs = rng.choice([-1.0, 1.0], size=(4000, 64))
    host = G.null_scores_host(d.residual, d.q0, d.blocks, signs)
    dev = G.null_scores_device(d, signs)
    assert dev.shape == host.shape == (6, 64)
    np.testing.assert_allclose(dev, host, rtol=2e-3, atol=1e-4)


@pytest.mark.parametrize("empty_form", [False, True])
def test_stacked_host_scores_equal_the_per_form_host_scores(empty_form):
    """The stacked-product host path equals the per-form reference to float64 rounding, also with an empty form block."""
    rng = np.random.default_rng(2)
    d = _Design(3000, rng, empty_form)
    signs = rng.choice([-1.0, 1.0], size=(3000, 40))
    np.testing.assert_allclose(G.null_scores_host_stacked(d, signs), G.null_scores_host(d.residual, d.q0, d.blocks, signs), rtol=1e-9, atol=1e-12)


def test_the_chooser_follows_its_switch(monkeypatch):
    """``MLFRAME_CREDIT_NULL_DEVICE=0`` keeps the host, ``=1`` takes the device (when the GPU is not globally disabled)."""
    monkeypatch.setenv("MLFRAME_CREDIT_NULL_DEVICE", "0")
    assert G.credit_null_device_chosen(10_000, 512) is False
    monkeypatch.setenv("MLFRAME_CREDIT_NULL_DEVICE", "1")
    from mlframe.feature_selection.filters._gpu_policy import gpu_globally_disabled

    assert G.credit_null_device_chosen(10_000, 512) is (not gpu_globally_disabled())


def test_dispatch_falls_back_to_the_host_when_the_device_raises(monkeypatch):
    """A device failure leaves the host answer (equal to the host reference)."""
    rng = np.random.default_rng(1)
    d = _Design(2000, rng, False)
    signs = rng.choice([-1.0, 1.0], size=(2000, 16))
    monkeypatch.setattr(G, "credit_null_device_chosen", lambda n, k: True)
    monkeypatch.setattr(G, "_fits_device", lambda design, k: (_ for _ in ()).throw(RuntimeError("no card")))
    np.testing.assert_allclose(G.null_scores_dispatch(d, signs), G.null_scores_host(d.residual, d.q0, d.blocks, signs), rtol=1e-9, atol=1e-12)
