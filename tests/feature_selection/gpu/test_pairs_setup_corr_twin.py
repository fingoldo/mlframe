"""Device absolute correlations of the warped pair products match the host ``_ac`` rule (``|corrcoef|``, 0 for a constant side) for two seeds; the max abs error is printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

import mlframe.feature_selection.filters._pairs_setup_corr_twin_gpu as twin


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _host_ac(u, yy):
    """``_prewarp_pair_synergy_gain``'s ``_ac``: |corrcoef| of ``u`` with ``yy``, 0.0 when either side is constant."""
    if float(np.std(u)) < 1e-12 or float(np.std(yy)) < 1e-12:
        return 0.0
    return abs(float(np.corrcoef(u, yy)[0, 1]))


def _case(seed, P=6, n=700):
    """Warped operands for P pairs (one operand constant, which must give 0) and a target."""
    rng = np.random.default_rng(seed)
    wa = rng.normal(size=(P, n))
    wb = np.sign(rng.normal(size=(P, n))) * np.abs(rng.normal(size=(P, n))) ** 0.5
    wa[1] = 0.0
    y = wa[0] * wb[0] + 0.5 * rng.normal(size=n)
    return wa, wb, y


@pytest.mark.parametrize("real", ["double", "float"])
@pytest.mark.parametrize("seed", [0, 1])
def test_pair_synergy_corr_device_matches_host(seed, real):
    """The device pair synergy correlations (product, and each side) match the host ``_ac`` rule within 1e-9 (double) or 1e-5 (float)."""
    _needs_gpu()
    wa, wb, y = _case(seed)
    dev = twin.pair_synergy_corr_dev(wa, wb, y, real=real)
    assert dev is not None
    host = np.array([[_host_ac(wa[p] * wb[p], y), _host_ac(wa[p], y), _host_ac(wb[p], y)] for p in range(wa.shape[0])])
    err = float(np.max(np.abs(dev - host)))
    print(f"pairs_setup corr twin seed={seed} real={real} max abs err={err:.3e}")
    assert err < (1e-9 if real == "double" else 1e-5)


def test_returns_none_without_cuda(monkeypatch):
    """With CUDA reported unavailable, ``pair_synergy_corr_dev`` returns None instead of launching a kernel."""
    monkeypatch.setattr(twin, "cuda_available_for_run", lambda: False)
    wa, wb, y = _case(0)
    assert twin.pair_synergy_corr_dev(wa, wb, y) is None
