"""Logistic Newton probe on the device: equals the host fit, and a design fed in several row blocks gives the resident fit."""

import numpy as np
import pytest
from mlframe.feature_selection.filters._cuda_probe import cuda_available

from mlframe.feature_selection.filters import _fe_accuracy_gate_newton as H
from mlframe.feature_selection.filters import _fe_accuracy_gate_newton_twin_gpu as D


def _device_or_skip() -> object:
    """CuPy with a usable device, else skip."""
    cp = pytest.importorskip("cupy")
    if not cuda_available():
        pytest.skip("no CUDA device")
    return cp


def _problem(n: int, p: int, seed: int = 0) -> tuple:
    """A normal design and 0/1 labels from a logistic model."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    return X, (X @ rng.standard_normal(p) + rng.logistic(size=n) > 0).astype(np.float64)


@pytest.mark.parametrize("n,p", [(3_000, 3), (6_000, 12)])
def test_device_equals_host(n, p):
    """Weights and intercept agree with the host kernel within solver tolerance."""
    cp = _device_or_skip()
    X, y = _problem(n, p)
    w_h, b_h = H.fit_logistic_ridge_newton(X, y, 1.0)
    w_d, b_d = D.fit_logistic_ridge_newton_dev(X, y, 1.0)
    np.testing.assert_allclose(cp.asnumpy(w_d), w_h, rtol=1e-5, atol=1e-7)
    assert b_d == pytest.approx(b_h, rel=1e-5, abs=1e-7)


@pytest.mark.parametrize("n_blocks_rows", [700, 1_500])
def test_row_blocks_equal_resident(monkeypatch, n_blocks_rows):
    """A byte budget that forces several row blocks gives the resident fit: the statistics and the trial objectives add over the blocks."""
    cp = _device_or_skip()
    X, y = _problem(4_000, 5)
    w1, b1 = D.fit_logistic_ridge_newton_dev(X, y, 1.0)
    monkeypatch.setattr(D, "_BLOCK_BYTES", (5 + 1 + 1) * 8 * n_blocks_rows + 8 * n_blocks_rows)
    w2, b2 = D.fit_logistic_ridge_newton_dev(X, y, 1.0)
    np.testing.assert_allclose(cp.asnumpy(w2), cp.asnumpy(w1), rtol=1e-9, atol=1e-11)
    assert b2 == pytest.approx(b1, rel=1e-9, abs=1e-11)


def test_resident_input_equals_host_input():
    """Device-resident arrays give the same fit as host arrays."""
    cp = _device_or_skip()
    X, y = _problem(2_000, 4)
    w1, b1 = D.fit_logistic_ridge_newton_dev(X, y, 1.0)
    w2, b2 = D.fit_logistic_ridge_newton_dev(cp.asarray(X), cp.asarray(y), 1.0)
    np.testing.assert_allclose(cp.asnumpy(w2), cp.asnumpy(w1), rtol=1e-12, atol=1e-12)
    assert b2 == pytest.approx(b1, rel=1e-12, abs=1e-12)


def test_residual_and_curvature_twin_agrees_to_rounding():
    """The NumPy twin bound under ``NUMBA_DISABLE_JIT=1`` gives the one-pass kernel's residual and curvature to the last bit or two: NumPy's
    vectorised exp and the scalar exp of the compiled loop may differ in the last bit (they did on the Linux CI runners)."""
    from mlframe.feature_selection.filters import _fe_accuracy_gate_newton as G

    rng = np.random.default_rng(4)
    z = rng.standard_normal(5003) * 4
    y = (rng.random(5003) < 0.4).astype(np.float64)
    r1, s1 = G._residual_and_curvature(z, y)
    r2, s2 = G._residual_and_curvature_np(z, y)
    np.testing.assert_allclose(r1, r2, rtol=0, atol=4 * np.finfo(np.float64).eps)  # mu in (0, 1): a few ulps of 1
    np.testing.assert_allclose(s1, s2, rtol=0, atol=4 * np.finfo(np.float64).eps)
