"""Probe ridge: the njit normal equations equal the BLAS form, and the device fit (split kernel, serial kernel, row blocks, resident input) equals the host fit."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_probe_ridge as R
from mlframe.feature_selection.filters import _fe_probe_ridge_twin_gpu as D


def _problem(n: int, p: int, seed: int = 0) -> tuple:
    """Normal columns with an offset and a noisy linear target."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)) + 3.0
    return X, X @ rng.standard_normal(p) + rng.standard_normal(n)


@pytest.mark.parametrize("n,p,t", [(500, 1, 1), (30_001, 8, 1), (4_000, 16, 3), (900, 24, 2)])
def test_njit_normal_equations_equal_blas(n, p, t):
    """Gram, right-hand side and the two means agree with the BLAS formulas to round-off."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((n, p)) + 5.0
    T = rng.standard_normal((n, t))
    gram, rhs, xm, ym = R._centred_normal_equations_njit(A, T, 8)
    Ac = A - A.mean(axis=0)
    np.testing.assert_allclose(gram, Ac.T @ Ac, rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(rhs, Ac.T @ (T - T.mean(axis=0)), rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(xm, A.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(ym, T.mean(axis=0), rtol=1e-12)


@pytest.mark.parametrize("p", [3, 40])
def test_fit_equals_blas_route(monkeypatch, p):
    """``fit_ridge_closed_form`` gives the same weights and intercept on the njit route and on the BLAS route, for one target and several."""
    X, y = _problem(2_000, p)
    monkeypatch.setattr(R, "NJIT_MAX_COLUMNS", 64)
    w1, b1 = R.fit_ridge_closed_form(X, y, 1.0)
    W1, B1 = R.fit_ridge_closed_form_multi(X, np.stack([y, 2 * y], axis=1), 1.0)
    monkeypatch.setattr(R, "NJIT_MAX_COLUMNS", 0)
    w2, b2 = R.fit_ridge_closed_form(X, y, 1.0)
    W2, B2 = R.fit_ridge_closed_form_multi(X, np.stack([y, 2 * y], axis=1), 1.0)
    np.testing.assert_allclose(w1, w2, rtol=1e-8, atol=1e-10)
    assert b1 == pytest.approx(b2, rel=1e-8, abs=1e-10)
    np.testing.assert_allclose(W1, W2, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(B1, B2, rtol=1e-8, atol=1e-10)


def _device_or_skip() -> object:
    """CuPy with a usable device, else skip."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")
    return cp


@pytest.mark.parametrize("variant", ["split", "serial"])
@pytest.mark.parametrize("n,p", [(3_000, 4), (5_000, 16)])
def test_device_fit_equals_host(variant, n, p):
    """Both device kernels give the host's weights and intercept."""
    cp = _device_or_skip()
    X, y = _problem(n, p)
    w_h, b_h = R.fit_ridge_closed_form(X, y, 1.0)
    w_d, b_d = D.fit_ridge_closed_form_dev(X, y, 1.0, "double", variant)
    np.testing.assert_allclose(cp.asnumpy(w_d), w_h, rtol=1e-6, atol=1e-8)
    assert b_d == pytest.approx(b_h, rel=1e-6, abs=1e-8)


def test_device_row_blocks_equal_one_block(monkeypatch):
    """A byte budget that forces several row blocks gives the one-block fit, also when the serial kernel is asked for."""
    cp = _device_or_skip()
    X, y = _problem(4_000, 6)
    w1, b1 = D.fit_ridge_closed_form_dev(X, y, 1.0)
    monkeypatch.setattr(D, "_BLOCK_BYTES", 7 * 8 * 600)
    w2, b2 = D.fit_ridge_closed_form_dev(X, y, 1.0, "double", "serial")
    np.testing.assert_allclose(cp.asnumpy(w2), cp.asnumpy(w1), rtol=1e-9, atol=1e-11)
    assert b2 == pytest.approx(b1, rel=1e-9, abs=1e-11)


def test_device_accepts_resident_and_one_dimensional_input():
    """Device-resident arrays and a one-column ``X`` of rank one give the same fit as host arrays."""
    cp = _device_or_skip()
    X, y = _problem(2_500, 5)
    w1, b1 = D.fit_ridge_closed_form_dev(X, y, 1.0)
    w2, b2 = D.fit_ridge_closed_form_dev(cp.asarray(X), cp.asarray(y), 1.0)
    np.testing.assert_allclose(cp.asnumpy(w2), cp.asnumpy(w1), rtol=1e-12, atol=1e-12)
    assert b2 == pytest.approx(b1, rel=1e-12, abs=1e-12)
    x1 = X[:, 0]
    w3, b3 = D.fit_ridge_closed_form_dev(x1, y, 1.0)
    w4, b4 = R.fit_ridge_closed_form(x1[:, None], y, 1.0)
    np.testing.assert_allclose(cp.asnumpy(w3), w4, rtol=1e-6, atol=1e-8)
    assert b3 == pytest.approx(b4, rel=1e-6, abs=1e-8)


def test_device_fit_with_large_offset_and_blocks(monkeypatch):
    """Columns far from zero in several row blocks: the pivoted single pass still gives the host's fit (the pivot is the first block's mean, the correction is exact)."""
    cp = _device_or_skip()
    rng = np.random.default_rng(4)
    X = rng.standard_normal((6_000, 5)) + 1e5
    y = X @ rng.standard_normal(5) + rng.standard_normal(6_000)
    w_h, b_h = R.fit_ridge_closed_form(X, y, 1.0)
    monkeypatch.setattr(D, "_BLOCK_BYTES", 6 * 8 * 900)
    w_d, b_d = D.fit_ridge_closed_form_dev(X, y, 1.0)
    np.testing.assert_allclose(cp.asnumpy(w_d), w_h, rtol=1e-5, atol=1e-7)
    assert b_d == pytest.approx(b_h, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("variant", ["split", "serial"])
@pytest.mark.parametrize("n,p", [(3_000, 4), (5_000, 16)])
def test_float32_design_is_carried_as_float32_and_equals_host(monkeypatch, variant, n, p):
    """A float32 design goes up as float32 (``real="auto"``) with a float64 target, and the fit equals the host fit of the same float32 values."""
    cp = _device_or_skip()
    X, y = _problem(n, p)
    X32 = X.astype(np.float32)
    uploaded: list = []
    real_asarray = cp.asarray

    def spy(a, *args, **kw):
        """Record the dtype each upload asks for, then upload."""
        uploaded.append(np.dtype(kw.get("dtype", getattr(a, "dtype", None))).name)
        return real_asarray(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    got = D.fit_ridge_closed_form_dev(X32, y, 1.0, variant=variant)
    monkeypatch.undo()
    assert uploaded[:2] == ["float32", "float64"]
    ref = R.fit_ridge_closed_form(X32, y, 1.0)
    np.testing.assert_allclose(cp.asnumpy(got[0]), ref[0], rtol=1e-6, atol=1e-9)
    assert got[1] == pytest.approx(ref[1], rel=1e-6, abs=1e-9)
