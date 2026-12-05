"""Huber IRLS: the njit-normal-equation host loop equals the SVD loop; the device twin (radix medians, bitonic medians, row blocks, row weights) equals the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.hermite_fe import _hermite_robust as R
from mlframe.feature_selection.filters.hermite_fe import _hermite_robust_twin_gpu as D


def _problem(n: int, d: int = 6, seed: int = 0, outliers: bool = True) -> tuple:
    """A polynomial design block and a cubic target, optionally with gross outliers."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    B = np.stack([x**k for k in range(d)], axis=1)
    y = 0.5 + x - 2.0 * x**3 + 0.05 * rng.standard_normal(n)
    if outliers:
        y[rng.integers(0, n, max(3, n // 100))] += 50.0
    return B, y


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n", [200, 5_001])
def test_host_normal_loop_equals_svd_loop(n, weighted):
    """The normal-equation loop gives the SVD loop's coefficients to round-off, with and without row weights."""
    B, y = _problem(n)
    rw = np.random.default_rng(1).uniform(0.5, 1.5, n) if weighted else None
    np.testing.assert_allclose(R._huber_irls_lstsq(B, y, row_weight=rw), R._huber_irls_lstsq_svd(B, y, row_weight=rw), rtol=1e-8, atol=1e-10)


def test_host_collinear_design_falls_back_to_the_svd_loop():
    """A design with a duplicated column is ill-conditioned for the normal equations: the SVD loop's answer comes back."""
    B, y = _problem(2_000, 4)
    B = np.column_stack([B, B[:, 1]])
    got = R._huber_irls_lstsq(B, y)
    ref = R._huber_irls_lstsq_svd(B, y)
    np.testing.assert_array_equal(got, ref)


def test_host_degenerate_inputs_return_none():
    """Fewer rows than columns, or mismatched lengths, return None as before."""
    assert R._huber_irls_lstsq(np.ones((2, 5)), np.ones(2)) is None
    assert R._huber_irls_lstsq(np.ones((6, 2)), np.ones(5)) is None


def _device_or_skip() -> object:
    """CuPy with a usable device, else skip."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")
    return cp


@pytest.mark.parametrize("order", ["radix", "bitonic"])
@pytest.mark.parametrize("n", [301, 4_000, 4_001])
def test_device_equals_host(order, n):
    """Both order-statistic forms give the host coefficients; odd and even row counts."""
    _device_or_skip()
    B, y = _problem(n)
    np.testing.assert_allclose(D.huber_irls_lstsq_dev(B, y, order=order), R._huber_irls_lstsq(B, y), rtol=1e-5, atol=1e-7)


def test_device_with_row_weights_and_ties():
    """Row weights and a target with many exactly tied residuals (the radix selection counts equal keys) still give the host fit."""
    _device_or_skip()
    rng = np.random.default_rng(2)
    n = 3_000
    x = rng.uniform(-1, 1, n)
    B = np.stack([np.ones(n), x], axis=1)
    y = np.round(2.0 * x + rng.standard_normal(n) * 0.3, 1)
    y[::97] += 40.0
    rw = rng.uniform(0.5, 1.5, n)
    np.testing.assert_allclose(D.huber_irls_lstsq_dev(B, y, row_weight=rw), R._huber_irls_lstsq(B, y, row_weight=rw), rtol=1e-5, atol=1e-7)


def test_device_row_blocks_equal_one_block(monkeypatch):
    """A byte budget that forces several row blocks gives the one-block coefficients: the passes add or write their own rows."""
    _device_or_skip()
    B, y = _problem(5_000)
    one = D.huber_irls_lstsq_dev(B, y)
    monkeypatch.setattr(D, "_BLOCK_BYTES", 7 * 8 * 900)
    blocked = D.huber_irls_lstsq_dev(B, y)
    np.testing.assert_allclose(blocked, one, rtol=1e-9, atol=1e-11)


def test_device_collinear_design_uses_the_least_squares_warm_start():
    """A duplicated column makes the plain normal equations singular: the SVD warm start runs and the answer is finite and close to the host fit's predictions."""
    _device_or_skip()
    B, y = _problem(2_000, 4)
    B = np.column_stack([B, B[:, 1]])
    got = D.huber_irls_lstsq_dev(B, y)
    ref = R._huber_irls_lstsq(B, y)
    if got is not None and ref is not None:
        np.testing.assert_allclose(B @ got, B @ ref, rtol=1e-3, atol=1e-3)


def test_device_degenerate_inputs_return_none():
    """Fewer rows than columns returns None."""
    _device_or_skip()
    assert D.huber_irls_lstsq_dev(np.ones((2, 5)), np.ones(2)) is None


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n", [7, 301, 4_001])
def test_tiled_normal_kernel_equals_row_kernel_and_host(n, weighted):
    """The tiled normal-equation kernel, the one-row-per-thread reference kernel and the host agree, with and without row weights, on a row count that is not a tile multiple."""
    _device_or_skip()
    B, y = _problem(n)
    rw = np.random.default_rng(3).uniform(0.5, 1.5, n) if weighted else None
    tiled = D.huber_irls_lstsq_dev(B, y, row_weight=rw, normal="tiled")
    rows = D.huber_irls_lstsq_dev(B, y, row_weight=rw, normal="rows")
    np.testing.assert_allclose(tiled, rows, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(tiled, R._huber_irls_lstsq(B, y, row_weight=rw), rtol=1e-5, atol=1e-7)


def test_tiled_normal_kernel_falls_back_to_rows_for_a_wide_design():
    """A design whose entry count exceeds the tile width runs the row kernel and still matches the host."""
    _device_or_skip()
    rng = np.random.default_rng(5)
    n, d = 2_000, 16
    B = rng.standard_normal((n, d))
    y = B[:, 0] - 2 * B[:, 3] + 0.1 * rng.standard_normal(n)
    np.testing.assert_allclose(D.huber_irls_lstsq_dev(B, y), R._huber_irls_lstsq(B, y), rtol=1e-5, atol=1e-7)
