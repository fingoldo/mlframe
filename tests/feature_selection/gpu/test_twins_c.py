"""Parity of the C-set GPU twins against their host functions on small random inputs."""

import numpy as np
import pytest

cupy = pytest.importorskip("cupy")


def _cuda_usable() -> bool:
    """True when CuPy reports at least one CUDA device; False if the query raises."""
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_usable(), reason="no CUDA device")


def test_huber_irls_twin_matches_host():
    """``huber_irls_lstsq_dev`` matches the host ``_huber_irls_lstsq`` on design data with 12 gross outliers, within 1e-6."""
    from mlframe.feature_selection.filters.hermite_fe._hermite_robust import _huber_irls_lstsq
    from mlframe.feature_selection.filters.hermite_fe._hermite_robust_twin_gpu import huber_irls_lstsq_dev

    rng = np.random.default_rng(7)
    n, d = 400, 4
    B = rng.standard_normal((n, d))
    coef_true = np.array([1.0, -2.0, 0.5, 0.25])
    y = B @ coef_true + 0.05 * rng.standard_normal(n)
    y[:12] += 25.0  # outliers
    host = _huber_irls_lstsq(B, y)
    dev = huber_irls_lstsq_dev(B, y)
    assert host is not None and dev is not None
    np.testing.assert_allclose(dev, host, rtol=1e-6, atol=1e-6)


def test_huber_irls_twin_row_weight_matches_host():
    """``huber_irls_lstsq_dev`` matches the host ``_huber_irls_lstsq`` when per-row weights are passed, within 1e-6."""
    from mlframe.feature_selection.filters.hermite_fe._hermite_robust import _huber_irls_lstsq
    from mlframe.feature_selection.filters.hermite_fe._hermite_robust_twin_gpu import huber_irls_lstsq_dev

    rng = np.random.default_rng(11)
    n, d = 300, 3
    B = rng.standard_normal((n, d))
    y = B @ np.array([0.5, 1.0, -1.0]) + 0.1 * rng.standard_normal(n)
    w = rng.uniform(0.5, 1.5, n)
    host = _huber_irls_lstsq(B, y, row_weight=w)
    dev = huber_irls_lstsq_dev(B, y, row_weight=w)
    assert host is not None and dev is not None
    np.testing.assert_allclose(dev, host, rtol=1e-6, atol=1e-6)


def test_plain_null_maxima_twin_matches_host():
    """``plain_null_maxima_dev`` matches the host ``_plain_null_maxima`` on random categorical candidates with seed 1234, within 1e-10 relative."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fallback_maxt import _plain_null_maxima
    from mlframe.feature_selection.filters._mrmr_fit_impl._fallback_maxt_twin_gpu import plain_null_maxima_dev

    rng = np.random.default_rng(3)
    n, k, n_y = 500, 4, 3
    n_x = np.array([4, 3, 5, 2], dtype=np.int64)
    cand = np.stack([rng.integers(0, n_x[j], n) for j in range(k)]).astype(np.int64)
    y = rng.integers(0, n_y, n).astype(np.int64)
    host = _plain_null_maxima(cand, n_x, y, n_y, 1234, 50)
    dev = plain_null_maxima_dev(cand, n_x, y, n_y, 1234, 50)
    np.testing.assert_allclose(dev, host, rtol=1e-10, atol=1e-12)
