"""Device biased HSIC per column equals the host ``_hsic_biased_columns_njit`` (median bandwidth, centred y Gram), for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._orthogonal_hsic_fe import _hsic_biased_columns_njit
from mlframe.feature_selection.filters._orthogonal_hsic_fe_twin_gpu import hsic_biased_columns_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _centred_rbf(y: np.ndarray) -> np.ndarray:
    """The centred RBF Gram matrix of ``y`` at its median bandwidth."""
    d = np.abs(y[:, None] - y[None, :])
    s = np.median(d[np.triu_indices(y.size, 1)])
    K = np.exp(-d * d / (2 * s * s))
    H = np.eye(y.size) - np.ones((y.size, y.size)) / y.size
    return H @ K @ H


@pytest.mark.parametrize("seed", [0, 1])
def test_hsic_biased_columns_device_matches_host(seed):
    """``hsic_biased_columns_dev`` matches the host ``_hsic_biased_columns_njit`` column by column within 1e-9."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    m, k = 300, 6
    y = rng.standard_normal(m)
    Lc = _centred_rbf(y)
    X = rng.standard_normal((k, m)) * np.linspace(0.5, 3.0, k)[:, None]
    X[0] = y + 0.1 * rng.standard_normal(m)
    denom = float((m - 1) ** 2)
    out = np.empty(k)
    _hsic_biased_columns_njit(np.ascontiguousarray(X), Lc, denom, out)
    dev = hsic_biased_columns_dev(X, Lc, denom, "double")
    assert dev is not None
    max_err = float(np.max(np.abs(out - dev)))
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-9


def _host_scores(X, Lc, denom):
    """The host numba scores of the columns of ``X``, the oracle of the device twin."""
    out = np.empty(X.shape[0])
    _hsic_biased_columns_njit(np.ascontiguousarray(X), Lc, denom, out)
    return out


@pytest.mark.parametrize("m", [2, 3, 4, 5, 17, 64])
def test_bisected_bandwidth_matches_host_for_odd_and_even_pair_counts(m):
    """The pair count m(m-1)/2 is odd for m = 3 and even for m = 4, 5: the median rule (middle value, or mean of the two middle ones) holds for both, with a constant and a tied column."""
    _needs_gpu()
    rng = np.random.default_rng(m)
    y = rng.standard_normal(m)
    Lc = _centred_rbf(y) if m > 2 else np.array([[0.5, -0.5], [-0.5, 0.5]])
    X = rng.standard_normal((5, m))
    X[0] = 4.0
    X[1] = np.round(X[1])
    denom = float((m - 1) ** 2)
    dev = hsic_biased_columns_dev(X, Lc, denom, "double")
    np.testing.assert_allclose(dev, _host_scores(X, Lc, denom), atol=1e-12)


def test_default_criterion_dtype_ranks_the_columns_as_the_host_does():
    """The default value type is the criterion dtype (float32): the scores agree to its precision and the ranking of the columns is the host's."""
    _needs_gpu()
    rng = np.random.default_rng(3)
    m, k = 400, 40
    y = rng.standard_normal(m)
    Lc = _centred_rbf(y)
    X = rng.standard_normal((k, m)) * rng.uniform(0.5, 3.0, (k, 1))
    X[:8] += y * np.linspace(2.0, 0.2, 8)[:, None]
    denom = float((m - 1) ** 2)
    host = _host_scores(X, Lc, denom)
    dev = hsic_biased_columns_dev(X, Lc, denom)
    np.testing.assert_allclose(dev, host, rtol=1e-5, atol=1e-7)
    assert list(np.argsort(-dev)[:8]) == list(np.argsort(-host)[:8])


def test_column_blocks_equal_the_unblocked_run(monkeypatch):
    """A one-column block gives the scores of the whole matrix: the columns are independent."""
    _needs_gpu()
    import mlframe.feature_selection.filters._orthogonal_hsic_fe_twin_gpu as twin

    rng = np.random.default_rng(4)
    m, k = 120, 7
    Lc = _centred_rbf(rng.standard_normal(m))
    X = rng.standard_normal((k, m))
    whole = hsic_biased_columns_dev(X, Lc, 1.0, "double")
    monkeypatch.setattr(twin, "_BLOCK_BYTES", 1)
    np.testing.assert_array_equal(hsic_biased_columns_dev(X, Lc, 1.0, "double"), whole)


def test_pairsort_reference_form_still_matches_the_host():
    """The first device form (all pair distances sorted) is kept as the reference and agrees with the host."""
    _needs_gpu()
    from mlframe.feature_selection.filters._orthogonal_hsic_fe_twin_gpu import hsic_biased_columns_pairsort_dev

    rng = np.random.default_rng(5)
    m, k = 90, 4
    Lc = _centred_rbf(rng.standard_normal(m))
    X = rng.standard_normal((k, m))
    denom = float((m - 1) ** 2)
    np.testing.assert_allclose(hsic_biased_columns_pairsort_dev(X, Lc, denom), _host_scores(X, Lc, denom), atol=1e-9)
