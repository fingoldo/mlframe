"""Device twins of the host numeric functions in the FILE SET B modules agree with the host on small random inputs."""

import numpy as np
import pytest
from mlframe.feature_selection.filters._cuda_probe import cuda_available

cupy = pytest.importorskip("cupy")

if not cuda_available():  # no CUDA runtime: the twins cannot run
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _fe_accuracy_gate_newton as host_newton
from mlframe.feature_selection.filters import _fe_accuracy_gate_newton_twin_gpu as dev_newton
from mlframe.feature_selection.filters import _fe_linear_explainability_twin_gpu as dev_linear
from mlframe.feature_selection.filters import _target_transform_search as host_search
from mlframe.feature_selection.filters import _target_transform_search_twin_gpu as dev_search


@pytest.mark.parametrize("real", ["double", "float"])
def test_mutual_information_twin_matches_host(real):
    """The device mutual information of two integer arrays matches the host ``_mutual_information`` within the tolerance of ``real``."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 7, size=2000).astype(np.int64)
    b = (a + rng.integers(0, 3, size=2000)).astype(np.int64)
    host = host_search._mutual_information(a, b)
    dev = dev_search._mutual_information_dev(cupy.asarray(a), cupy.asarray(b), real=real)
    tol = 1e-9 if real == "double" else 1e-5
    assert abs(dev - host) < tol


@pytest.mark.parametrize("real", ["double", "float"])
def test_logistic_newton_twin_matches_host(real):
    """The device ridge logistic Newton fit matches the host numpy fit in weights and intercept, within the tolerance of ``real``."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((500, 4))
    y = (X @ np.array([1.0, -0.5, 0.0, 0.25]) + 0.3 * rng.standard_normal(500) > 0).astype(np.float64)
    host = host_newton.fit_logistic_ridge_newton_numpy(X, y, C=1.0)
    dev = dev_newton.fit_logistic_ridge_newton_dev(cupy.asarray(X), cupy.asarray(y), C=1.0, real=real)
    assert host is not None and dev is not None
    w_host, b_host = host
    w_dev, b_dev = dev
    tol = 1e-6 if real == "double" else 1e-3
    assert np.allclose(cupy.asnumpy(w_dev), w_host, atol=tol)
    assert abs(b_dev - b_host) < tol


@pytest.mark.parametrize("real", ["double", "float"])
def test_normal_equations_twin_matches_host(real):
    """``linear_normal_equations_dev`` returns the Gram matrix ``X.T @ X`` and the vector ``X.T @ y``, within the tolerance of ``real``."""
    rng = np.random.default_rng(2)
    X = rng.standard_normal((300, 5))
    y = rng.standard_normal(300)
    gram, xty = dev_linear.linear_normal_equations_dev(cupy.asarray(X), cupy.asarray(y), real=real)
    tol = 1e-9 if real == "double" else 1e-3
    assert np.allclose(cupy.asnumpy(gram), X.T @ X, atol=tol * 300)
    assert np.allclose(cupy.asnumpy(xty), X.T @ y, atol=tol * 300)
