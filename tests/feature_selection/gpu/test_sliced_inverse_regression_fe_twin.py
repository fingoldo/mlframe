"""Parity of ``_sliced_inverse_regression_fe_twin_gpu.sir_fit_dev`` with the host ``_sir_fit`` (subspace parity, signs free; two seeds)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _sliced_inverse_regression_fe as host
from mlframe.feature_selection.filters import _sliced_inverse_regression_fe_twin_gpu as dev
from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin


def _cuda_ok() -> bool:
    """Return True when cupy reports at least one CUDA device, False when the query fails or finds none."""
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() >= 1
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_ok(), reason="no CUDA device")


@pytest.mark.parametrize("seed", [0, 1])
def test_sir_fit_device_matches_host_subspace(seed):
    """Device SIR fit on a nonlinear single-index model returns the same directions subspace as the host _sir_fit."""
    rng = np.random.default_rng(seed)
    n, p = 4000, 6
    X = rng.normal(size=(n, p))
    beta = rng.normal(size=p)
    y = np.tanh(X @ beta) + 0.1 * rng.normal(size=n)
    ref = host._sir_fit(X, y, n_slices=8, n_directions=2, caller="test")
    assert ref is not None
    slice_ids = _quantile_bin(y, nbins=8)
    got = dev.sir_fit_dev(X, slice_ids, n_directions=2)
    assert got is not None
    x_mean_d, V_d = got
    x_mean_h, V_h = ref
    err_mean = float(np.max(np.abs(x_mean_d.get() - x_mean_h)))
    assert err_mean < 1e-5, err_mean
    V_d = V_d.get()
    for k in range(V_h.shape[1]):
        cos = abs(float(np.dot(V_d[:, k], V_h[:, k]))) / (np.linalg.norm(V_d[:, k]) * np.linalg.norm(V_h[:, k]))
        assert cos > 1 - 1e-4, (k, cos)


def test_sir_fit_device_single_slice_returns_none():
    """sir_fit_dev returns None when all rows fall into a single slice."""
    X = np.random.default_rng(0).normal(size=(200, 3))
    assert dev.sir_fit_dev(X, np.zeros(200, dtype=np.int64), n_directions=1) is None


def _problem(n: int, p: int, seed: int = 0) -> tuple:
    """Correlated columns, a single-index target and its slice labels."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p)) @ (np.eye(p) + 0.3 * rng.normal(size=(p, p)))
    y = np.tanh(X @ np.linspace(1.0, 0.2, p)) + 0.3 * rng.normal(size=n)
    return X, y, _quantile_bin(y, nbins=10)


def _subspace_cos(a: np.ndarray, b: np.ndarray) -> float:
    """Absolute cosine between two direction vectors."""
    return abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b))


@pytest.mark.parametrize("passes", ["chunked", "serial"])
@pytest.mark.parametrize("n,p", [(3_000, 5), (6_000, 12)])
def test_both_kernel_forms_match_host(passes, n, p):
    """The chunked grouped-sum kernels and the earlier serial kernels both give the host's mean and first direction."""
    X, y, slice_ids = _problem(n, p)
    x_mean_h, V_h = host._sir_fit(X, y, n_slices=10, n_directions=1, caller="test")
    x_mean_d, V_d = dev.sir_fit_dev(X, slice_ids, 1, "double", passes)
    np.testing.assert_allclose(x_mean_d.get(), x_mean_h, atol=1e-5)
    assert _subspace_cos(V_d.get()[:, 0], V_h[:, 0]) > 1 - 1e-4


def test_row_blocks_equal_one_block(monkeypatch):
    """A byte budget that forces several row blocks gives the same moments: the sums add over blocks."""
    X, _, slice_ids = _problem(4_000, 6)
    m1, V1 = dev.sir_fit_dev(X, slice_ids, 1)
    monkeypatch.setattr(dev, "_BLOCK_BYTES", 6 * 8 * 700)
    m2, V2 = dev.sir_fit_dev(X, slice_ids, 1)
    np.testing.assert_allclose(m2.get(), m1.get(), rtol=1e-12, atol=1e-12)
    assert _subspace_cos(V2.get()[:, 0], V1.get()[:, 0]) > 1 - 1e-9


def test_resident_input_equals_host_input():
    """A device-resident ``X`` gives the same fit as a host array."""
    import cupy as cp

    X, _, slice_ids = _problem(2_500, 6)
    m1, V1 = dev.sir_fit_dev(X, slice_ids, 1)
    m2, V2 = dev.sir_fit_dev(cp.asarray(X), slice_ids, 1)
    np.testing.assert_allclose(m2.get(), m1.get(), rtol=1e-12, atol=1e-12)
    assert _subspace_cos(V2.get()[:, 0], V1.get()[:, 0]) > 1 - 1e-9
