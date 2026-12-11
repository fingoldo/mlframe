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


def test_crit_routes_and_lowrank_solve_match_the_host_fit():
    """The float32 routes (v1, v2 from row- and column-major host input and from the device) give the host double fit's directions to float32 accuracy, and the
    low-rank solve equals scipy's generalized eigh on the same moments."""
    import numpy as np
    import pytest
    import scipy.linalg

    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _sliced_inverse_regression_ktc as S
    from mlframe.feature_selection.filters import _sliced_inverse_regression_fe_twin_gpu as T
    from mlframe.feature_selection.filters._cuda_probe import cuda_ok
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin

    if not cuda_ok(cp):
        pytest.skip("no usable CUDA device")
    r = np.random.default_rng(5)
    n, p = 20000, 40
    X = (r.standard_normal((n, p)) @ (np.eye(p) + 0.05 * r.standard_normal((p, p)))).astype(np.float32) + 3.0
    y = np.tanh(X[:, 0] - X[:, 1]) + 0.3 * r.standard_normal(n)
    lab = _quantile_bin(y, nbins=10)
    host = S._host(X, y, 10, 2, "t")
    for f, arg in ((T.sir_fit_dev_crit, X), (T.sir_fit_dev_crit_v2, X), (T.sir_fit_dev_crit_v2, np.asfortranarray(X)), (T.sir_fit_dev_crit_v2, cp.asarray(X))):
        got = S._stack(*(v.get() for v in f(arg, lab, 2, **({"chunk_rows": 3000} if f is T.sir_fit_dev_crit_v2 else {}))))
        np.testing.assert_allclose(got, host, rtol=0, atol=2e-4 * np.abs(host).max())
    Xd = X.astype(np.float64)
    m = Xd.mean(0)
    Sig = np.cov(Xd.T, bias=True)
    labs = np.unique(lab, return_inverse=True)[1]
    cnt = np.bincount(labs).astype(float)
    D = np.stack([Xd[labs == h].mean(0) for h in range(cnt.size)]) - m
    V = T.lowrank_directions(np, Sig, D, cnt / n, 2)
    Sr = Sig + 1e-8 * np.trace(Sig) / p * np.eye(p)
    _, vecs = scipy.linalg.eigh(D.T @ (D * (cnt / n)[:, None]), Sr)
    ref = vecs[:, ::-1][:, :2]
    for j in range(2):
        assert abs(abs(V[:, j] @ Sr @ ref[:, j]) - 1.0) < 1e-8
