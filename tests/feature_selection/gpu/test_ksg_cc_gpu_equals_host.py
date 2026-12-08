"""The device KSG (x strips with y windows for the k-th radius, binary searches for the marginal counts) equals the host kernel column for column."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _ksg_cc_fast as K
from mlframe.feature_selection.filters._ksg_cc_gpu import mi_cc_columns_gpu
from mlframe.feature_selection.filters._numba_utils import _psi_table


@pytest.mark.parametrize("n,p,k", [(3000, 7, 3), (20000, 5, 3), (5000, 4, 5), (130, 3, 3)])
@pytest.mark.parametrize("kind", ["normal", "heavy", "ties"])
def test_device_ksg_equals_host(n, p, k, kind):
    """Gaussian, heavy-tailed and tied (rounded) columns, a strip-width multiple and not: the MI equals the host to rounding of the digamma sums."""
    rng = np.random.default_rng(n + p + k)
    X = rng.standard_normal((n, p))
    if kind == "heavy":
        X = rng.standard_cauchy((n, p))
    if kind == "ties":
        X = np.round(X, 1)
    y = X[:, 0] ** 2 + 0.3 * X[:, -1] + rng.standard_normal(n)
    X = X / X.std(axis=0) + 1e-10 * rng.standard_normal((n, p))
    y = y / y.std() + 1e-10 * rng.standard_normal(n)
    X = np.ascontiguousarray(X)
    host = np.asarray(K._mi_cc_columns(X, y, k))
    dev = mi_cc_columns_gpu(X, y, k, np.asarray(_psi_table(n)), real=np.float64)  # Intentional float64: the double build equals the host kernel
    assert np.allclose(dev, host, rtol=0, atol=1e-10)


def test_dispatch_takes_the_device_for_a_large_block_and_matches(monkeypatch):
    """The public entry routes a 30000 x 8 block to the device and returns the host answer; ``MLFRAME_KSG_GPU=0`` keeps the host."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((30000, 8))
    y = X[:, 0] + rng.standard_normal(30000)
    monkeypatch.setenv("MLFRAME_KSG_GPU_DTYPE", "float64")
    dev = K.ksg_mi_continuous_target(X, y, n_neighbors=3, random_state=0)
    monkeypatch.setenv("MLFRAME_KSG_GPU", "0")
    host = K.ksg_mi_continuous_target(X, y, n_neighbors=3, random_state=0)
    assert np.allclose(dev, host, rtol=0, atol=1e-10)


def test_crit_dtype_build_keeps_the_ranking_on_continuous_columns():
    """The float32 build (the crit dtype default; whole-MRMR fits at 100000 x 100 and 60000 x 60 selected the same features with it) gives the MI of continuous columns to 1e-4 and the same order."""
    rng = np.random.default_rng(5)
    n, p = 20000, 12
    X = rng.standard_normal((n, p))
    y = sum((j + 1) * 0.1 * X[:, j] for j in range(p)) + rng.standard_normal(n)
    X = np.ascontiguousarray(X / X.std(axis=0) + 1e-10 * rng.standard_normal((n, p)))
    y = y / y.std() + 1e-10 * rng.standard_normal(n)
    host = np.asarray(K._mi_cc_columns(X, y, 3))
    f32 = mi_cc_columns_gpu(X, y, 3, np.asarray(_psi_table(n)), real=np.float32)
    assert np.allclose(f32, host, rtol=0, atol=1e-4)
    assert np.array_equal(np.argsort(-f32), np.argsort(-host))


def test_continuous_ksg_sorts_go_through_the_guarded_wrappers(monkeypatch):
    """The three sorts of the continuous-target KSG run through ``device_argsort`` / ``device_sort`` (a short pool raises instead of thrust aborting the process)."""
    import mlframe.feature_selection.filters._ksg_cc_gpu as mod

    seen = []
    real_a, real_s = mod.device_argsort, mod.device_sort
    monkeypatch.setattr(mod, "device_argsort", lambda *a, **k: seen.append("argsort") or real_a(*a, **k))
    monkeypatch.setattr(mod, "device_sort", lambda *a, **k: seen.append("sort") or real_s(*a, **k))
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 3)).astype(np.float32)
    y = (X[:, 0] + 0.2 * rng.standard_normal(600)).astype(np.float32)
    mod.mi_cc_columns_gpu(X, y, 3, _psi_table(700))
    assert seen.count("argsort") == 2 and seen.count("sort") == 1


def test_the_cache_verdict_decides_the_device_route_and_the_cell_bound_is_the_fallback(monkeypatch):
    """``_device_wanted`` follows the swept ``ksg_cc_backend`` verdict; without an entry the fixed cell bound answers."""
    from mlframe.feature_selection.filters import _ksg_cc_fast as fast

    class _Spec:
        """A cache entry that answers a fixed side."""

        def __init__(self, side):
            """Remember the side."""
            self.side = side

        def choose(self, **_dims):
            """The fixed side."""
            return self.side

    monkeypatch.setattr(fast, "_SPEC", _Spec("device"))
    assert fast._device_wanted(10) is True
    monkeypatch.setattr(fast, "_SPEC", _Spec("host"))
    assert fast._device_wanted(10**9) is False
    monkeypatch.setattr(fast, "_SPEC", None)
    assert fast._device_wanted(fast.KSG_GPU_MIN_CELLS) is True and fast._device_wanted(fast.KSG_GPU_MIN_CELLS - 1) is False
