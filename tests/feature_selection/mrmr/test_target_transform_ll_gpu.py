"""The device twins of the parametric transforms of the link search agree with the host functions on every family and grid."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._target_transform_ll import _PARAMETRIC, _SINH_ARG_MAX, _param_forward, _param_logjac
from mlframe.feature_selection.filters._target_transform_ll_gpu import param_forward_logjac_dev


def test_kernel_constant_is_the_host_clip_bound():
    """The kernel source writes the sinh clip bound inline: it must stay the host's ``_SINH_ARG_MAX``."""
    from mlframe.feature_selection.filters._target_transform_ll_gpu import _SRC

    assert _SINH_ARG_MAX == 30.0
    assert "{REAL}(30.0)" in _SRC


@pytest.mark.parametrize("real,rtol", [("double", 1e-10), ("float", 1e-4)])
@pytest.mark.parametrize("name", _PARAMETRIC)
@pytest.mark.parametrize("scale", [1.0, 3.5])
def test_device_forward_and_logjac_match_the_host(name, scale, real, rtol):
    """The fused launch agrees with the host transform and log-Jacobian on a grid that includes lambda 0 and the near-zero limit, for each family, scale and REAL type."""
    rng = np.random.default_rng(7)
    y = rng.standard_normal(500) * 4.0
    if name == "box_cox":
        y = np.abs(y) + 0.1
    lam = np.array([-1.0, -0.5, 0.0, 1e-9, 0.5, 1.0, 2.0])
    host_f = _param_forward(name, y, lam, scale)
    host_j = _param_logjac(name, y, lam, scale)
    dev_f, dev_j = (cp.asnumpy(a) for a in param_forward_logjac_dev(name, cp.asarray(y), cp.asarray(lam), scale, real=real))
    np.testing.assert_allclose(dev_f, host_f, rtol=rtol, atol=rtol * 1e-2, equal_nan=True)
    np.testing.assert_allclose(dev_j, host_j, rtol=rtol, atol=rtol * 1e-2, equal_nan=True)


@pytest.mark.parametrize("module_name, function_name", [
    ("mlframe.feature_selection.filters._target_transform_ll_gpu", "param_forward_logjac"),
    ("mlframe.feature_selection.filters._unary_form_apply_gpu", "unary_forms"),
])
def test_kernel_cache_compiles_once_per_real_type_and_resets_with_its_dict(monkeypatch, module_name, function_name):
    """The per-type module cache compiles each real type once, and a fresh ``_MODULES_BY_REAL`` (a test's reset) forces a recompile."""
    import importlib

    mod = importlib.import_module(module_name)
    compiled: list[str] = []

    class _FakeRawModule:
        """Stands in for ``cupy.RawModule``: records each compilation by the function it returns."""

        def __init__(self, code: str, options: tuple = ()) -> None:
            """Keep the source; compilation happens only when a function is requested."""
            self.code = code

        def get_function(self, name: str) -> str:
            """Record the compilation and return the function's name as the kernel handle."""
            compiled.append(name)
            return name

    class _FakeCupy:
        """A ``cupy`` namespace holding only the fake module class."""

        RawModule = _FakeRawModule

    monkeypatch.setattr(mod, "_MODULES_BY_REAL", {})
    assert mod._kernel(_FakeCupy, "double") == f"{function_name}_double"
    assert mod._kernel(_FakeCupy, "double") == f"{function_name}_double"
    assert compiled == [f"{function_name}_double"], "a second call for the same real type must reuse the compiled module"
    monkeypatch.setattr(mod, "_MODULES_BY_REAL", {})
    mod._kernel(_FakeCupy, "double")
    assert len(compiled) == 2, "a reset cache must recompile"


def test_device_grid_search_keeps_the_tables_resident_and_decides_as_the_host(monkeypatch):
    """With the grid on the device the tables are not copied back (only the per-lambda likelihoods cross), and the search with its null
    replicates picks the same transforms, lambdas and p-value as the host grid."""
    from mlframe.feature_selection.filters import _target_transform_ll as T
    from mlframe.feature_selection.filters._gpu_strict_fe import residency_audit

    rng = np.random.default_rng(0)
    n = 4000
    X = rng.standard_normal((n, 3))
    y = np.exp(0.5 * X[:, 0] + 0.3 * X[:, 1] + 0.2 * rng.standard_normal(n))
    monkeypatch.setenv("MLFRAME_TT_GRID_DEVICE", "0")
    host = T.analyse_target_transforms(X, y, seed=1, n_null=8)
    monkeypatch.setenv("MLFRAME_TT_GRID_DEVICE", "1")
    with residency_audit() as rep:
        dev = T.analyse_target_transforms(X, y, seed=1, n_null=8)
    grid_cells = n * min(len(T._GRID[m]) for m in T._PARAMETRIC)
    assert not [b for b in rep.d2h if b >= grid_cells * 8], f"a grid table was copied back: {rep.summary()}"
    assert (dev.best, dev.passing, dev.p_value) == (host.best, host.passing, host.p_value)
    assert dev.lam_search.keys() == host.lam_search.keys()
    for m, lam in host.lam_search.items():
        assert dev.lam_search[m] == pytest.approx(lam, rel=1e-9, abs=1e-12)
