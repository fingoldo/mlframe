"""The fit's tuning lookup of the HSIC and dCor backends reads the entry the registry tunes: the same code version, a grid that reaches a 1000-column pool."""

from __future__ import annotations

import pytest

pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _dcor_gpu, _hsic_gpu


@pytest.mark.parametrize("module, backend", [(_hsic_gpu, "hsic_backend"), (_dcor_gpu, "dcor_backend")])
def test_the_lookup_uses_the_registry_code_version(module, backend, monkeypatch):
    """The ``get_or_tune`` call of the backend choice passes the code version of the registered spec (a version of its own made ``ensure`` report the entry stale forever and the
    lookup miss the entry ``retune_all`` wrote)."""
    from pyutilz.performance.kernel_tuning import cache as cache_mod

    seen: dict = {}

    class _Cache:
        """A tuning cache that records the lookup and answers the fallback."""

        def get_or_tune(self, name, **kwargs):
            """Record the call."""
            seen.update(kwargs, name=name)
            return kwargs["fallback"]

    monkeypatch.setattr(cache_mod.KernelTuningCache, "load_or_create", classmethod(lambda cls, *a, **k: _Cache()))
    monkeypatch.setenv("MLFRAME_HSIC_DEVICE", "1")
    getattr(module, backend)(500, 1000)
    if not seen:
        pytest.skip("no usable device: the backend answered before the lookup")
    assert seen["name"] == module._SPEC.kernel_name
    assert seen["code_version"] == module._SPEC.code_version() is not None


@pytest.mark.parametrize("module", [_hsic_gpu, _dcor_gpu])
def test_the_grid_reaches_a_thousand_column_pool(module):
    """The swept grid covers k = 1000 (the column count of a 1000-column pool found no region and fell back) and the sweep is part of the code version."""
    assert max(module._SPEC.axes["k"]) >= 1000
    assert any(getattr(f, "__name__", "").startswith("_run_") for f in module._SPEC.extra_fns)
