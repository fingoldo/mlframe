"""GPU test-suite fixtures.

Resets the process-lifetime device-probe memo in ``_fe_gpu_strict`` between tests so the GPU parity / selection-
equivalence tests are order-independent under a global ``MLFRAME_FE_GPU_STRICT_RESIDENT=1`` / ``MLFRAME_FE_GPU_STRICT=1``
suite run.

The STRICT *flag* itself is read live now (``fe_gpu_strict_enabled`` no longer caches the env value), so a test
that sets/unsets the flag no longer poisons a later test. The only remaining process-lifetime state is the immutable
CUDA-device probe ``_CUDA_USABLE_CACHE``; an opt-out test that runs under ``MLFRAME_DISABLE_GPU=1`` / ``CUDA_VISIBLE_DEVICES=""``
and happens to trigger the probe would freeze it to False for later parity tests. Resetting it at each boundary keeps the
probe honest regardless of test order (mirrors the ``_CC_MAJOR_CACHE`` reset precedent in
``test_gpu_cpu_mi_selection_equivalence``)."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _reset_fe_gpu_strict_device_probe():
    """Clear the cached CUDA-device probe before each GPU test so an opt-out test's transient
    ``MLFRAME_DISABLE_GPU`` / ``CUDA_VISIBLE_DEVICES`` cannot leak a stale False into a later parity test."""
    try:
        import mlframe.feature_selection.filters._fe_gpu_strict as _strict

        _strict._CUDA_USABLE_CACHE = None
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass
    yield
    try:
        import mlframe.feature_selection.filters._fe_gpu_strict as _strict

        _strict._CUDA_USABLE_CACHE = None
    except Exception:  # nosec B110 -- best-effort cleanup/optional step; failure here never masks this test's own assertions
        pass


#: Tests of this directory that run only where cupy is importable: the four-placement registration of the host/device sweeps (``host_device_sweep`` registers the three device placements only when cupy
#: imports, so a box without it keeps ``host / host``), and the tests that drive the CUDA backends or patch their device probes. Keyed by file name; ``None`` is every test of the file, a tuple the tests whose
#: name starts with one of its entries. Skipped here, in one place, on a box without cupy (the CI macOS runners); on a GPU box they run unchanged.
_NEEDS_CUPY: "dict[str, tuple[str, ...] | None]" = {
    "test_pair_usability_corr_memo.py": None,
    "test_batch_pair_mi_cuda_code_range_validation.py": ("test_batch_pair_mi_cuda_rejects_code_above_column_cardinality",),
    "test_batch_pair_usability_corr_gpu.py": ("test_dispatcher_", "test_batch_tail_concentration_"),
    "test_plugin_mi_batch_ktc.py": ("test_dispatch_follows_the_verdict_and_the_override",),
    "test_gpu_resident_fe.py": ("test_candidate_matrix_refused_by_the_vram_cushion_takes_the_cpu_path",),
}


def pytest_collection_modifyitems(config, items):
    """Skip, on a box where cupy cannot be imported, the placement-registration tests of the ``*_ktc.py`` files and the tests listed in ``_NEEDS_CUPY``."""
    import importlib.util

    if importlib.util.find_spec("cupy") is not None:
        return
    for item in items:
        path = getattr(item, "path", None)
        if path is None or path.parent.name != "gpu":
            continue
        listed = _NEEDS_CUPY.get(path.name, ())
        name = item.originalname or item.name
        needs = listed is None or (bool(listed) and name.startswith(listed))
        placement = path.name.endswith("_ktc.py") and "registered" in name
        if needs or placement:
            item.add_marker(pytest.mark.skip(reason="needs cupy: placements beyond host/host and the CUDA backends exist only where it imports"))
