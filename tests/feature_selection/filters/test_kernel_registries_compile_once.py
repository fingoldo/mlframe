"""The module-level kernel registries compile each kernel once, also when several threads ask at the same time, and a test can start from an empty registry.

The device kernels are compiled lazily into dict registries guarded by a lock. These tests drive the get-or-compile functions with a stand-in for the cupy module whose
``RawModule`` counts compilations (no device needed), and give each test its own registry through ``monkeypatch`` so nothing leaks between tests.
"""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from mlframe.feature_selection.filters import _column_scan as column_scan
from mlframe.feature_selection.filters.discretization import _partition_codes_gpu as partition_codes


class _FakeCupy:
    """A stand-in for the cupy module: ``RawModule(code=...)`` records the source it compiled and hands back a module with ``get_function``."""

    def __init__(self, gate: threading.Event | None = None):
        self.compiled: list[str] = []
        self._gate = gate
        self.RawModule = self._raw_module

    def _raw_module(self, code: str):
        """Count one compilation (held on the gate while a test overlaps the callers) and return the module."""
        if self._gate is not None:
            assert self._gate.wait(30.0)
        self.compiled.append(code)
        return SimpleNamespace(get_function=lambda name: ("kernel", name, len(self.compiled)))


def _ask_from_threads(ask, n_threads: int, gate: threading.Event) -> list:
    """The results of ``n_threads`` threads asking at once; the compile is held on ``gate`` until all of them have started."""
    results: list = []
    started = threading.Barrier(n_threads + 1, timeout=30.0)

    def run():
        """One caller."""
        started.wait()
        results.append(ask())

    threads = [threading.Thread(target=run) for _ in range(n_threads)]
    for t in threads:
        t.start()
    started.wait()  # every caller is about to ask
    gate.set()
    for t in threads:
        t.join(30.0)
    return results


@pytest.mark.parametrize("dtype, ctype", [(np.float32, "float"), (np.float64, "double")])
def test_the_scan_kernel_is_compiled_once_per_dtype_and_filled_with_its_type(monkeypatch, dtype, ctype):
    """One compilation per dtype however many threads ask; the source has the dtype's C type in place of the placeholder."""
    monkeypatch.setattr(column_scan, "_KERNELS", {})
    gate = threading.Event()
    cp = _FakeCupy(gate)
    results = _ask_from_threads(lambda: column_scan._kernel(cp, dtype), 6, gate)
    assert len(cp.compiled) == 1 and len(set(results)) == 1 and len(column_scan._KERNELS) == 1
    assert f"const {ctype}*" in cp.compiled[0] and "{T}" not in cp.compiled[0]


def test_the_variance_kernel_has_its_own_registry_and_compiles_once(monkeypatch):
    """The moments kernel is cached apart from the scan kernel: asking for both compiles two sources, asking again compiles none."""
    monkeypatch.setattr(column_scan, "_KERNELS", {})
    monkeypatch.setattr(column_scan, "_VAR_KERNELS", {})
    gate = threading.Event()
    cp = _FakeCupy(gate)
    results = _ask_from_threads(lambda: column_scan._var_kernel(cp, np.float64), 5, gate)
    assert len(cp.compiled) == 1 and len(set(results)) == 1 and list(column_scan._VAR_KERNELS) == [np.dtype(np.float64).str]
    column_scan._kernel(cp, np.float64)
    column_scan._var_kernel(cp, np.float64)
    assert len(cp.compiled) == 2 and len(column_scan._KERNELS) == 1 and len(column_scan._VAR_KERNELS) == 1
    assert "column_moments" in cp.compiled[0] and "column_scan" in cp.compiled[1]


@pytest.mark.parametrize("itemsize, ctype", [(1, "signed char"), (2, "short"), (4, "int"), (8, "long long")])
def test_the_partition_code_kernel_is_compiled_once_per_code_width(monkeypatch, itemsize, ctype):
    """One compilation per code width, with the width's C type in the source."""
    monkeypatch.setattr(partition_codes, "_CODE_MODULES", {})
    cp = SimpleNamespace(compiled=[])

    def raw_module(code):
        """Record the compilation."""
        cp.compiled.append(code)
        return SimpleNamespace(get_function=lambda name: name)

    cp.RawModule = raw_module
    assert partition_codes._codes_kernel(cp, itemsize) == "edge_codes" == partition_codes._codes_kernel(cp, itemsize)
    assert len(cp.compiled) == 1 and f"{ctype}* out" in cp.compiled[0] and "CODE_T" not in cp.compiled[0]
