"""``finite_columns`` enters its ``parallel=True`` kernel holding the process-wide guard: scorer threads of the bootstrap pool reach it."""

import contextlib

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_finite as F


@pytest.mark.parametrize("order", ["C", "F"])
def test_the_kernel_runs_inside_the_guard(monkeypatch, order):
    """Both layouts, each with its own kernel: the guard is held at the call and released after it."""
    held: list = []
    inside: list = []

    @contextlib.contextmanager
    def guard():
        """Records that it is held."""
        held.append(True)
        try:
            yield
        finally:
            held.pop()

    for name in ("_finite_columns_colmajor", "_finite_columns_rowblocks"):
        kernel = getattr(F, name)
        monkeypatch.setattr(F, name, lambda *args, _kernel=kernel: (inside.append(bool(held)), _kernel(*args))[1])
    monkeypatch.setattr(F, "parallel_kernel_entry", guard)
    X = np.ones((50, 4), dtype=np.float32, order=order)
    X[3, 2] = np.nan
    assert F.finite_columns(X).tolist() == [True, True, False, True]
    assert inside == [True] and not held
