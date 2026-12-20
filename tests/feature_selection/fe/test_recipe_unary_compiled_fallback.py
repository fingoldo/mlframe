"""A registry unary whose compiled dispatcher raises falls back to the Python function it wraps, so a broken numba cache entry does not drop its recipes."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters.engineered_recipes._recipe_unary_binary import _call_registry_unary


class _BrokenDispatcher:
    """Stand-in for a numba dispatcher whose cached code fails to box its result."""

    def __init__(self, py_func):
        self.py_func = py_func

    def __call__(self, vals):
        raise RuntimeError("In 'NRT_adapt_ndarray_to_python', 'descr' is NULL")


def test_a_raising_dispatcher_runs_its_python_function():
    """Regression: ``rint`` on a read-only column raised from a broken cache entry and every recipe using it was dropped as not replayable."""
    vals = np.array([0.4, 1.6, -2.5], dtype=np.float64)
    vals.setflags(write=False)
    out = _call_registry_unary(_BrokenDispatcher(lambda x: np.rint(x)), vals)
    np.testing.assert_array_equal(out, np.rint(vals))


def test_an_error_without_a_python_function_propagates():
    """A callable that is not a dispatcher keeps raising: the fallback never hides a real failure."""
    import pytest

    def bad(_vals):
        """Always raises."""
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        _call_registry_unary(bad, np.zeros(3))
