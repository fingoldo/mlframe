"""12-F6 / 12-F9: the no-sweep fallback is called once by signature, and the matched-K grid drops entries at or above n_features."""

import pytest

from mlframe.feature_selection._benchmarks.fs_hybrid._downstream_shared import no_sweep_get_or_tune
from mlframe.feature_selection._benchmarks.fs_hybrid._matched_k import matched_k_grid


def test_fallback_shape_follows_the_signature():
    """Zero-arg, keyword-by-dim-name and positional fallbacks each get one call."""
    assert no_sweep_get_or_tune(None, "k", dims={"n": 3}, tuner=None, axes=None, fallback=lambda: "zero") == "zero"
    assert no_sweep_get_or_tune(None, "k", dims={"n": 3, "m": 4}, tuner=None, axes=None, fallback=lambda m, n: (n, m)) == (3, 4)
    assert no_sweep_get_or_tune(None, "k", dims={"n": 3, "m": 4}, tuner=None, axes=None, fallback=lambda a, b: (a, b)) == (3, 4)
    assert no_sweep_get_or_tune(None, "k", dims={}, tuner=None, axes=None, fallback=5) == 5


def test_type_error_inside_the_fallback_is_not_retried():
    """A TypeError from the fallback's own body reaches the caller after exactly one call."""
    calls = []

    def bad():
        """Raises a TypeError of its own."""
        calls.append(1)
        raise TypeError("real bug")

    with pytest.raises(TypeError, match="real bug"):
        no_sweep_get_or_tune(None, "k", dims={"n": 1}, tuner=None, axes=None, fallback=bad)
    assert calls == [1]


def test_matched_k_grid_drops_instead_of_collapsing():
    """Target 10 over 12 features keeps only 1k; two labels never share K = n_features."""
    assert matched_k_grid(10, 12) == {"1k": 10}
    assert matched_k_grid(4, 100) == {"1k": 4, "2k": 8, "5k": 20}
