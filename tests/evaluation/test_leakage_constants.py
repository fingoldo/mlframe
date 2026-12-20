"""The expanding-window leakage module carries no unused band constants."""

from mlframe.evaluation import expanding_window_leakage as m


def test_tolerance_constants_present_and_dead_alpha_removed():
    """Only the constants the verdict uses remain."""
    assert m._LEAK_RELATIVE_TOLERANCE == 0.02
    assert not hasattr(m, "_LEAK_BAND_ALPHA")
