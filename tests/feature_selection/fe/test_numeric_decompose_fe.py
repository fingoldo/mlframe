"""Rounding feature of the numeric-decompose family."""

def test_apply_rounding_one_pass_equals_the_numpy_chain():
    """The fused rounding pass gives the numpy ``round(x / p) * p`` bit for bit (ties, NaN, inf)."""
    import numpy as np

    from mlframe.feature_selection.filters._numeric_decompose_fe import apply_rounding

    rng = np.random.default_rng(0)
    x = (rng.standard_normal(5000) * 37).astype(np.float32)
    x[::97] = np.nan
    x[5] = np.inf
    x[::13] = np.round(x[::13] * 2) / 2
    for p in (0.1, 0.5, 1.0, 10.0):
        got = apply_rounding(x, p)
        assert np.array_equal(got, np.round(x.astype(got.dtype) / p) * p, equal_nan=True)
