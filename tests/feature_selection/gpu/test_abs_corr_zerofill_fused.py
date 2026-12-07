"""The fused zero-fill |corr| equals the cupy chain it replaces, on every shape of input the veto sees."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _both(a, b):
    """``(fused, chain)`` of one pair of columns."""
    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_abs_corr_gpu import abs_corr_zerofill_fused, abs_corr_zerofill_gpu

    return abs_corr_zerofill_fused(cp.asarray(a), b), abs_corr_zerofill_gpu(cp.asarray(a), b)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 7, 255, 256, 257, 10_000, 100_001])
def test_fused_equals_the_chain_with_nonfinite_entries(dtype, n):
    """Random columns with NaN and infinities in both: the value agrees to double rounding of the reduction order."""
    rng = np.random.default_rng(n)
    a = rng.standard_normal(n).astype(dtype)
    b = (0.6 * a.astype(np.float64) + rng.standard_normal(n)).astype(np.float64)
    if n > 20:
        a[::17] = np.nan
        a[5] = np.inf
        b[::13] = -np.inf
        b[3] = np.nan
    fused, chain = _both(a, b)
    assert fused == pytest.approx(chain, abs=1e-9, rel=1e-9)


def test_degenerate_columns_give_zero_like_the_chain():
    """A constant column, an all-non-finite column and an empty one: both routes return exactly 0."""
    n = 500
    b = np.linspace(0.0, 1.0, n)
    for a in (np.full(n, 3.0), np.full(n, np.nan), np.zeros(n)):
        fused, chain = _both(a, b)
        assert fused == 0.0 and chain == 0.0
    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_abs_corr_gpu import abs_corr_zerofill_fused

    assert abs_corr_zerofill_fused(cp.asarray(np.zeros(0)), np.zeros(0)) == 0.0


def test_a_column_identical_to_the_operand_is_one():
    """The veto's trigger case: the winner equals one operand, the correlation is 1 on both routes."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal(2000)
    fused, chain = _both(a, a.copy())
    assert fused == pytest.approx(1.0, abs=1e-12) and chain == pytest.approx(1.0, abs=1e-12)


def test_float32_pair_equals_the_double_chain_and_survives_a_large_offset():
    """Both columns float32 (the pair path's dtype): read as float32 on the card, summed in double: equal to the double chain, also for a column at offset 1e7 where a float32 sum loses the variance."""
    rng = np.random.default_rng(2)
    n = 20_000
    base = rng.standard_normal(n)
    a = (1e7 + 40.0 * base).astype(np.float32)
    b = (1e7 + 40.0 * (0.7 * base + 0.3 * rng.standard_normal(n))).astype(np.float32)
    fused, chain = _both(a, b)
    assert fused == pytest.approx(chain, abs=1e-6)
    assert 0.5 < fused < 1.0
    mixed_fused, mixed_chain = _both(a.astype(np.float64), b)  # a pair that is not float32 on both sides takes the double route
    assert mixed_fused == pytest.approx(mixed_chain, abs=1e-6)
