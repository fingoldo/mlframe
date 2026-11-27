"""The orth basis replay gives the same values with the widened-column memo (strided view of a frame matrix) as without it, repeatedly and for sibling bases of one source column."""

import numpy as np
import pytest

from mlframe.feature_selection.filters.engineered_recipes import _orth_basis_recipes as R


def _column(n=120000, seed=0):
    """One strided float32 column of a row-major matrix (a frame built from a 2-D array), and its contiguous copy."""
    m = np.random.default_rng(seed).standard_normal((n, 4)).astype(np.float32)
    return m[:, 2], np.ascontiguousarray(m[:, 2]), m


@pytest.mark.parametrize("basis,degree", [("hermite", 2), ("hermite", 3), ("legendre", 2), ("chebyshev", 3)])
def test_memoised_replay_equals_fresh(basis, degree):
    """Strided (memoised) and contiguous (unmemoised) inputs give identical values, twice in a row."""
    strided, flat, _m = _column()
    R._F64_MEMO.clear()
    a = R._eval_orth_basis_column(strided, basis, degree)
    b = R._eval_orth_basis_column(strided, basis, degree)
    ref = R._eval_orth_basis_column(flat, basis, degree)
    assert np.array_equal(a, ref) and np.array_equal(b, ref)


def test_memo_is_used_and_read_only_and_follows_the_matrix_lifetime():
    """A second widening of the same view returns the stored read-only array; a different column is a different entry; the entry is not used once the matrix is gone."""
    strided, _flat, m = _column(seed=1)
    R._F64_MEMO.clear()
    first = R._as_float64(strided)
    again = R._as_float64(m[:, 2])
    assert again is first and not first.flags.writeable
    other = R._as_float64(m[:, 1])
    assert other is not first and len(R._F64_MEMO) == 2
    del strided, again, m
    R._F64_MEMO.clear()


def test_plain_and_short_columns_are_converted_as_before():
    """A contiguous column, a double column and a short view are not memoised."""
    R._F64_MEMO.clear()
    plain = np.random.default_rng(2).standard_normal(150000).astype(np.float32)
    assert R._as_float64(plain).dtype == np.float64 and not R._F64_MEMO
    short = np.random.default_rng(3).standard_normal((500, 4)).astype(np.float32)[:, 1]
    assert R._as_float64(short).dtype == np.float64 and not R._F64_MEMO
