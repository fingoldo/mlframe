"""_dcor_batch casts only the gathered subsample rows to double: the result equals a whole-matrix cast bit for bit."""

import numpy as np

from mlframe.feature_selection.filters._orthogonal_dcor_fe import _dcor_batch


def test_float32_input_equals_whole_matrix_double_cast():
    """A float32 matrix with a large-offset column scores exactly like its float64 copy."""
    rng = np.random.default_rng(5)
    X = rng.standard_normal((3000, 6)).astype(np.float32)
    X[:, 2] += np.float32(1e6)
    y = (X[:, 0] ** 2 + rng.standard_normal(3000)).astype(np.float32)
    got = _dcor_batch(X, y, n_sample=400, random_state=3)
    want = _dcor_batch(X.astype(np.float64), y, n_sample=400, random_state=3)
    np.testing.assert_array_equal(got, want)
    assert got.dtype == np.float64


def test_hsic_float32_input_equals_whole_matrix_double_cast():
    """_hsic_batch casts only the gathered rows: equal to scoring the float64 copy, bit for bit."""
    from mlframe.feature_selection.filters._orthogonal_hsic_fe import _hsic_batch

    rng = np.random.default_rng(6)
    X = rng.standard_normal((2500, 5)).astype(np.float32)
    X[:, 1] += np.float32(5e5)
    y = (np.sin(X[:, 0]) + 0.3 * rng.standard_normal(2500)).astype(np.float32)
    np.testing.assert_array_equal(_hsic_batch(X, y, n_sample=300, random_state=2), _hsic_batch(X.astype(np.float64), y, n_sample=300, random_state=2))
