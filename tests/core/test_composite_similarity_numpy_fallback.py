"""The no-numba leave-one-out kNN predictor matches the reference loop."""

import numpy as np
import pytest

from mlframe.core import composite_similarity as cs


@pytest.mark.skipif(not cs._HAS_NUMBA, reason="the reference loop is only reachable (as py_func) when numba is installed")
@pytest.mark.parametrize("classification", [False, True])
@pytest.mark.parametrize("k", [1, 3, 50])
def test_numpy_fallback_matches_reference_loop(k: int, classification: bool) -> None:
    """Vectorised fallback equals the Python loop, including negative similarities and k larger than n-1."""
    rng = np.random.default_rng(0)
    n = 30
    S = rng.random((n, n))
    S[0, 1] = -0.5
    y = (rng.random(n) < 0.5).astype(np.float64)
    ref = cs._knn_loo_predict_impl.py_func(S, y, k, classification)
    got = cs._knn_loo_predict_numpy(S, y, k, classification)
    np.testing.assert_allclose(got, ref)
