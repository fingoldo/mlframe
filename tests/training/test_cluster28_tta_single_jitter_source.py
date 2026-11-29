"""28-F24: the three TTA functions draw their jittered inputs from one helper, so their members match pass for pass."""

import numpy as np

from mlframe.training import _tta as tta


def test_jitter_is_reproducible_and_sized():
    """n-1 passes, each X plus noise, identical across calls with the same seed and a NaN column does not poison the others."""
    X = np.random.default_rng(0).normal(size=(50, 3))
    X[0, 1] = np.nan
    a = list(tta._jittered_inputs(X, 4, 0.1, None, 7))
    b = list(tta._jittered_inputs(X, 4, 0.1, None, 7))
    assert len(a) == 4 and all(np.array_equal(x, y, equal_nan=True) for x, y in zip(a, b))
    assert np.isfinite(a[0][1:, 1]).all() and list(tta._jittered_inputs(X, 0, 0.1, None, 7)) == []


def test_functions_agree_member_for_member():
    """Mean and spread from the fused function equal the standalone helpers."""
    X = np.random.default_rng(1).normal(size=(80, 4))

    def f(Z):
        """A smooth model."""
        return Z @ np.array([1.0, -2.0, 0.5, 3.0])

    _, mean, spread = tta.tta_point_mean_spread(f, X, n=9, sigma_scale=0.05, seed=2)
    np.testing.assert_allclose(mean, tta.tta_predict(f, X, n=9, sigma_scale=0.05, seed=2), rtol=1e-9)
    np.testing.assert_allclose(spread, tta.tta_predict_spread(f, X, n=9, sigma_scale=0.05, seed=2), rtol=1e-9)
