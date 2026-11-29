"""The scaled-sum fallback of the additive fusion weights the halves by their least-squares fit to the continuous target (the device twin the same), not by their standard deviations."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_additive_fusion import least_squares_half_weights


def _heavy_halves(n: int = 5000, seed: int = 0):
    """A heavy-tailed half, a light half and ``y`` their exact sum plus noise."""
    rng = np.random.default_rng(seed)
    heavy = rng.standard_t(2.5, n) ** 2
    light = rng.standard_normal(n)
    return heavy, light, heavy + light + 0.01 * rng.standard_normal(n)


def test_weights_recover_the_coefficients_of_the_true_sum():
    """``y = a + b``: both divisors are 1, where the standard deviations of the halves differ by orders of magnitude."""
    a, b, y = _heavy_halves()
    wa, wb = least_squares_half_weights(a, b, y)
    assert wa == pytest.approx(1.0, abs=0.01) and wb == pytest.approx(1.0, abs=0.05)
    assert np.std(a) / np.std(b) > 5.0


def test_weights_follow_the_scales_of_the_target():
    """``y = 3 a - 0.5 b``: the divisors are the inverse magnitudes of the coefficients (the sign is the add / sub alignment's)."""
    a, b, _ = _heavy_halves(seed=1)
    wa, wb = least_squares_half_weights(a, b, 3.0 * a - 0.5 * b)
    assert wa == pytest.approx(1 / 3.0, rel=1e-6) and wb == pytest.approx(2.0, rel=1e-6)


@pytest.mark.parametrize("y", [None, np.arange(7, dtype=float)])
def test_an_unusable_target_gives_none(y):
    """No target, or a target of another length: the caller keeps its standard-deviation scales."""
    a, b, _ = _heavy_halves(n=100)
    assert least_squares_half_weights(a, b, y) is None


def test_a_half_the_target_does_not_depend_on_gives_none():
    """A zero weight would divide by zero: ``None``."""
    a, b, _ = _heavy_halves(seed=2)
    assert least_squares_half_weights(a, b, 2.0 * a) is None


def test_the_device_twin_gives_the_same_weights():
    """``_gpu_least_squares_weights`` equals the host fit on the same halves (skipped without a card)."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from mlframe.feature_selection.filters._fe_additive_fusion_gpu_resident import _gpu_least_squares_weights

    a, b, y = _heavy_halves(seed=3)
    vals = cp.asarray(np.column_stack([a, b]))
    host = least_squares_half_weights(a, b, y)
    dev = _gpu_least_squares_weights(cp, vals, {"col": 0}, {"col": 1}, cp.asarray(y))
    assert dev == pytest.approx(host, rel=1e-8)
