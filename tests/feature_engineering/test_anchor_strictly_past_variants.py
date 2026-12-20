"""The rmse, quadratic and EWM anchor features accept strictly_past=True: a row then sees only anchors at earlier rows of its group."""

import numpy as np
import pytest

from mlframe.feature_engineering.anchor import anchor_ewm_features, anchor_quadratic_extrapolation_features, anchor_residual_rmse_features

_VARIANTS = [
    pytest.param(anchor_residual_rmse_features, {"K_slope": 4, "K_rmse": 3}, id="rmse"),
    pytest.param(anchor_quadratic_extrapolation_features, {"K_window": 5}, id="quadratic"),
    pytest.param(anchor_ewm_features, {"half_life_rows": 6.0}, id="ewm"),
]


def _series(n: int = 48) -> tuple:
    """A noisy curved label, an anchor on every 3rd row, and two interleaved groups."""
    rng = np.random.default_rng(4)
    t = np.arange(n, dtype=np.float64)
    label = 0.02 * t**2 + rng.normal(0, 0.5, n)
    return label, (np.arange(n) % 3 == 0), (np.arange(n) % 2).astype(np.int64)


def _assert_same(a: dict, b: dict, row: int) -> None:
    """Every output array of ``a`` equals ``b`` at ``row`` (NaN equal)."""
    assert set(a) == set(b) and a
    for key in a:
        np.testing.assert_allclose(a[key][row], b[key][row], equal_nan=True, rtol=1e-9, atol=1e-9, err_msg=key)


@pytest.mark.parametrize("fn, kwargs", _VARIANTS)
@pytest.mark.parametrize("grouped", [False, True])
def test_strictly_past_equals_default_with_own_anchor_removed(fn, kwargs, grouped) -> None:
    """On every row, strictly_past output equals the default output computed with that row's own anchor switched off."""
    label, is_anchor, groups = _series()
    gid = groups if grouped else None
    strict = fn(label, is_anchor, gid, strictly_past=True, **kwargs)
    default = fn(label, is_anchor, gid, **kwargs)
    checked_anchor_rows = 0
    for row in range(label.size):
        if is_anchor[row]:
            without_own = is_anchor.copy()
            without_own[row] = False
            _assert_same(strict, fn(label, without_own, gid, **kwargs), row)
            checked_anchor_rows += 1
        else:
            _assert_same(strict, default, row)
    assert checked_anchor_rows == int(is_anchor.sum()) > 10


@pytest.mark.parametrize("fn, kwargs", _VARIANTS)
def test_default_still_sees_its_own_anchor(fn, kwargs) -> None:
    """strictly_past=False keeps the old behaviour: changing an anchor row's own label changes its features, strictly_past=True does not."""
    label, is_anchor, _ = _series()
    row = 30
    assert is_anchor[row]
    bumped = label.copy()
    bumped[row] += 50.0
    key = next(iter(fn(label, is_anchor, None, **kwargs)))
    default_changed = not np.allclose(
        fn(label, is_anchor, None, strictly_past=False, **kwargs)[key][row],
        fn(bumped, is_anchor, None, strictly_past=False, **kwargs)[key][row],
        equal_nan=True,
    )
    strict_a = fn(label, is_anchor, None, strictly_past=True, **kwargs)[key][row]
    strict_b = fn(bumped, is_anchor, None, strictly_past=True, **kwargs)[key][row]
    assert default_changed
    np.testing.assert_allclose(strict_a, strict_b, equal_nan=True)
