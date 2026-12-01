"""``linear_oos_gain_each`` (every column against all the others, one Gram matrix) equals ``linear_oos_gain`` called once per column."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters._residual_rescue_fe import _standardised, linear_oos_gain, linear_oos_gain_each


def _design(seed: int, n: int = 6000) -> tuple:
    """A design of eight columns (two correlated, one a near copy of another, one constant) and a target that depends on three of them."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, 6))
    cols = {f"c{i}": base[:, i].copy() for i in range(6)}
    cols["c6"] = base[:, 0] + 0.5 * base[:, 1] + 0.05 * rng.standard_normal(n)  # a combination of two columns
    cols["c7"] = base[:, 2] + 1e-2 * rng.standard_normal(n)  # a near copy (collinear, but with a small eigenvalue well above the rank cut-off of the pseudo-inverse)
    cols["const"] = np.full(n, 3.0)
    y = 1.5 * base[:, 0] - 0.7 * base[:, 2] + 0.3 * np.sin(2 * base[:, 3]) + 0.5 * rng.standard_normal(n)
    return cols, y


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_each_equals_the_per_column_gain(seed):
    """For every column the batched ``(t, share)`` equals the single call with the other columns as the rest."""
    cols, y = _design(seed)
    std_full = {k: _standardised(v) for k, v in cols.items()}
    names = list(cols)
    got = linear_oos_gain_each(std_full, names, y)
    assert set(got) == set(names)
    assert got["const"] == (0.0, 0.0)
    for name in names:
        rest = {k: v for k, v in cols.items() if k != name}
        want = linear_oos_gain(rest, cols[name], y, std_full=std_full)
        np.testing.assert_allclose(got[name], want, rtol=1e-6, atol=1e-6, err_msg=name)


def test_a_single_column_design_gains_against_the_intercept_only():
    """With one column the rest is the intercept: the batched value equals the single call with an empty rest."""
    cols, y = _design(5)
    one = {"c0": cols["c0"]}
    std_full = {"c0": _standardised(cols["c0"])}
    got = linear_oos_gain_each(std_full, ["c0"], y)["c0"]
    want = linear_oos_gain({}, cols["c0"], y, std_full=std_full)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
    assert one
