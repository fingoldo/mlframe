"""The compiled permutation nulls of the reference and conditioner pools give the NumPy form's values and keep the same columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _numpy_mis(codes, y, n_codes, n_y):
    """Plug-in MI of every column of ``codes`` with ``y`` from one bincount, the form the compiled kernels replace."""
    m, p = codes.shape
    flat = (np.arange(p, dtype=np.int64)[None, :] * n_codes + codes) * n_y + y[:, None]
    joint = np.bincount(flat.ravel(), minlength=p * n_codes * n_y).reshape(p, n_codes, n_y) / m
    px, py = joint.sum(axis=2, keepdims=True), joint.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(joint > 0, joint * np.log(joint / (px * py)), 0.0).sum(axis=(1, 2))


def _codes(seed, m=4000, p=6):
    """Ten-bin codes of ``p`` columns and a binary target that depends on columns 0 and 1."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 11, size=(m, p))
    y = ((codes[:, 0] + codes[:, 1]) > 10).astype(np.int64)
    return codes, y


@pytest.mark.parametrize("seed", [0, 1])
def test_column_mis_and_their_null_equal_the_bincount_form(seed):
    """``column_mis`` and every shuffle of ``column_mi_null_max`` equal the bincount MI of the same codes, to rounding."""
    from mlframe.feature_selection.filters._reference_pool_njit import column_mi_null_max, column_mis

    codes, y = _codes(seed)
    np.testing.assert_allclose(column_mis(codes, y, 11, 2), _numpy_mis(codes, y, 11, 2), rtol=1e-12, atol=1e-15)
    perms = np.stack([np.random.default_rng(b).permutation(len(y)) for b in range(5)])
    want = np.array([_numpy_mis(codes, y[perm], 11, 2).max() for perm in perms])
    np.testing.assert_allclose(column_mi_null_max(codes, y, perms, 11, 2), want, rtol=1e-12, atol=1e-15)


def test_pair_gains_and_their_null_equal_the_joint_code_form():
    """``pair_gains`` and ``pair_gain_null_max`` equal ``I(y; joint code of s and c) - I(y; s)`` from the bincount form, the rows of c moved by each shuffle."""
    from mlframe.feature_selection.filters._reference_pool_njit import pair_gain_null_max, pair_gains

    codes, y = _codes(3)
    s, c = codes[:, :2].copy(), codes[:, 2:].copy()
    base = _numpy_mis(s, y, 11, 2)

    def gains(c_block):
        """The bincount gains of every (s, c) pair."""
        return np.array([[_numpy_mis((s[:, i] * 11 + c_block[:, j])[:, None], y, 121, 2)[0] - base[i] for j in range(c.shape[1])] for i in range(s.shape[1])])

    np.testing.assert_allclose(pair_gains(s, c, y, base, 11, 2), gains(c), rtol=1e-12, atol=1e-14)
    perms = np.stack([np.random.default_rng(b).permutation(len(y)) for b in range(4)])
    np.testing.assert_allclose(pair_gain_null_max(s, c, y, perms, base, 11, 2), [gains(c[perm]).max() for perm in perms], rtol=1e-12, atol=1e-14)


def test_the_pools_keep_signal_columns_and_a_pure_conditioner():
    """End to end: the reference pool keeps the two marginal signal columns, the conditioner pool adds the column that informs y only jointly."""
    from mlframe.feature_selection.filters._ordinal_pattern_fe import significant_conditioner_pool, significant_reference_pool

    rng = np.random.default_rng(0)
    n = 30000
    X = pd.DataFrame(rng.standard_normal((n, 8)).astype(np.float32), columns=[f"c{i}" for i in range(8)])
    y = ((X["c0"] + 0.5 * X["c1"] > 0) ^ (X["c2"] > 1.0)).astype(int).to_numpy()
    assert significant_reference_pool(X, list(X.columns), y) == ["c0", "c1"]
    assert significant_conditioner_pool(X, list(X.columns), y) == ["c0", "c1", "c2"]
