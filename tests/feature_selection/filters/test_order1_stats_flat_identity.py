"""The flat order-1 candidate stats equal the per-candidate form bit for bit: the concatenated scaled codes, joint cardinalities, entropies and biases, and the same range error."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _permutation_null as P


def _data(dtype, n=3000, seed=0):
    """A code matrix with mixed bin counts, a one-bin column and the target in column 0."""
    r = np.random.default_rng(seed)
    nbins = np.array([3, 5, 1, 16, 2, 40, 7], dtype=np.int64)
    data = np.stack([r.integers(0, nb, n) for nb in nbins], axis=1).astype(dtype)
    data[:, 3] = np.minimum(data[:, 3], 9)  # occupied bins below the nominal count (the Miller-Madow k_eff)
    return data, nbins


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32])
@pytest.mark.parametrize("out_dt", [np.int32, np.int64])
@pytest.mark.parametrize("bias", [True, False])
def test_flat_equals_per_candidate(dtype, out_dt, bias):
    """Every output equals ``_order1_candidate_stats`` with its codes concatenated and cast."""
    data, nbins = _data(dtype)
    cand = np.arange(data.shape[1])
    n = data.shape[0]
    args = (data, nbins, cand, 0, int(nbins[0]), 1.0 / n, n, 3, bias)
    codes, jc, hx, mm = P._order1_candidate_stats(*args)
    flat, jc2, hx2, mm2 = P._order1_candidate_stats_flat(*args, out_dt)
    np.testing.assert_array_equal(flat, np.concatenate(codes).astype(out_dt))
    assert flat.dtype == out_dt and jc2 == jc and hx2 == hx and mm2 == mm


def test_out_of_range_code_raises_the_same_error():
    """A code at or above its column's bin count raises the per-candidate form's error."""
    data, nbins = _data(np.int16)
    data[5, 4] = 2  # column 4 has 2 bins
    n = data.shape[0]
    args = (data, nbins, np.arange(data.shape[1]), 0, int(nbins[0]), 1.0 / n, n, 3, True)
    with pytest.raises(ValueError) as a:
        P._order1_candidate_stats(*args)
    with pytest.raises(ValueError) as b:
        P._order1_candidate_stats_flat(*args, np.int32)
    assert str(a.value) == str(b.value)
