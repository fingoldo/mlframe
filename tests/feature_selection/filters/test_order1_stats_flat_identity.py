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
@pytest.mark.parametrize("out_dt", [np.uint16, np.int32, np.int64])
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


def test_scaled_codes_take_the_narrowest_type_that_holds_them():
    """uint8 while every joint cardinality is at most 256, uint16 to 65536, else the wide type; the target column does not count."""
    nbins = np.array([300, 16, 8], dtype=np.int64)
    assert P._scaled_codes_dtype(nbins, np.array([0, 1, 2]), 0, 16, np.int32) is np.uint8
    assert P._scaled_codes_dtype(nbins, np.array([0, 1, 2]), 0, 17, np.int32) is np.uint16
    assert P._scaled_codes_dtype(nbins, np.array([0, 1, 2]), 1, 300, np.int32) is np.int32
    assert P._scaled_codes_dtype(nbins, np.array([0, 1, 2]), 1, 300, np.int16) is np.int16


def test_gain_floor_is_the_same_with_the_narrow_codes(monkeypatch):
    """The pooled floor over uint8 scaled codes equals the floor over int32 ones exactly (same integers into the same tables)."""
    data, nbins = _data(np.int8, n=4000, seed=3)
    data[:, 5] = np.minimum(data[:, 5], 30)
    kw = dict(n_permutations=40, random_seed=7)
    monkeypatch.setenv("MLFRAME_DISABLE_GPU", "1")
    narrow = P.pooled_permutation_null_gain_floor(data, nbins, np.arange(1, 7), 0, **kw)
    monkeypatch.setattr(P, "_scaled_codes_dtype", lambda *a: np.int32)
    wide = P.pooled_permutation_null_gain_floor(data, nbins, np.arange(1, 7), 0, **kw)
    assert narrow == wide
