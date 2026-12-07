"""The numpy twins of the MDLP weighted-count kernels agree with the reference njit bodies.

The reference is the un-jitted Python body of each njit kernel (``py_func``), so the check does not depend on whether numba compiles.
"""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _mdlp_weighted_groups as mw


def _random_counts(rng, n_cells, n_cls):
    """Random counts."""
    counts = rng.integers(0, 4, size=(n_cells, n_cls)).astype(np.int64)
    counts[rng.integers(0, n_cells), :] = 0
    return counts


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_group_bounds_twin_matches_reference(seed):
    """Test group bounds twin matches reference."""
    rng = np.random.default_rng(seed)
    counts = _random_counts(rng, 7, 4)
    ref_lo, ref_hi = getattr(mw._group_bounds, "py_func", mw._group_bounds)(counts)
    lo, hi = mw._group_bounds_numpy(counts)
    np.testing.assert_array_equal(lo, ref_lo)
    np.testing.assert_array_equal(hi, ref_hi)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_grouped_best_split_twin_matches_reference(seed):
    """Test grouped best split twin matches reference."""
    rng = np.random.default_rng(seed)
    counts = _random_counts(rng, 9, 3)
    lo, hi = mw._group_bounds_numpy(counts)
    ref = getattr(mw._grouped_best_split_njit, "py_func", mw._grouped_best_split_njit)(counts, lo, hi, 2)
    got = mw._grouped_best_split_numpy(counts, lo, hi, 2)
    assert got[0] == ref[0]
    assert got[2] == ref[2]
    assert got[1] == pytest.approx(ref[1], rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_unit_permutation_null_twin_matches_reference(seed):
    """Test unit permutation null twin matches reference."""
    rng = np.random.default_rng(seed)
    counts = _random_counts(rng, 6, 3)
    atom_cell, atom_size, atom_label, stratum_start = mw._null_atoms(counts)
    args = (atom_cell, atom_size, atom_label, stratum_start, counts.shape[0], counts.shape[1], 2, 12, 100 + seed)
    ref = getattr(mw._unit_permutation_null_njit, "py_func", mw._unit_permutation_null_njit)(*args)
    got = mw._unit_permutation_null_numpy(*args)
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)
