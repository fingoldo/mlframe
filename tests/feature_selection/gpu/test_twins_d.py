"""Parity of the GPU twins of the file-set D host functions on small random inputs."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._adaptive_nbins import _plug_in_mi
from mlframe.feature_selection.filters._cat_triple_fe import _join_codes
from mlframe.feature_selection.filters._cat_triple_fe_twin_gpu import ii3_dev
from mlframe.feature_selection.filters._confirm_predictor_engineered import _occupied_cells_over
from mlframe.feature_selection.filters._confirm_predictor_engineered_twin_gpu import occupied_cells_dev


def _host_ii3(ca, cb, cc, y):
    """The II3 expression of ``triple_interaction_information`` on dense codes (the same plug-in terms)."""
    mi_a, mi_b, mi_c = (float(_plug_in_mi(v, y)) for v in (ca, cb, cc))
    mi_ab = float(_plug_in_mi(_join_codes(ca, cb), y))
    mi_ac = float(_plug_in_mi(_join_codes(ca, cc), y))
    mi_bc = float(_plug_in_mi(_join_codes(cb, cc), y))
    mi_abc = float(_plug_in_mi(_join_codes(ca, cb, cc), y))
    return mi_abc - (mi_ab + mi_ac + mi_bc) + (mi_a + mi_b + mi_c)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("real", ["double"])
def test_ii3_twin_matches_host(seed, real):
    """Device II3 matches the host _host_ii3 to 1e-9."""
    rng = np.random.default_rng(seed)
    n = 2000
    ca = rng.integers(0, 4, n).astype(np.int64)
    cb = rng.integers(0, 3, n).astype(np.int64)
    cc = rng.integers(0, 5, n).astype(np.int64)
    y = ((ca + cb + cc) % 3).astype(np.int64)
    host = _host_ii3(ca, cb, cc, y)
    dev = ii3_dev(ca, cb, cc, y, n_y=3, real=real)
    assert dev == pytest.approx(host, abs=1e-9)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_occupied_cells_twin_matches_host(seed):
    """Device occupied-cell count equals the host _occupied_cells_over exactly."""
    rng = np.random.default_rng(seed)
    n, F = 3000, 4
    nbins = np.array([3, 4, 2, 5], dtype=np.int64)
    factors_data = np.stack([rng.integers(0, nbins[j], n) for j in range(F)], axis=1).astype(np.int32)
    base = rng.integers(0, 6, n).astype(np.int64)
    vars_indices = np.array([0, 2, 3], dtype=np.int64)
    span = int(6 * nbins[0] * nbins[2] * nbins[3])
    host = _occupied_cells_over(base, factors_data, vars_indices, nbins, span)
    dev = occupied_cells_dev(base, factors_data, vars_indices, nbins, span)
    assert dev == host


def test_occupied_cells_twin_flags_out_of_bin_code():
    """Device and host occupied-cell counts both return -1 for an out-of-range bin code."""
    n = 50
    base = np.zeros(n, dtype=np.int64)
    factors_data = np.zeros((n, 2), dtype=np.int32)
    factors_data[7, 1] = 9
    nbins = np.array([2, 3], dtype=np.int64)
    vars_indices = np.array([1], dtype=np.int64)
    span = 6
    assert _occupied_cells_over(base, factors_data, vars_indices, nbins, span) == -1
    assert occupied_cells_dev(base, factors_data, vars_indices, nbins, span) == -1
