"""The device offset-to-spread test of the hermite binning agrees with the host test."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _hermite_fe_mi as hm


@pytest.mark.parametrize("offset", [0.0, 5.0, 1e6, 1e8])
def test_device_offset_test_matches_host_test(offset):
    """Plain, mildly shifted and strongly offset float32 columns give the same double/narrow decision on both sides."""
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((4000, 6)) * 1e-2 + offset).astype(np.float32)
    host_double = hm._binning_dtype(x) == np.float64
    assert hm._offset_dwarfs_spread_device(cp, cp.asarray(x)) == host_double


def test_one_dwarfed_column_among_plain_ones_flags_the_block():
    """A single column near 1e8 with a tiny spread sends the whole block to double precision."""
    rng = np.random.default_rng(4)
    x = rng.standard_normal((3000, 5)).astype(np.float32)
    x[:, 2] = (1e8 + rng.standard_normal(3000) * 1e-3).astype(np.float32)
    assert hm._offset_dwarfs_spread_device(cp, cp.asarray(x)) is True
