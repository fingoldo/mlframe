"""AUD23-65: the CMIM min kernel keeps the joint table AND the three marginals in shared memory; ``_prepare`` must decline a shape whose total exceeds the per-block limit, not leave it to a failed launch caught by a broad except."""

import numpy as np

from mlframe.feature_selection.filters import _cmim_min_gpu as G


def _inputs(kx, ky, kz, n=64):
    """Codes whose maxima give the table sizes ``kx x ky x kz``."""
    x = np.zeros((2, n), dtype=np.int32)
    x[:, 0] = kx - 1
    y = np.zeros(n, dtype=np.int32)
    y[0] = ky - 1
    z = np.zeros(n, dtype=np.int32)
    z[0] = kz - 1
    return x, y, [z]


def test_a_joint_table_within_the_cell_cap_but_marginals_over_the_shared_limit_is_declined():
    """kx = ky = 1 and kz = 6144: the joint table is exactly the cell cap (24 KB) and the marginals add 49152 bytes in total beyond the 48 KB block limit."""
    x, y, zs = _inputs(1, 1, G.MAX_CELLS)
    assert x.shape == (2, 64)
    assert G._prepare(x, y, zs, 1) is None


def test_a_small_shape_is_still_prepared():
    """Nothing near either limit: the packed inputs come back."""
    x, y, zs = _inputs(4, 3, 5)
    packed = G._prepare(x, y, zs, 4)
    assert packed is not None and packed[4] == 4 and packed[5] == 3
