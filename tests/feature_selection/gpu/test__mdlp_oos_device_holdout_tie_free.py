"""The device cut search on the production holdout equals the production CPU cut search for tie-free columns; columns with repeated values are not sent to the device."""

import numpy as np
import pytest
from numba import njit

from tests.feature_selection.gpu._gpu_support import has_device

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not has_device(cp), reason="no usable CUDA device")

from mlframe.feature_selection.filters._mdlp_oos_honest_njit import holdout_perm_njit, oos_mdlp_cuts_njit
from mlframe.feature_selection.filters._mdlp_oos_honest_twin_gpu import oos_cuts_dev_if_tie_free


@njit
def _seed(s):
    """A fixed generator so the columns are the same on every run."""
    np.random.seed(s)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_tie_free_column_equals_cpu(seed):
    """A column without repeated values gets the same cuts from the device and the host."""
    rng = np.random.default_rng(100 + seed)
    n = 1500
    x = rng.uniform(0, 1, n)
    y = ((x > 0.4) ^ (rng.random(n) < 0.2)).astype(np.int64)
    o = np.lexsort((y, x))
    xs, ys = x[o], y[o]
    _seed(seed)
    ref = oos_mdlp_cuts_njit(xs, ys, 2, 10, 5, 0.0, 5, 0.3)
    _seed(seed)
    perm, nh = holdout_perm_njit(n, 0.3)
    dev = oos_cuts_dev_if_tie_free(xs, ys, perm[:nh], 2, 10, 5, 0.0, 5)
    assert dev is not None
    assert np.array_equal(np.asarray(dev), np.asarray(ref), equal_nan=True)


def test_column_with_repeats_stays_on_cpu():
    """A column with repeated values is left to the host cut search."""
    rng = np.random.default_rng(7)
    n = 1000
    x = np.round(rng.uniform(0, 1, n), 2)
    y = ((x > 0.4) ^ (rng.random(n) < 0.2)).astype(np.int64)
    o = np.lexsort((y, x))
    perm, nh = holdout_perm_njit(n, 0.3)
    assert oos_cuts_dev_if_tie_free(x[o], y[o], perm[:nh], 2, 10, 5, 0.0, 5) is None
