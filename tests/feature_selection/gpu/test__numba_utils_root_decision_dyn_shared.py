"""Both root-decision kernels (static and dynamic shared memory) give the host verdict exactly, and the dynamic one is the default."""

import numpy as np
import pytest

from tests.feature_selection.gpu.test__numba_utils_root_decision_twin import _MIN_SPLIT, _ALPHA, _ANALYTIC_MIN_N, _ANALYTIC_MIN_CELL, _batch, _needs_gpu

from mlframe.feature_selection.filters._numba_utils_root_decision import root_decision_packed
from mlframe.feature_selection.filters._numba_utils_root_decision_twin_gpu import root_decision_packed_dev

_ARGS = (_MIN_SPLIT, _ALPHA, _ANALYTIC_MIN_N, _ANALYTIC_MIN_CELL)


@pytest.mark.parametrize("variant", ["static", "dyn"])
@pytest.mark.parametrize("seed", [0, 1])
def test_each_variant_matches_host_exactly(variant, seed):
    """Check that each variant matches host exactly."""
    _needs_gpu()
    bits, m, forb, nf = _batch(seed)
    host = np.array([root_decision_packed(bits[k], int(m[k]), forb[k], int(nf[k]), *_ARGS) for k in range(bits.shape[0])], dtype=np.int32)
    dev = root_decision_packed_dev(bits, m, forb, nf, *_ARGS, variant=variant)
    np.testing.assert_array_equal(dev, host)


def test_default_is_the_dynamic_variant():
    """Check that default is the dynamic variant."""
    _needs_gpu()
    bits, m, forb, nf = _batch(0)
    default = root_decision_packed_dev(bits, m, forb, nf, *_ARGS)
    dyn = root_decision_packed_dev(bits, m, forb, nf, *_ARGS, variant="dyn")
    np.testing.assert_array_equal(default, dyn)
