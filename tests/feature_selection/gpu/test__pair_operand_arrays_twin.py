"""Device pair operands match the host `pair_operand_arrays` exactly, for two sizes of variable set."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Import cupy (skipping the test if it is missing) and skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._pair_operand_arrays import pair_operand_arrays
from mlframe.feature_selection.filters._pair_operand_arrays_twin_gpu import pair_operand_arrays_gpu


@pytest.mark.parametrize("seed,k", [(0, 37), (1, 5)])
def test_pair_operands_device_matches_host(seed, k):
    """The device pair operand arrays equal the host ``pair_operand_arrays`` exactly for a random variable subset of size ``k``."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    kv = rng.permutation(1000)[:k]
    ha, hb = pair_operand_arrays(kv)
    dev = pair_operand_arrays_gpu(kv)
    assert dev is not None
    da, db = dev
    assert np.array_equal(ha, da) and np.array_equal(hb, db)
