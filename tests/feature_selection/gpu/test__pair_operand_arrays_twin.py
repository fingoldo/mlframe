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


@pytest.mark.parametrize("block", [1, 7, 64])
def test_pair_operands_blocked_launches_equal_host(monkeypatch, block):
    """A block of pairs smaller than the triangle (several launches, uneven last block) gives the same arrays as the host."""
    _needs_gpu()
    import mlframe.feature_selection.filters._pair_operand_arrays_twin_gpu as twin

    monkeypatch.setattr(twin, "_BLOCK_PAIRS", block)
    kv = np.random.default_rng(3).permutation(500)[:23]
    host_a, host_b = pair_operand_arrays(kv)
    dev_a, dev_b = pair_operand_arrays_gpu(kv)
    np.testing.assert_array_equal(dev_a, host_a)
    np.testing.assert_array_equal(dev_b, host_b)
