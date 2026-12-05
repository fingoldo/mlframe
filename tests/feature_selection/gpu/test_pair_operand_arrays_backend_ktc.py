"""Pair operand arrays KTC entry: four placements, sweep runs in each, the call site equals the combinations order."""

import itertools

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _pair_operand_arrays_ktc as K
from mlframe.feature_selection.filters._pair_operand_arrays import pair_operand_arrays


def _numpy_reference(k_vars: np.ndarray) -> tuple:
    """The row-by-row numpy fill: the oracle of the tests."""
    k_vars = np.asarray(k_vars, dtype=np.int64)
    k = int(k_vars.shape[0])
    pa = np.empty(k * (k - 1) // 2, dtype=np.int64)
    pb = np.empty_like(pa)
    pos = 0
    for i in range(k - 1):
        width = k - 1 - i
        pa[pos : pos + width] = k_vars[i]
        pb[pos : pos + width] = k_vars[i + 1 :]
        pos += width
    return pa, pb


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("k", [0, 1, 2, 7, 300])
def test_call_site_equals_numpy_reference(k):
    """Check that call site equals numpy reference."""
    kv = np.random.default_rng(1).permutation(5 * k + 3)[:k].astype(np.int64)
    pa, pb = pair_operand_arrays(kv)
    ra, rb = _numpy_reference(kv)
    np.testing.assert_array_equal(pa, ra)
    np.testing.assert_array_equal(pb, rb)
    assert pa.dtype == np.int64 and pa.flags.c_contiguous and pb.flags.c_contiguous


def test_order_is_itertools_combinations():
    """Check that order is itertools combinations."""
    kv = np.asarray([9, 4, 7, 1, 3], dtype=np.int64)
    pa, pb = K.pair_operand_arrays_auto(kv)
    assert list(zip(pa.tolist(), pb.tolist())) == list(itertools.combinations(kv.tolist(), 2))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
