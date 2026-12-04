"""Permutation-test KTC entry: four placements, sweep runs in each, the call site equals the host kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mi_prange_kernel_ktc as K
from mlframe.feature_selection.filters._mi_prange_kernel import _mi_prange_dispatch, _parallel_mi_prange_serial


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_kernel():
    """Check that call site equals host kernel."""
    cx, fx, cy, fy, nperm, mi, seed = K._sweep_inputs({"n_samples": 3_000})
    want = _parallel_mi_prange_serial(cx, fx, cy, fy, nperm, mi, np.uint64(seed))
    assert K.mi_prange_auto(cx, fx, cy, fy, nperm, mi, np.uint64(seed)) == want
    assert _mi_prange_dispatch(cx, fx, cy, fy, nperm, mi, np.uint64(seed)) == want
    assert want[1] == nperm


def test_zero_permutations():
    """Check that zero permutations."""
    cx, fx, cy, fy, _, mi, seed = K._sweep_inputs({"n_samples": 500})
    assert K.mi_prange_auto(cx, fx, cy, fy, 0, mi, np.uint64(seed)) == (0, 0)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
