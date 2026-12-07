"""Chao-Shen MI KTC entry: four placements, sweep runs in each, the call site equals the host njit function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _chao_shen_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._chao_shen import _joint_chao_shen_mi_njit


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function():
    """Check that call site equals host function."""
    (joint,) = K._sweep_inputs({"n_samples": 40})
    assert K.chao_shen_mi_auto(joint) == pytest.approx(float(_joint_chao_shen_mi_njit(joint)), rel=1e-9, abs=1e-12)


def test_empty_table_gives_zero():
    """Check that empty table gives zero."""
    assert K.chao_shen_mi_auto(np.zeros((0, 3), dtype=np.int64)) == 0.0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
