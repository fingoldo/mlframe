"""Relevance-score KTC entry: four placements, sweep runs in each, the call site equals the host dispatcher for MI, SU, Miller-Madow and Chao-Shen."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.info_theory import _class_mi_kernels_ktc as K
from mlframe.feature_selection.filters.info_theory._class_mi_kernels import compute_relevance_score as host


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._REL_SPEC is not None and tuple(K._REL_SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("use_su,use_mm,use_cs", [(False, False, False), (True, False, False), (False, True, False), (False, False, True)])
def test_call_site_equals_host(use_su, use_mm, use_cs):
    """Check that call site equals host."""
    cx, fx, cy, fy, _ = K._rel_inputs({"n_samples": 20_000})
    got = K.compute_relevance_score_auto(use_su, cx, fx, cy, fy, np.int32, use_mm, use_cs)
    assert abs(got - host(use_su, cx, fx, cy, fy, np.int32, use_mm, use_cs)) <= 1e-12


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._rel_auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._REL_ROWS) + 1
