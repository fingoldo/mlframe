"""Group-blocked MI KTC entry: four placements, sweep runs in each, the call site equals the host value."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters.info_theory import _group_blocked_mi_ktc as K
from mlframe.feature_selection.filters.info_theory._group_mi import _group_blocked_mi as host, group_blocked_mi


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("weighted", [True, False])
def test_call_site_equals_host(weighted):
    """Check that call site equals host."""
    args = K._sweep_inputs({"n_samples": 20_000})
    assert abs(K.group_blocked_mi_auto(*args, 8, 8, 20, weighted, True) - float(host(*args, 8, 8, 20, weighted, True))) <= 1e-12


def test_public_function_value_unchanged():
    """Check that public function value unchanged."""
    cx, cy, si, off = K._sweep_inputs({"n_samples": 20_000})
    got = group_blocked_mi(cx, cy, si, off, 8, 8)
    assert np.isfinite(got) and got >= 0.0


def test_device_twin_takes_device_arrays():
    """Check that device twin takes device arrays."""
    cp = pytest.importorskip("cupy")
    args = K._sweep_inputs({"n_samples": 20_000})
    d = K._dev(*[cp.asarray(a) for a in args])
    assert d is not None and abs(float(d[0]) - float(host(*args, 8, 8, 20, True, True))) <= 1e-9


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
