"""Joint-table MI KTC entries (one table, a batch of tables): four placements, sweep runs in each, the call sites equal the per-table host function."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _mah_ktc as K
from mlframe.feature_selection.filters._mah import _mi_from_joint
from mlframe.feature_selection.filters._mdlp_honest_bycol_njit import _mi_from_joint as _mi_from_joint_padded

_ENTRIES = (("one", K._one_auto, K._ONE_SWEEP_ROWS), ("batch", K._batch_auto, K._BATCH_SWEEP_ROWS))


@pytest.mark.parametrize("spec", [K._ONE_SPEC, K._BATCH_SPEC])
def test_registered_with_four_placements(spec):
    """Check that registered with four placements."""
    assert spec is not None and tuple(spec.residencies) == F.SWEEP_PLACEMENTS


def test_single_table_call_site_equals_host_function():
    """Check that single table call site equals host function."""
    (joint,) = K._one_sweep_inputs({"n_samples": 40})
    assert K.mi_from_joint_auto(joint) == pytest.approx(float(_mi_from_joint(joint.astype(np.float64))), rel=1e-9, abs=1e-12)
    assert K.mi_from_joint_auto(np.zeros((3, 3))) == 0.0


def test_batch_call_site_equals_per_table_host_function():
    """Check that batch call site equals per table host function."""
    joints, ns = K._batch_sweep_inputs({"n_samples": 50})
    joints[7] = 0
    joints[7, 2, 3] = 5
    ns = joints.sum(axis=(1, 2))
    ns[7] = 5
    got = K.mi_from_joint_batch_auto(joints, ns)
    want = [_mi_from_joint_padded(np.ascontiguousarray(joints[t]), 12, 12, int(ns[t])) if ns[t] > 0 else 0.0 for t in range(len(joints))]
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)


def test_empty_batch_gives_empty_result():
    """Check that empty batch gives empty result."""
    assert K.mi_from_joint_batch_auto(np.zeros((0, 3, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)).shape == (0,)


@pytest.mark.parametrize("entry", _ENTRIES, ids=[e[0] for e in _ENTRIES])
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(entry, scenario):
    """Check that sweep runs in every placement."""
    _, a, rows = entry
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(rows) + 1
