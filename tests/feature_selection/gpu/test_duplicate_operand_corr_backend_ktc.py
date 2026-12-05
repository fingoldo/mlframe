"""Duplicate-operand rank-correlation KTC entry: four placements, sweep runs in each, call site equals the host loop away from ties."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_auto_escalation_corr_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host_loop():
    """Check that equals host loop."""
    (m,) = K._sweep_inputs({"n_samples": 4_000})
    pairs = [(m[:, 2 * i], m[:, 2 * i + 1]) for i in range(m.shape[1] // 2)]
    np.testing.assert_allclose(K.duplicate_operand_rank_corr_auto(pairs), K._host_pairs_numpy(pairs), atol=1e-12)


def test_empty_batch_and_constant_side_follow_the_host_loop():
    """Check that empty batch and constant side follow the host loop."""
    a = np.arange(100.0)
    # the host ranks a constant column by position (a stable argsort), so its rank correlation with a monotone column is 1: the call site keeps that behaviour
    np.testing.assert_allclose(K.duplicate_operand_rank_corr_auto([(a, np.ones(100))]), K._host_pairs_numpy([(a, np.ones(100))]))
    assert K.duplicate_operand_rank_corr_auto([]).size == 0


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-3, atol=1e-3, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_njit_host_equals_numpy_reference_with_ties_and_missing():
    """Check that njit host equals numpy reference with ties and missing."""
    rng = np.random.default_rng(6)
    pairs = []
    for i in range(5):
        a = np.round(rng.standard_normal(3_000), 1)
        b = a + rng.standard_normal(3_000) * (0.1 if i % 2 else 1.0)
        a[::53] = np.nan
        b[::71] = np.inf
        pairs.append((a, b))
    pairs.append((np.arange(3_000.0), np.ones(3_000)))
    np.testing.assert_allclose(K._host_pairs(pairs), K._host_pairs_numpy(pairs), atol=1e-12)
