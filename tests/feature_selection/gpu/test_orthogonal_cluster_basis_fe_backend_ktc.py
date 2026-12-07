"""Cluster linear-aggregate KTC entry: four placements, sweep runs in each, the njit host equals the numpy oracle and the call site equals the host."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _orthogonal_cluster_basis_fe_ktc as K
from mlframe.feature_selection.filters._orthogonal_cluster_basis_fe import compute_cluster_aggregate


def _numpy_replay(block, mean, std, signs, weights):
    """The numpy form of the linear replay kept as the oracle of the njit host."""
    mean, std, signs, weights = (np.asarray(v) for v in (mean, std, signs, weights))
    filled = np.where(np.isfinite(block), block, mean)
    z = ((filled - mean) / np.where(std > 0.0, std, 1.0)) * signs
    return np.nan_to_num(z @ weights, nan=0.0, posinf=0.0, neginf=0.0)


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_njit_host_equals_numpy_oracle():
    """Check that njit host equals numpy oracle."""
    args = K._sweep_inputs({"n_samples": 5_000})
    np.testing.assert_allclose(K._host(*args), _numpy_replay(*args), rtol=1e-9, atol=1e-12)


def test_call_site_equals_numpy_oracle():
    """Check that call site equals numpy oracle."""
    args = K._sweep_inputs({"n_samples": 4_000})
    np.testing.assert_allclose(K.cluster_linear_aggregate_auto(*args), _numpy_replay(*args), rtol=1e-9, atol=1e-12)


def test_replay_through_compute_cluster_aggregate():
    """Check that replay through compute cluster aggregate."""
    block, mean, std, signs, weights = K._sweep_inputs({"n_samples": 3_000})
    X = pd.DataFrame(block, columns=[f"c{j}" for j in range(block.shape[1])])
    stats = {"member_mean": list(mean), "member_std": list(std), "signs": list(signs), "weights": list(weights)}
    got = compute_cluster_aggregate(X, list(X.columns), stats=stats)
    np.testing.assert_allclose(got, _numpy_replay(block, mean, std, signs, weights), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
