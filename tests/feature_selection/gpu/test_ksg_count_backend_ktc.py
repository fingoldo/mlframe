"""KSG band-count KTC entry: four placements, sweep runs in each, call site equals the host, both device variants agree."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ksg as H
from mlframe.feature_selection.filters import _ksg_count_within_eps_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_host():
    """Check that equals host."""
    x, e = K._sweep_inputs({"n_samples": 20_000})
    np.testing.assert_array_equal(K.count_within_eps_auto(x, e), H._count_within_eps_host(x, e))


def test_device_variants_agree():
    """Check that device variants agree."""
    pytest.importorskip("cupy")
    x, e = K._sweep_inputs({"n_samples": 20_000})
    np.testing.assert_array_equal(K._dev_fn(x, e, variant="sort"), K._dev_fn(x, e, variant="bitonic"))


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=0.0, atol=0.0, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_njit_host_equals_numpy_reference():
    """Check that njit host equals numpy reference."""
    from mlframe.feature_selection.filters import _ksg

    rng = np.random.default_rng(2)
    x = np.round(rng.standard_normal(20_000), 2)  # ties on purpose
    eps = np.abs(rng.standard_normal(20_000)) * 0.05
    assert np.array_equal(_ksg._count_within_eps_host(x, eps), _count_within_eps_numpy(x, eps))


def _count_within_eps_numpy(arr_1d, eps):
    """The numpy reference of the band count: sorted array and two vectorised ``searchsorted`` calls."""
    arr = np.asarray(arr_1d, dtype=np.float64).ravel()
    sorted_arr = np.sort(arr)
    lo_idx = np.searchsorted(sorted_arr, arr - eps + 1e-12, side="left")
    hi_idx = np.searchsorted(sorted_arr, arr + eps - 1e-12, side="right")
    return np.maximum((hi_idx - lo_idx) - 1, 0).astype(np.int64)
