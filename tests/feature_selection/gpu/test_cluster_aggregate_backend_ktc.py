"""Non-linear cluster-aggregate KTC entry: four placements, sweep runs in each, the call site equals the numpy reducers."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _cluster_aggregate_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters._cluster_aggregate import _apply_method_nonlinear
from mlframe.feature_selection.filters._cluster_aggregate_nonlinear import apply_method_nonlinear_host

_METHODS = ["median", "median_z", "signed_max_abs", "signed_l2_sum"]


def _numpy_oracle(Z, method):
    """The numpy form the numba host replaced."""
    if method in ("median", "median_z"):
        return np.asarray(np.median(Z, axis=1))
    if method == "signed_max_abs":
        abs_z = np.abs(Z)
        idx = np.argmax(abs_z, axis=1)
        rows = np.arange(Z.shape[0])
        signs = np.sign(Z[rows, idx])
        signs = np.where(signs == 0.0, 1.0, signs)
        return np.asarray(signs * abs_z[rows, idx])
    return np.asarray(np.sum(np.sign(Z) * (Z**2), axis=1))


def _matrix(n, k, seed=0):
    """Matrix."""
    z = np.random.default_rng(seed).standard_normal((n, k))
    z[0, :] = 0.0
    z[1, :] = np.round(z[1, :])
    return z


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("k", [1, 4, 7])
def test_host_kernel_equals_numpy_oracle(method, k):
    """Check that host kernel equals numpy oracle."""
    z = _matrix(500, k)
    np.testing.assert_allclose(apply_method_nonlinear_host(z, method), _numpy_oracle(z, method), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", _METHODS)
def test_call_site_equals_numpy_oracle(method):
    """Check that call site equals numpy oracle."""
    z = _matrix(3_000, 6, seed=1)
    np.testing.assert_allclose(_apply_method_nonlinear(z, method), _numpy_oracle(z, method), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("method", _METHODS)
def test_nan_row_gives_nan_like_numpy(method):
    """Check that nan row gives nan like numpy."""
    z = _matrix(50, 5)
    z[3, 2] = np.nan
    got = apply_method_nonlinear_host(z, method)
    want = _numpy_oracle(z, method)
    assert np.isnan(got[3]) == np.isnan(want[3])
    np.testing.assert_allclose(np.delete(got, 3), np.delete(want, 3), rtol=1e-12, atol=1e-12)


def test_float32_keeps_dtype_and_unknown_method_raises():
    """Check that float32 keeps dtype and unknown method raises."""
    z = _matrix(200, 5).astype(np.float32)
    assert _apply_method_nonlinear(z, "median").dtype == np.float32
    with pytest.raises(ValueError):
        _apply_method_nonlinear(z, "bogus")


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
