"""Target-encoding moments KTC entry: four placements, sweep runs in each, the call site equals the njit kernel."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _target_encoding_fe_ktc as K
from mlframe.feature_selection.filters._target_encoding_fe import _per_cat_centered_moments_njit


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_njit_kernel_with_empty_categories():
    """Check that call site equals njit kernel with empty categories."""
    inv, y, n_cats = K._sweep_inputs({"n_samples": 5_000})
    got = K.per_cat_centered_moments_auto(inv, y, n_cats)
    want = _per_cat_centered_moments_njit(inv, y, n_cats)
    assert len(got) == 5
    for g, w in zip(got, want):
        np.testing.assert_allclose(g, w, rtol=1e-6, atol=1e-8)
    assert got[0][-1] == 0.0 and got[1][-1] == 0.0


def test_centred_moments_match_numpy_per_category():
    """Check that centred moments match numpy per category."""
    inv, y, n_cats = K._sweep_inputs({"n_samples": 2_000})
    cnt, mean, m2, _, _ = K.per_cat_centered_moments_auto(inv, y, n_cats)
    c = 5
    sel = y[inv == c]
    assert cnt[c] == sel.size
    np.testing.assert_allclose(mean[c], sel.mean(), rtol=1e-9)
    np.testing.assert_allclose(m2[c], ((sel - sel.mean()) ** 2).sum(), rtol=1e-6)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-6, atol=1e-8, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
