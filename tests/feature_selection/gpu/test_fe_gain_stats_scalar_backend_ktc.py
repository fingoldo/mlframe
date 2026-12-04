"""Plug-in MI and paired standard-error KTC entries: four placements, sweep runs in each, the call sites equal the per-row host computation."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_gain_stats as H
from mlframe.feature_selection.filters import _fe_gain_stats_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F

_ENTRIES = (("mi", K._mi_auto, 1e-8), ("se", K._se_auto, 1e-7))


@pytest.mark.parametrize("spec", [K._MI_SPEC, K._SE_SPEC])
def test_registered_with_four_placements(spec):
    """Check that registered with four placements."""
    assert spec is not None and tuple(spec.residencies) == F.SWEEP_PLACEMENTS


def test_plugin_mi_call_site_equals_per_row_mean():
    """Check that plugin mi call site equals per row mean."""
    codes, y = K._sweep_inputs({"n_samples": 4_000})
    want = float(H.pointwise_mi(codes, 10, y, 2).mean())
    assert H.plugin_mi_of_codes(codes, 10, y, 2) == pytest.approx(want, rel=1e-8, abs=1e-12)


def test_paired_gain_se_call_site_equals_per_row_difference():
    """Check that paired gain se call site equals per row difference."""
    cand, base, y, ky, n_codes = K._se_sweep_inputs({"n_samples": 4_000})
    d = H.pointwise_mi(cand, n_codes, y, ky) - H.pointwise_mi(base, n_codes, y, ky)
    assert H.paired_gain_se(cand, base, y, ky, n_codes) == pytest.approx(float(d.std() / np.sqrt(len(d))), rel=1e-7, abs=1e-12)


def test_non_integer_codes_raise_as_the_host_does():
    """Check that non integer codes raise as the host does."""
    codes = np.asarray([0.0, 1.0, 1.0, 0.0])
    y = np.asarray([0, 1, 1, 0])
    # float codes are not valid input of the host (bincount refuses them): the dispatcher passes them to the host and raises the same error
    with pytest.raises(TypeError):
        H.pointwise_mi(codes, 2, y, 2)
    with pytest.raises(TypeError):
        H.plugin_mi_of_codes(codes, 2, y, 2)


@pytest.mark.parametrize("entry", _ENTRIES, ids=[e[0] for e in _ENTRIES])
@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(entry, scenario):
    """Check that sweep runs in every placement."""
    _, a, rtol = entry
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=rtol, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
