"""Two-sample KS KTC entry: four placements, sweep runs in each, the call site and the device p-value rule equal scipy."""

import numpy as np
import pytest
from scipy.stats import ks_2samp

from mlframe.feature_selection.filters import _ks_stability_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


@pytest.mark.parametrize("n1,n2", [(300, 300), (300, 170), (20_000, 15_000)])
def test_call_site_equals_scipy(n1, n2):
    """Check that call site equals scipy."""
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(n1), rng.standard_normal(n2) + 0.1
    r = ks_2samp(a, b)
    stat, p = K.ks_2samp_auto(a, b)
    assert stat == pytest.approx(float(r.statistic), rel=1e-9, abs=1e-12)
    assert p == pytest.approx(float(r.pvalue), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("n1,n2", [(300, 300), (300, 170), (20_000, 15_000)])
def test_pvalue_rule_equals_scipy(n1, n2):
    """Check that pvalue rule equals scipy."""
    rng = np.random.default_rng(4)
    r = ks_2samp(rng.standard_normal(n1), rng.standard_normal(n2) + 0.2)
    assert K._pvalue_from_statistic(float(r.statistic), n1, n2) == pytest.approx(float(r.pvalue), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
