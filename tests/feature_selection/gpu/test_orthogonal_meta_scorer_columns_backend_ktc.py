"""Meta-scorer column proxy KTC entry: four placements, sweep runs in each, the call site equals the host function and the per-column pandas oracle."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _orthogonal_meta_scorer_columns_ktc as K
from mlframe.feature_selection.filters._orthogonal_meta_scorer_fe import _dcor_proxy_columns


def _host_numpy(A, y):
    """Per column ``max(|Spearman|, |Pearson(|x - mean|, y)|)`` by pandas, the finite ones only: the oracle."""
    ys = pd.Series(y)
    out = []
    for j in range(A.shape[1]):
        x = pd.Series(A[:, j])
        cands = [abs(r) for r in (x.corr(ys, method="spearman"), (x - x.mean()).abs().corr(ys)) if np.isfinite(r)]
        if cands:
            out.append(max(cands))
    return np.asarray(out, dtype=np.float64)  # Intentional float64: statistic output


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_call_site_equals_host_function_and_oracle():
    """Check that call site equals host function and oracle."""
    A, y = K._sweep_inputs({"n_samples": 3_000})
    A[:, 2] = 1.0
    got = K.dcor_proxy_columns_auto(A, y)
    np.testing.assert_array_equal(got, _dcor_proxy_columns(A, y))
    np.testing.assert_allclose(got, _host_numpy(A, y), atol=1e-9)
    assert got.shape[0] == A.shape[1] - 1


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
