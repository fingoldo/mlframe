"""Non-finite-column score KTC entry: four placements, sweep runs in each, the call site equals the pandas loop."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _ktc_fallback as F
from mlframe.feature_selection.filters import _orthogonal_meta_scorer_nonfinite_ktc as K


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_pandas_loop_and_constant_column_is_nan():
    """Check that equals pandas loop and constant column is nan."""
    cols, y = K._sweep_inputs({"n_samples": 3_000})
    cols[:, 0] = 1.0
    got = K.nonfinite_column_scores_auto(cols, y)
    np.testing.assert_allclose(got, _host_pandas(cols, y), atol=1e-9, equal_nan=True)
    assert np.isnan(got[0]).all()


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-9, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1


def test_njit_host_equals_pandas_reference_with_ties_and_missing():
    """Check that njit host equals pandas reference with ties and missing."""
    rng = np.random.default_rng(4)
    n = 5_000
    cols = np.round(rng.standard_normal((n, 6)), 1)  # ties on purpose
    cols[rng.random((n, 6)) < 0.05] = np.nan
    cols[:, 5] = 3.0
    y = np.round(rng.standard_normal(n), 1)
    y[::97] = np.nan
    np.testing.assert_allclose(K._host(cols, y), _host_pandas(cols, y), atol=1e-9, equal_nan=True)


def _host_pandas(cols, y):
    """The pandas reference: pairwise-complete Spearman and Pearson of ``|x - mean(x)|`` per column."""
    import pandas as pd

    ys = pd.Series(np.asarray(y))
    out = np.full((cols.shape[1], 2), np.nan)
    for j in range(cols.shape[1]):
        col = pd.Series(cols[:, j])
        out[j, 0] = float(col.corr(ys, method="spearman"))
        out[j, 1] = float((col - float(col.mean())).abs().corr(ys, method="pearson"))
    return out
