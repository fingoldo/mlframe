"""Grouped-moments KTC entry: four placements, sweep runs in each, the call site equals the pandas groupby, and the grouped-agg features are unchanged."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _grouped_agg_moments_ktc as K
from mlframe.feature_selection.filters import _ktc_fallback as F


def test_registered_with_four_placements():
    """Check that registered with four placements."""
    assert K._SPEC is not None and tuple(K._SPEC.residencies) == F.SWEEP_PLACEMENTS


def test_equals_pandas_groupby():
    """Check that equals pandas groupby."""
    X, codes = K._sweep_inputs({"n_samples": 5_000})
    codes[::17] = -1
    m, s = K.grouped_moments_auto(X, codes)
    ref = K._host(X, codes)
    np.testing.assert_allclose(m, ref[0], atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(s, ref[1], atol=1e-12, equal_nan=True)


def test_batched_call_site_equals_per_column_groupby():
    """Check that batched call site equals per column groupby."""
    from mlframe.feature_selection.filters import _grouped_agg_fe as G

    rng = np.random.default_rng(1)
    n = 3_000
    X = pd.DataFrame({"g": rng.choice(["a", "b", "c", None], n), "u": rng.standard_normal(n), "v": rng.standard_normal(n) * 5})
    X.loc[::13, "u"] = np.nan
    out, _ = G.generate_grouped_agg_features(X, group_cols=["g"], num_cols=["u", "v"], stats=["mean", "std"])
    for c in ["u", "v"]:
        gb = X.groupby("g", observed=True, sort=False)[c]
        key = X["g"].astype(object).where(X["g"].notna(), None)
        want = key.map(gb.mean().to_dict())
        col = next(n_ for n_ in out.columns if c in n_ and "mean" in n_)
        got = out[col].to_numpy()
        ok = X["g"].notna().to_numpy()
        np.testing.assert_allclose(got[ok], want.to_numpy(dtype=float)[ok], atol=1e-9)


@pytest.mark.parametrize("scenario", F.SWEEP_PLACEMENTS)
def test_sweep_runs_in_every_placement(scenario):
    """Check that sweep runs in every placement."""
    a = K._auto
    tuner = F.host_device_sweep(a._owner, a._sweep_host, a._sweep_device, rtol=1e-9, atol=1e-12, repeats=1)
    assert len(tuner(data_in_residency=scenario[0], data_out_residency=scenario[1])) == len(K._SWEEP_ROWS) + 1
