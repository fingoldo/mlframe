"""Missing values and non-finite group statistics in the grouped feature families."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._grouped_agg_fe import apply_grouped_agg, generate_grouped_agg_features
from mlframe.feature_selection.filters._grouped_coerce_shared import _KEY_PREP, broadcast_lookup, clear_key_prep_cache
from mlframe.feature_selection.filters._grouped_quantile_fe import apply_target_aware_group_bin, generate_target_aware_group_bins


def test_all_nan_group_takes_the_global_statistic():
    """A group whose column is all NaN gets the global mean, like an unseen group, not 0.0."""
    rng = np.random.default_rng(0)
    n = 300
    g = np.where(np.arange(n) % 3 == 0, "A", "B")
    x = 1e6 + rng.standard_normal(n)
    x[g == "A"] = np.nan
    X = pd.DataFrame({"g": g, "x": x})
    enc, recipes = generate_grouped_agg_features(X, ["g"], ["x"], stats=("mean",))
    name = next(c for c in enc.columns if c.startswith("grpagg_mean"))
    a_rows = enc.loc[g == "A", name].to_numpy()
    assert a_rows.size > 0
    assert np.all(a_rows > 5e5)
    replay = apply_grouped_agg(X, recipes[name])
    assert np.all(replay[g == "A"] > 5e5)


def test_nan_x_is_encoded_as_bin_zero_at_fit_and_replay():
    """A missing numeric value maps to position 0.0 (not the top cell) in the fit encoding and in the replay."""
    rng = np.random.default_rng(1)
    n = 600
    g = np.where(np.arange(n) % 2 == 0, "a", "b")
    x = rng.standard_normal(n)
    y = (x > 0).astype(int)
    x[::7] = np.nan
    X = pd.DataFrame({"g": g, "x": x})
    enc, recipes = generate_target_aware_group_bins(X, y, ["g"], ["x"], n_bins=4, n_folds=3)
    assert enc.shape[1] == 1
    name = enc.columns[0]
    nan_rows = np.isnan(x)
    assert nan_rows.any()
    assert np.all(enc.loc[nan_rows, name].to_numpy() == 0.0)
    replay = apply_target_aware_group_bin(X, recipes[name])
    assert np.all(replay[nan_rows] == 0.0)


def test_list_keys_bypass_the_identity_cache():
    """A list of keys is converted to a fresh array per call, so it must not fill the identity-keyed prep cache."""
    clear_key_prep_cache()
    out = broadcast_lookup(["a", "b", "a"], {"a": 1.0, "b": 2.0}, 0.0)
    np.testing.assert_allclose(out, [1.0, 2.0, 1.0])
    assert len(_KEY_PREP) == 0
    arr = np.array(["a", "b", "a"], dtype=object)
    broadcast_lookup(arr, {"a": 1.0}, 0.0)
    assert len(_KEY_PREP) == 1
    clear_key_prep_cache()
