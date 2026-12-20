"""The distinct-id lookup of the ordinal-pattern TE equals the per-row Python lookup, and a row without a pattern is a category of its own (never NaN)."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._ordinal_pattern_fe import (
    NO_PATTERN_KEY,
    _fit_perm_id_te_lookup,
    _lookup_perm_ids,
    apply_ordinal_pattern_te,
    generate_ordinal_pattern_te_features,
)


def _per_row(ids, lookup, default):
    """The per-row Python lookup: a non-finite id is the no-pattern category, ``default`` when the lookup has none."""
    return np.array([lookup.get(int(p), default) if np.isfinite(p) else lookup.get(NO_PATTERN_KEY, default) for p in ids])


def test_lookup_equals_per_row_loop():
    """Seen ids, an unseen id (default), NaN and inf ids with and without a no-pattern entry."""
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 7, 5000).astype(np.float64)
    ids[::11] = np.nan
    ids[5::97] = np.inf
    lookup = {0: 0.1, 1: 0.5, 2: -0.3, 3: 1.25, 4: 0.0}  # ids 5 and 6 are unseen
    for table in (lookup, {**lookup, NO_PATTERN_KEY: 0.77}):
        got = _lookup_perm_ids(ids, table, 0.42)
        np.testing.assert_array_equal(got, _per_row(ids, table, 0.42).astype(got.dtype))
        assert np.isfinite(got).all()
    assert np.allclose(_lookup_perm_ids(ids, lookup, 0.42)[::11], 0.42)


def test_fit_keeps_the_rows_without_a_pattern_as_one_shrunk_category():
    """The no-pattern rows get the shrunk mean of their own labels, like any pattern; no such row, no entry."""
    from mlframe.feature_selection.filters._target_encoding_fe import _smooth

    ids = np.array([0, 0, 1, np.nan, np.nan, np.nan, 1, np.nan], dtype=np.float64)
    y = np.array([1, 0, 1, 1, 1, 0, 0, 1], dtype=np.float64)
    lookup, gm = _fit_perm_id_te_lookup(ids, y, smoothing=2.0)
    assert gm == y.mean()
    assert np.isclose(lookup[NO_PATTERN_KEY], _smooth(0.75, 4.0, gm, 2.0))
    assert NO_PATTERN_KEY not in _fit_perm_id_te_lookup(ids[np.isfinite(ids)], y[np.isfinite(ids)], smoothing=2.0)[0]


def test_tied_integer_columns_give_a_finite_encoding_at_fit_and_replay():
    """Integer columns tie often (madelon's did): the OOF column and its replay are finite, and the tie rows carry their own encoded value."""
    rng = np.random.default_rng(3)
    n = 2000
    X = pd.DataFrame({"a": rng.integers(0, 4, n), "b": rng.integers(0, 4, n), "c": rng.integers(0, 4, n)})
    y = (rng.random(n) < 0.3).astype(np.int64)
    enc, recipes = generate_ordinal_pattern_te_features(X, [("a", "b", "c")], y)
    assert enc.shape[1] == 1
    name = enc.columns[0]
    assert np.isfinite(enc[name].to_numpy()).all()
    replay = apply_ordinal_pattern_te(X, recipes[name])
    assert np.isfinite(replay).all()
    tied = (X["a"] == X["b"]) | (X["b"] == X["c"]) | (X["a"] == X["c"])
    assert tied.any()
    assert np.allclose(replay[tied.to_numpy()], recipes[name]["lookup"][NO_PATTERN_KEY])
