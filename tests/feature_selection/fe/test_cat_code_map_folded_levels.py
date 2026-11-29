"""The code map of a categorical recipe source takes the fold the fit applied after the factorisation (thin levels under ``categorical_fold_strategy="min_support"``, levels above the cap), so a replayed value in a
folded level gets the code the fit used for it (tracker AUD23-08)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters.discretization._categorical_encoding import cap_categorical_cardinality
from mlframe.feature_selection.filters.engineered_recipes._recipe_extract import _codes_from_cat_map, build_category_code_map, fold_adjusted_code_map


def _column(with_nan: bool = False) -> pd.Series:
    """Six levels (40, 30, 20, 5, 2, 3 rows) in a shuffled order, the last two thin; optionally a few NaN cells."""
    rng = np.random.default_rng(0)
    values = np.repeat(np.array(["a", "b", "c", "d", "e", "f"], dtype=object), [40, 30, 20, 5, 2, 3])
    rng.shuffle(values)
    ser = pd.Series(values, dtype=object)
    if with_nan:
        ser.iloc[:4] = np.nan
    return ser


def _fit_codes(ser: pd.Series, min_support: int) -> np.ndarray:
    """What ``categorize_dataset`` does to one column: factorise, shift for NaN, then fold the thin levels."""
    codes = pd.factorize(ser)[0].astype(np.float64)
    if (codes < 0).any():
        codes = codes + 1
    return cap_categorical_cardinality(codes[:, None].copy(), 64, min_support=min_support)[:, 0].astype(np.int64)


@pytest.mark.parametrize("with_nan", [False, True])
def test_the_adjusted_map_replays_the_folded_fit_codes(with_nan):
    """Without the fold the thin levels replay as their own codes; with it every training value replays as the code the fit used."""
    ser = _column(with_nan)
    fitted = _fit_codes(ser, min_support=5)
    plain = build_category_code_map(ser)
    adjusted = fold_adjusted_code_map(plain, ser, fitted)
    replay_plain = _codes_from_cat_map(ser.to_numpy(dtype=object), plain, 99, "t", "c", "clip")
    replay_adjusted = _codes_from_cat_map(ser.to_numpy(dtype=object), adjusted, 99, "t", "c", "clip")
    assert (replay_plain != fitted).any(), "the premise: the unfolded map disagrees with the folded fit codes"
    np.testing.assert_array_equal(replay_adjusted, fitted)


def test_a_map_that_already_matches_is_returned_as_it_is():
    """No fold in the fit: the same dict comes back."""
    ser = _column()
    fitted = pd.factorize(ser)[0].astype(np.int64)
    plain = build_category_code_map(ser)
    assert fold_adjusted_code_map(plain, ser, fitted) is plain


def test_codes_that_are_not_a_function_of_the_value_leave_the_map_alone():
    """Two rows of one raw value with different fitted codes: nothing safe to compose."""
    ser = _column()
    fitted = pd.factorize(ser)[0].astype(np.int64)
    fitted[0] += 7
    plain = build_category_code_map(ser)
    assert fold_adjusted_code_map(plain, ser, fitted) is plain


def test_an_empty_map_is_returned_as_it_is():
    """A numeric source has no map."""
    assert fold_adjusted_code_map({}, pd.Series([1.0, 2.0]), np.array([0, 1])) == {}
