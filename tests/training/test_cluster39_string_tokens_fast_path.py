"""Cluster 39 regression: string arrays tokenise without a per-row Python call and give the same tokens as the per-value path (audit 2026-11-20, finding 39-F44)."""

import numpy as np

from mlframe.training.feature_handling import _target_encoders_canon as canon


def test_string_object_array_tokens_match_the_per_value_path():
    """Object str arrays with None / NaN give the tokens the per-value loop gave."""
    values = np.array(["a", None, "b", float("nan"), "a", "1"], dtype=object)
    expected = np.array(
        [canon._NULL_SENTINEL if v is None or (isinstance(v, float) and v != v) else canon._canonical_cat_token(v) for v in values], dtype=object
    )
    assert canon._is_all_strings(values)
    assert canon._ndarray_tokens(values).tolist() == expected.tolist()


def test_mixed_object_array_keeps_the_canonical_int_float_merge():
    """Control: an object array of 1 and 1.0 is not a string array and still collapses both to '1'."""
    values = np.array([1, 1.0, "x"], dtype=object)
    assert not canon._is_all_strings(values)
    assert canon._ndarray_tokens(values).tolist() == ["1", "1", "x"]


def test_unicode_array_is_a_string_array():
    """A fixed-width unicode array takes the fast path and returns its own strings."""
    values = np.array(["p", "q", "p"])
    assert canon._is_all_strings(values)
    assert canon._ndarray_tokens(values).tolist() == ["p", "q", "p"]
