"""The refit of the binned numeric aggregate winners calls the family once per (group, aggregate) pair; what does not depend on the pair (the fold split of the rows and the target codes for the group relevance proxy) is made once per (rows, seed) / target content and gives the same result as made each time."""

from collections import OrderedDict

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _binned_numeric_agg_fe as B


def _frame(n=3000, seed=0):
    """Numeric columns with a group effect on the target."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"c{i}": rng.standard_normal(n).astype(np.float32) for i in range(5)})
    y = ((X["c0"].to_numpy() > 0) ^ (X["c2"].to_numpy() > 0.3)).astype(np.float32)
    return X, y


def test_the_fold_layout_is_the_legacy_split_and_shared_between_calls():
    """Same ids as ``fold_ids[rng.permutation(n)] = arange(n) % n_folds`` of the call, the second request returns the same object, the arrays cannot be written."""
    n, folds, seed = 5000, 5, 3
    ids, tests = B._fold_layout(n, folds, seed)
    ref = np.empty(n, dtype=np.int64)
    ref[np.random.default_rng(seed).permutation(n)] = np.arange(n) % folds
    assert np.array_equal(ids, ref)
    assert all(np.array_equal(tests[f], np.where(ref == f)[0]) for f in range(folds))
    again_ids, again_tests = B._fold_layout(n, folds, seed)
    assert again_ids is ids and again_tests is tests
    assert not ids.flags.writeable and not tests[0].flags.writeable
    assert not np.array_equal(B._fold_layout(n, folds, seed + 1)[0], ids)


def test_a_fresh_fold_layout_memo_recomputes_the_same_layout_and_stays_bounded(monkeypatch):
    """The memo is only a cache: starting from an empty one (or after an entry was evicted) gives equal arrays; the memo never holds more than its bound."""
    monkeypatch.setattr(B, "_FOLD_LAYOUT_MEMO", OrderedDict())
    ids, tests = B._fold_layout(2000, 4, 7)
    assert list(B._FOLD_LAYOUT_MEMO) == [(2000, 4, 7)]
    B._FOLD_LAYOUT_MEMO.clear()
    again_ids, again_tests = B._fold_layout(2000, 4, 7)
    assert again_ids is not ids and np.array_equal(again_ids, ids) and all(np.array_equal(a, b) for a, b in zip(again_tests, tests))
    for seed in range(B._MEMO_ENTRIES + 3):
        B._fold_layout(2000, 4, 100 + seed)
    assert len(B._FOLD_LAYOUT_MEMO) == B._MEMO_ENTRIES


def test_target_codes_are_memoised_by_content_and_follow_a_changed_target():
    """The same target gives the same (shared) codes; an in-place edit of the target gives new codes, never the old ones."""
    _, y = _frame()
    first = B._group_selection_y_codes(y)
    assert np.array_equal(first, B._group_selection_y_codes_uncached(np.asarray(y, dtype=np.float64)))
    assert B._group_selection_y_codes(y) is first
    y2 = y.copy()
    y2[:1500] = 1.0 - y2[:1500]
    assert not np.array_equal(B._group_selection_y_codes(y2), first)


def test_a_narrowed_family_call_returns_the_same_columns_twice():
    """Two identical narrowed calls (the second served by the memos) give identical columns and recipes."""
    X, y = _frame()
    kw = dict(group_num_cols=("c0",), agg_num_cols=("c1",), stats=("mean", "std"), n_folds=4, random_state=1, mi_gate=False, redundancy_gate=False, min_cmi_gain=-1e9, max_pairs=None)
    a = B.binned_numeric_agg_with_recipes(X, y, **kw)
    b = B.binned_numeric_agg_with_recipes(X, y, **kw)
    assert a[1] == b[1] and len(a[1]) >= 1
    for name in a[1]:
        np.testing.assert_array_equal(np.asarray(a[0][name]), np.asarray(b[0][name]))
