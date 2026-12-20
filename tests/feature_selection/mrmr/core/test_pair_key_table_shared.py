"""The 2-tuple keys of the sorted pair view are parsed once per pair scoring and shared by the dominant-pair prescan and the eligible-pair filter (each parsed the same 500000 keys)."""

import sys

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_prevalence as sp
from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_rank as sr


def _sorted_view(n_ops: int = 30, seed: int = 0, triples: bool = True) -> dict:
    """A sorted MI view like ``sort_dict_by_value(cached_MIs)``: singles, pairs and (optionally) a few triples, ascending by value."""
    rng = np.random.default_rng(seed)
    d = {(i,): float(rng.random()) for i in range(n_ops)}
    for i in range(n_ops):
        for j in range(i + 1, n_ops):
            d[(i, j)] = float(rng.random())
    if triples:
        d[(0, 1, 2)] = 0.5
        d[(3, 4, 5)] = 0.25
    for i in range(0, 4):
        d[(i,)] = 0.0  # zero-MI singles: pairs of them reach the zero-sum list
    return dict(sorted(d.items(), key=lambda kv: kv[1]))


@pytest.mark.parametrize("triples", [True, False])
def test_the_table_holds_the_pairs_their_array_and_values_in_view_order(triples):
    """The table lists the 2-tuple keys in view order with their int64 array and the dtype ``np.array`` gives their values."""
    view = _sorted_view(triples=triples)
    keys, arr, vals = sp.pair_key_table(view)
    want = [(k, v) for k, v in view.items() if len(k) == 2]
    assert keys == [k for k, _ in want]
    assert arr.dtype == np.int64 and arr.tolist() == [list(k) for k, _ in want]
    assert vals.dtype == np.array([v for _, v in want]).dtype and vals.tolist() == [v for _, v in want]
    assert sp.pair_key_table({(1,): 0.1}) is None and sp.pair_key_table({}) is None
    assert sp.pair_key_table(list(view))[2] is None  # not a mapping: no values


def test_the_eligible_filter_gives_the_same_lists_with_the_shared_table():
    """The eligible-pair filter returns the same lists, zero-sum pairs included, from the shared table as from its own parse."""
    view = _sorted_view()
    checked = {(0, 1), (5, 7)}
    nums = set(range(28))
    own = sr._eligible_pairs(view, view, checked, nums, with_zero=True)
    shared = sr._eligible_pairs(view, view, checked, nums, with_zero=True, pair_table=sp.pair_key_table(view))
    assert own == shared
    assert own[6], "the fixture reaches the zero-sum list"


def test_the_prescan_gives_the_same_keys_with_the_shared_table_and_carries_their_array():
    """The prescan keeps the same keys from the shared table, with and without a visit cap, and its result carries their array."""
    view = _sorted_view()
    rng = np.random.default_rng(1)
    ops = {i: rng.standard_normal(50) for i in range(30) if i != 9}  # operand 9 cannot be read: its pairs are left out
    nums = set(range(28))
    for cap in (0, 40):
        own = sp._collect_prescan_pair_keys(view, view, None, nums, ops.get, 50, cap)
        shared = sp._collect_prescan_pair_keys(view, view, None, nums, ops.get, 50, cap, pair_table=sp.pair_key_table(view))
        assert list(own) == list(shared) and own
        for got in (own, shared):
            assert got.arr.tolist() == [list(k) for k in got]


def test_the_scan_reads_the_carried_array_and_parses_a_stale_one():
    """The usability scan reads a carried array that covers the list and parses the keys when it does not."""
    view = _sorted_view()
    keys, arr, _ = sp.pair_key_table(view)
    pks = sp._PairKeyList(keys)
    pks.arr = arr
    assert sp._pair_array_of(pks) is arr
    pks.append((1, 2))  # the carried array no longer covers the list
    got = sp._pair_array_of(pks)
    assert got is not arr and got.tolist() == [list(k) for k in pks]
    assert sp._pair_array_of(list(keys)).tolist() == arr.tolist()


def test_a_fit_parses_the_pair_keys_once_per_pair_scoring(monkeypatch):
    """Every parse of the pair keys in a fit comes from the pair-gate setup: neither the prescan nor the eligible filter parses on its own."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    callers: list = []
    orig = sp.pair_key_table

    def spy(view):
        """Record the caller of each parse."""
        callers.append(sys._getframe(1).f_code.co_name)
        return orig(view)

    monkeypatch.setattr(sp, "pair_key_table", spy)
    monkeypatch.setattr(sr, "pair_key_table", spy)
    rng = np.random.default_rng(3)
    n = 3000
    df = pd.DataFrame({c: rng.uniform(0.5, 3.0, n) for c in "abcdef"})
    y = pd.Series(df["a"] ** 2 / df["b"] + np.log(df["c"]) * df["d"] + rng.normal(0, 0.05, n), name="y")
    MRMR.clear_fit_cache()
    MRMR(verbose=0, n_jobs=1, random_state=0).fit(df, y)
    assert callers, "the fit scored pairs"
    assert set(callers) == {"_pair_gate_setup"}, callers


def test_the_eligible_pairs_carry_their_array_and_the_gate_pass_and_grouping_read_it(monkeypatch):
    """The eligible pairs carry their ``(n, 2)`` array; the gate pass and the asymmetric grouping read it instead of parsing the tuples, with the results of a plain list."""
    from mlframe.feature_selection.filters._mrmr_fe_step import _pair_admission_batch as pab

    view = _sorted_view(n_ops=40, seed=3)
    cached = dict(view)
    nums = set(range(40))
    pairs = sr._eligible_pairs(view, cached, {(5, 6)}, nums)[0]
    assert isinstance(pairs, sp._PairKeyList) and pairs.arr.tolist() == [list(p) for p in pairs]
    plain = list(pairs)
    groups_carried = pab._asymmetric_groups(pairs, {1, 7})
    groups_plain = pab._asymmetric_groups(plain, {1, 7})
    assert groups_carried == groups_plain and groups_carried
    assert sp._pair_array_of(pairs) is pairs.arr
    returned: list = []
    real = sp._pair_array_of
    monkeypatch.setattr(sp, "_pair_array_of", lambda pks: returned.append(real(pks)) or returned[-1])
    pab._asymmetric_groups(pairs, {1, 7})
    assert len(returned) == 1 and returned[0] is pairs.arr, "the grouping parsed the tuples although the list carries its array"


def test_the_prescan_timer_wraps_the_prescan_and_leaves_the_key_list_a_class():
    """The ``stage:pair_prescan_keys`` timer wraps ``_collect_prescan_pair_keys``; the key list stays a class (a timer on it made every construction a timed stage and broke ``isinstance``)."""
    assert isinstance(sp._PairKeyList, type) and issubclass(sp._PairKeyList, list)
    assert getattr(sp._collect_prescan_pair_keys, "__wrapped__", None) is not None


def _mi_dict(n: int, seed: int, mixed: bool = False) -> dict:
    """A pool of ``n`` pair keys and a few single and triple keys with rounded MI values (ties), Python floats unless ``mixed`` puts numpy floats among them."""
    rng = np.random.default_rng(seed)
    keys = [(int(a), int(b)) for a, b in rng.integers(0, 400, (n, 2))] + [(3,), (1, 2, 3)]
    vals = np.round(rng.random(len(keys)), 3).tolist()
    if mixed:
        vals[5], vals[9] = np.float32(0.5), np.float64(0.25)
    return dict(zip(keys, vals))


@pytest.mark.parametrize("mixed", [False, True])
def test_value_ordered_view_reads_like_the_sorted_dict(mixed):
    """The view gives what ``sort_dict_by_value`` gives to every reader of the pair scans: iteration, keys (also reversed), values (the same objects' types), items, lookups and the pair key table."""
    from pyutilz.pythonlib import sort_dict_by_value

    d = _mi_dict(5000, 4, mixed)
    view = sp.value_ordered_view(d, sort_dict_by_value)
    want = sort_dict_by_value(d)
    assert isinstance(view, sp._ValueOrderedPairs), "a large float pool did not get the view"
    assert len(view) == len(want) and list(view) == list(want)
    assert list(reversed(view.keys())) == list(reversed(want.keys()))
    assert list(view.items()) == list(want.items())
    assert [type(v) for v in view.values()] == [type(v) for v in want.values()]
    key = next(iter(d))
    assert view[key] == want[key] and key in view and (10**9, 10**9) not in view
    got_t, want_t = sp.pair_key_table(view), sp.pair_key_table(want)
    assert got_t[0] == want_t[0]
    np.testing.assert_array_equal(got_t[1], want_t[1])
    np.testing.assert_array_equal(got_t[2], want_t[2])
    assert got_t[2].dtype == want_t[2].dtype


def test_value_ordered_view_leaves_other_pools_and_sorts_to_the_sort():
    """A small pool, a NaN value, a non-float value or another sort function get the sort's own dict."""
    from pyutilz.pythonlib import sort_dict_by_value

    small = _mi_dict(100, 5)
    with_nan = _mi_dict(5000, 6)
    with_nan[next(iter(with_nan))] = float("nan")
    with_int = _mi_dict(5000, 7)
    with_int[next(iter(with_int))] = 3
    for d in (small, with_nan, with_int):
        got = sp.value_ordered_view(d, sort_dict_by_value)
        assert type(got) is dict
        assert list(got.items()) == list(sort_dict_by_value(d).items())
    calls = []
    other = sp.value_ordered_view(_mi_dict(5000, 8), lambda dd: (calls.append(1), dict(dd))[1])
    assert calls == [1] and type(other) is dict
