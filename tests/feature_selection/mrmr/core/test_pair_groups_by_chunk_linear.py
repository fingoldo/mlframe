"""``_pair_groups_by_chunk`` numbers operands by first appearance and groups pairs by chunk with linear passes; the groups, their order and the positions in each equal the sort-based form's."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mlframe.feature_selection.filters._mrmr_fe_step import _step_pairs_prevalence as SP

_groups = getattr(SP._pair_groups_by_chunk, "__wrapped__", SP._pair_groups_by_chunk)


def _reference(scan_pks, chunk):
    """The sort-based grouping (``np.unique`` first appearance, stable argsort of the chunk key)."""
    flat = np.fromiter(itertools.chain.from_iterable(scan_pks), dtype=np.int64, count=2 * len(scan_pks))
    uniq, first = np.unique(flat, return_index=True)
    rank = np.empty(uniq.size, dtype=np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(uniq.size)
    num = rank[np.searchsorted(uniq, flat)].reshape(-1, 2) // chunk
    lo, hi = num.min(axis=1), num.max(axis=1)
    key = lo * (int(hi.max()) + 1) + hi
    by_key = np.argsort(key, kind="stable")
    pieces = np.split(by_key, np.flatnonzero(np.diff(key[by_key])) + 1)
    heads = sorted(range(len(pieces)), key=lambda j: int(pieces[j][0]))
    return {(int(lo[pieces[j][0]]), int(hi[pieces[j][0]])): pieces[j].tolist() for j in heads}


@pytest.mark.parametrize("n_ops,n_pairs,chunk", [(40, 500, 7), (600, 20000, 50), (5, 30, 1), (10**8, 400, 3)])
def test_groups_equal_the_sort_based_form(n_ops, n_pairs, chunk):
    """Small and large id ranges (the largest takes the sort-based fallback), and a chunk of one."""
    rng = np.random.default_rng(n_pairs)
    pks = [(int(a), int(b)) for a, b in rng.integers(0, n_ops, (n_pairs, 2))]
    got = _groups(pks, chunk)
    want = _reference(pks, chunk)
    assert list(got) == list(want)
    assert got == want


def test_caller_operand_array_gives_the_same_groups():
    """The caller's ``(pairs, 2)`` operand array, passed flat, gives the groups built from the tuples."""
    rng = np.random.default_rng(9)
    pks = [(int(a), int(b)) for a, b in rng.integers(0, 300, (5000, 2))]
    flat = np.asarray(pks, dtype=np.int64).ravel()
    assert _groups(pks, 40, flat) == _groups(pks, 40)
