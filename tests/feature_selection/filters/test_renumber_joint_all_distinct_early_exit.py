"""``_renumber_joint`` stops folding once every row is its own class; the codes and the class count equal the full fold's."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _mi_greedy_cmi_joint as J


def _full_fold(*cols):
    """The fold over every column, without the early exit."""
    joint, mult = J._factorize_dense_njit(np.ascontiguousarray(cols[0], dtype=np.int64))
    for c in cols[1:]:
        joint, mult = J._combine_factorize_njit(joint, np.ascontiguousarray(c, dtype=np.int64), mult)
    return joint, int(mult)


@pytest.mark.parametrize("n_cols", [3, 12, 60])
def test_early_exit_equals_the_full_fold(n_cols):
    """Random 10-level columns: the joint reaches all-distinct after a few columns for 2000 rows; the result is the full fold's."""
    rng = np.random.default_rng(n_cols)
    cols = [rng.integers(0, 10, 2000) for _ in range(n_cols)]
    got = J._renumber_joint(*cols)
    want = _full_fold(*cols)
    np.testing.assert_array_equal(got[0], want[0])
    assert got[1] == want[1]


def test_columns_after_all_distinct_are_not_folded(monkeypatch):
    """Once the first columns make every row distinct, the rest are skipped."""
    n = 500
    cols = [np.arange(n), *[np.random.default_rng(i).integers(0, 3, n) for i in range(5)]]
    calls = []
    real = J._combine_factorize_njit

    def spy(*a):
        """Count the folds, then run the real one."""
        calls.append(1)
        return real(*a)

    monkeypatch.setattr(J, "_combine_factorize_njit", spy)
    joint, mult = J._renumber_joint(*cols)
    assert calls == [] and mult == n
    np.testing.assert_array_equal(joint, np.arange(n))
