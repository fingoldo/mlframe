"""Large float16 columns fall back to numpy in ``searchsorted_right``, and ``ContentMemo`` computes outside its lock."""

import threading

import numpy as np

from mlframe.feature_selection.filters._fast_host_ops import ContentMemo, searchsorted_right


def test_float16_large_column_matches_numpy() -> None:
    """A float16 column above the parallel threshold with float16 edges gives numpy's answer instead of a numba typing error."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=300_000).astype(np.float16)
    edges = np.sort(rng.normal(size=9)).astype(np.float16)
    np.testing.assert_array_equal(searchsorted_right(edges, x), np.searchsorted(edges, x, side="right"))


def test_memo_compute_may_reenter_the_memo() -> None:
    """A compute that itself calls ``get_or_compute`` finishes (a held non-reentrant lock would hang it)."""
    memo = ContentMemo(4)
    inner = np.arange(5)
    result: list = []

    def outer_compute(a: np.ndarray) -> np.ndarray:
        """Re-enter the memo with a different tag."""
        return memo.get_or_compute("inner", inner, lambda v: v * 2) + a.sum()

    t = threading.Thread(target=lambda: result.append(memo.get_or_compute("outer", np.ones(3), outer_compute)), daemon=True)
    t.start()
    t.join(20)
    assert result, "get_or_compute deadlocked on re-entry"
    np.testing.assert_array_equal(result[0], inner * 2 + 3)
