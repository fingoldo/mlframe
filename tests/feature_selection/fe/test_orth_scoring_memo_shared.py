"""The raw-column MI baseline memo of the orthogonal families is one table per fit scope, visible to every thread."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_mi_backends as backends
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as memo


def _data() -> "tuple[list, np.ndarray, np.ndarray]":
    """Six float32 columns, the first informative, and a binary target."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4000, 6)).astype(np.float32)
    y = (X[:, 0] + 0.5 * rng.standard_normal(4000) > 0).astype(np.int64)
    return [f"c{j}" for j in range(6)], X, y


def test_second_family_reads_the_baseline_from_the_table(monkeypatch):
    """Inside a scope the columns are scored once: a second caller on a pool thread, with a copy of the matrix and a column subset, launches nothing and gets the same values."""
    cols, X, y = _data()
    want = memo.cached_raw_mi_baseline(cols, X, y, nbins=10)  # outside a scope: a plain batch call
    widths = []
    real = backends._mi_classif_batch

    def spy(mat, *args, **kwargs):
        """Record the width of each batch MI call."""
        widths.append(int(mat.shape[1]))
        return real(mat, *args, **kwargs)

    monkeypatch.setattr(backends, "_mi_classif_batch", spy)
    with memo.orth_scoring_memo_scope():
        first = memo.cached_raw_mi_baseline(cols, X, y, nbins=10)
        with ThreadPoolExecutor(max_workers=2) as pool:
            second = pool.submit(memo.cached_raw_mi_baseline, cols[1:4], np.ascontiguousarray(X[:, 1:4]).copy(), y.copy(), nbins=10).result()
        with memo.orth_scoring_memo_scope():  # a nested scope reuses the table and does not clear it on exit
            pass
        third = memo.cached_raw_mi_baseline(cols[:2], X[:, :2], y, nbins=10)
    assert widths == [6]
    assert first == want
    assert second == {c: want[c] for c in cols[1:4]} and third == {c: want[c] for c in cols[:2]}
    assert memo._SCORING_MEMO["cache"] is None and memo._SCORING_MEMO["depth"] == 0
    assert max(want, key=want.get) == "c0"


def test_column_keys_follow_the_content_in_any_layout(monkeypatch):
    """A column-major copy of the matrix hits the entries its row-major original made (the key is the column's content, read in place), and a column whose values
    changed is scored again."""
    cols, X, y = _data()
    widths = []
    real = backends._mi_classif_batch

    def spy(mat, *args, **kwargs):
        """Record the width of each batch MI call."""
        widths.append(int(mat.shape[1]))
        return real(mat, *args, **kwargs)

    monkeypatch.setattr(backends, "_mi_classif_batch", spy)
    changed = X.copy()
    changed[::7, 2] += 1.0
    with memo.orth_scoring_memo_scope():
        first = memo.cached_raw_mi_baseline(cols, X, y, nbins=10)
        again = memo.cached_raw_mi_baseline(cols, np.asfortranarray(X), y, nbins=10)
        other = memo.cached_raw_mi_baseline(cols, changed, y, nbins=10)
    assert widths == [6, 1]
    assert again == first
    assert {c: other[c] for c in cols if c != "c2"} == {c: first[c] for c in cols if c != "c2"} and other["c2"] != first["c2"]


def test_a_column_major_matrix_is_scored_in_blocks_without_a_whole_copy(monkeypatch):
    """A column-major matrix scored on the column-block path reaches the scorer as views of itself (no row-major copy of the whole matrix) and with the row-major values."""
    from mlframe.feature_selection.filters import hermite_fe

    cols, X, y = _data()
    want = memo.cached_raw_mi_baseline(cols, X, y, nbins=10)
    Xf = np.asfortranarray(X)
    seen = []
    real = hermite_fe.plugin_mi_classif_batch_dispatch

    def spy(block, *args, **kwargs):
        """Record whether each scored block shares memory with the column-major matrix."""
        seen.append(np.shares_memory(block, Xf))
        return real(block, *args, **kwargs)

    monkeypatch.setattr(backends, "_mi_path_for", lambda *a, **k: "cpu_blocks")
    monkeypatch.setattr(hermite_fe, "plugin_mi_classif_batch_dispatch", spy)
    with memo.orth_scoring_memo_scope():
        got = memo.cached_raw_mi_baseline(cols, Xf, y, nbins=10)
    assert seen and all(seen)
    assert got == want


def test_the_unknown_columns_of_a_partly_known_matrix_are_scored_in_blocks(monkeypatch):
    """With some columns known, the rest are gathered and scored a block at a time (one column per block here) and give the values of a whole-matrix call."""
    cols, X, y = _data()
    want = memo.cached_raw_mi_baseline(cols, X, y, nbins=10)
    widths = []
    real = backends._mi_classif_batch

    def spy(mat, *args, **kwargs):
        """Record the width of each batch MI call."""
        widths.append(int(mat.shape[1]))
        return real(mat, *args, **kwargs)

    monkeypatch.setattr(memo, "_MISSING_BLOCK_BYTES", 4000 * 4)
    with memo.orth_scoring_memo_scope():
        memo.cached_raw_mi_baseline(cols[:2], X[:, :2], y, nbins=10)
        monkeypatch.setattr(backends, "_mi_classif_batch", spy)
        got = memo.cached_raw_mi_baseline(cols, np.asfortranarray(X), y, nbins=10)
    assert widths == [1, 1, 1, 1]
    assert got == want
