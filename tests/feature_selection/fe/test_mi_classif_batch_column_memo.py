"""``_mi_classif_batch`` remembers the MI of the columns it scored: a repeated column is a lookup, a partly known matrix scores only the unknown columns, and the values equal the uncached ones."""

import numpy as np
import pytest

import mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_mi_backends as B
from mlframe.feature_selection.filters._fe_resident_operands import clear_column_mi_memo, clear_fe_resident_operands


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """A small memo threshold and empty memos around each test."""
    monkeypatch.setattr(B, "_COLUMN_MEMO_MIN_CELLS", 1000)
    clear_fe_resident_operands()
    clear_column_mi_memo()
    yield
    clear_fe_resident_operands()
    clear_column_mi_memo()


def _data(n=4000, k=8, seed=0):
    """Float32 columns of mixed strength and a binary target."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.standard_normal((n, k)).astype(np.float32)
    X[:, 0] += 1.2 * y
    return X, y


def test_repeat_call_is_a_lookup_with_the_same_values(monkeypatch):
    """The second call of the same matrix reaches no scorer and returns the first call's values."""
    X, y = _data()
    first = B._mi_classif_batch(X, y, nbins=10)
    calls = []
    monkeypatch.setattr(B, "_mi_classif_batch_uncached", lambda *a, **kw: calls.append(1))
    second = B._mi_classif_batch(X, y, nbins=10)
    assert calls == []
    np.testing.assert_allclose(second, first, rtol=0, atol=1e-6)


def test_partly_known_matrix_scores_only_the_new_columns(monkeypatch):
    """Four known and two new columns: the scorer sees the two new ones, and the merged vector equals the uncached MI of the whole matrix."""
    X, y = _data()
    B._mi_classif_batch(X[:, :4], y, nbins=10)
    widths = []
    real = B._mi_classif_batch_uncached

    def spy(M, *a, **kw):
        """Record the width, then score."""
        widths.append(M.shape[1])
        return real(M, *a, **kw)

    monkeypatch.setattr(B, "_mi_classif_batch_uncached", spy)
    merged = B._mi_classif_batch(X[:, :6], y, nbins=10)
    assert widths == [2]
    np.testing.assert_allclose(merged, real(X[:, :6], y, nbins=10), rtol=0, atol=1e-6)


def test_other_labels_or_bins_do_not_hit(monkeypatch):
    """The same columns against other labels, or with another ``nbins``, are scored again."""
    X, y = _data()
    B._mi_classif_batch(X, y, nbins=10)
    widths = []
    real = B._mi_classif_batch_uncached
    monkeypatch.setattr(B, "_mi_classif_batch_uncached", lambda M, *a, **kw: (widths.append(M.shape[1]), real(M, *a, **kw))[1])
    B._mi_classif_batch(X, 1 - y, nbins=10)
    B._mi_classif_batch(X, y, nbins=5)
    assert widths == [X.shape[1], X.shape[1]]


def test_small_matrix_skips_the_memo(monkeypatch):
    """A matrix below the cell threshold is scored every time."""
    monkeypatch.setattr(B, "_COLUMN_MEMO_MIN_CELLS", 10**9)
    X, y = _data()
    calls = []
    real = B._mi_classif_batch_uncached
    monkeypatch.setattr(B, "_mi_classif_batch_uncached", lambda *a, **kw: (calls.append(1), real(*a, **kw))[1])
    B._mi_classif_batch(X, y, nbins=10)
    B._mi_classif_batch(X, y, nbins=10)
    assert len(calls) == 2


def test_memo_survives_the_operand_cache_teardown(monkeypatch):
    """The FE-step teardown drops the device operands but not the stored MI values: a column scored before it is a lookup after it."""
    X, y = _data()
    B._mi_classif_batch(X, y, nbins=10)
    clear_fe_resident_operands()
    calls = []
    monkeypatch.setattr(B, "_mi_classif_batch_uncached", lambda *a, **kw: calls.append(1))
    B._mi_classif_batch(X, y, nbins=10)
    assert calls == []
