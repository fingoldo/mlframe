"""The bootstrap MI of a column against the same seeded resamples and labels is scored once: a repeat is a lookup, new columns are scored as one block, the values equal the uncached ones."""

import numpy as np
import pytest

import mlframe.feature_selection.filters._orthogonal_bootstrap_mi_fe as B


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    """A small memo threshold and an empty memo around each test."""
    monkeypatch.setattr(B, "_REPLICATE_MEMO_MIN_CELLS", 1000)
    B._REPLICATE_MEMO.clear()
    yield
    B._REPLICATE_MEMO.clear()


def _data(n=3000, k=6, seed=0):
    """Float32 columns, a binary target and the seeded resamples of the fit."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.standard_normal((n, k)).astype(np.float32)
    X[:, 0] += 1.0 * y
    reps = B.seeded_bootstrap_rows(7, y, n, int(0.8 * n), 5)
    return X, y, reps


def test_repeat_is_a_lookup_with_equal_values(monkeypatch):
    """The second call reaches no scorer and returns the first call's matrix."""
    X, y, reps = _data()
    first = B._replicate_mi(X, y, reps, 10)
    real = B._replicate_mi_uncached
    calls = []
    monkeypatch.setattr(B, "_replicate_mi_uncached", lambda *a, **kw: calls.append(1))
    second = B._replicate_mi(X, y, reps, 10)
    assert calls == []
    np.testing.assert_array_equal(second, first)
    np.testing.assert_allclose(first, real(X, y, reps, 10), rtol=0, atol=1e-12)


def test_new_columns_are_scored_as_one_block(monkeypatch):
    """Four known and two new columns: the scorer sees a two-column block and the merged matrix equals the uncached one."""
    X, y, reps = _data()
    B._replicate_mi(X[:, :4], y, reps, 10)
    widths = []
    real = B._replicate_mi_uncached
    monkeypatch.setattr(B, "_replicate_mi_uncached", lambda M, *a, **kw: (widths.append(M.shape[1]), real(M, *a, **kw))[1])
    merged = B._replicate_mi(X, y, reps, 10)
    assert widths == [2]
    np.testing.assert_allclose(merged, real(X, y, reps, 10), rtol=0, atol=1e-12)


def test_other_resamples_or_labels_do_not_hit(monkeypatch):
    """The same columns against other resamples, or other labels, are scored again."""
    X, y, reps = _data()
    B._replicate_mi(X, y, reps, 10)
    other_reps = B.seeded_bootstrap_rows(8, y, len(y), int(0.8 * len(y)), 5)
    widths = []
    real = B._replicate_mi_uncached
    monkeypatch.setattr(B, "_replicate_mi_uncached", lambda M, *a, **kw: (widths.append(M.shape[1]), real(M, *a, **kw))[1])
    B._replicate_mi(X, y, other_reps, 10)
    B._replicate_mi(X, 1 - y, reps, 10)
    assert widths == [X.shape[1], X.shape[1]]
