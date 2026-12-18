"""The fit-scoped memo keeps the shared ``|corr|`` matrix as single values plus the exact double pairs at the threshold; the pairs, the cluster ranking block and the
off-diagonal maximum read from it equal the reads of the double matrix, and the blocked reads equal the whole-triangle ones."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _abs_corr_matrix as A
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M


def _matrix(p: int = 40, seed: int = 0) -> np.ndarray:
    """A symmetric double ``|corr|`` matrix with a duplicate pair (1.0), a NaN entry and values that round differently in single precision."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0.0, 1.0, (p, p))
    m = np.triu(a, 1)
    m = m + m.T
    np.fill_diagonal(m, 1.0)
    m[2, 9] = m[9, 2] = 1.0
    m[4, 5] = m[5, 4] = np.nan
    m[6, 7] = m[7, 6] = 0.7 + 1e-12  # rounds to 0.7 in single precision
    return m


def _loop_pairs(m: np.ndarray, thr: float, below: float) -> list:
    """The former whole-triangle read."""
    iu, ju = np.triu_indices(m.shape[0], 1)
    c = np.asarray(m, dtype=np.float64)[iu, ju]
    keep = np.isfinite(c) & (c >= thr) & (c < below)
    return list(zip(iu[keep].tolist(), ju[keep].tolist(), c[keep].tolist()))


@pytest.mark.parametrize("block", [1, 7, 512])
def test_blocked_pairs_equal_the_whole_triangle(monkeypatch, block):
    """Pairs read in blocks of rows equal the whole-triangle read, in its row-major order."""
    monkeypatch.setattr(A, "_PAIR_BLOCK_ROWS", block)
    m = _matrix()
    i, j, c = A.abs_corr_pairs(m, 0.7, 1.0 - 1e-12)
    assert list(zip(i.tolist(), j.tolist(), c.tolist())) == _loop_pairs(m, 0.7, 1.0 - 1e-12)


def test_compact_pairs_at_the_threshold_are_the_exact_doubles(monkeypatch):
    """At the threshold the compact matrix gives the double values (the 0.7 + 1e-12 entry stays above 0.7 + 1e-13), not their single rounding."""
    monkeypatch.setattr(A, "_PAIR_BLOCK_ROWS", 7)
    m = _matrix()
    compact = A.CompactAbsCorr(m, 0.7)
    assert compact.values.dtype == np.float32 and compact.nbytes < m.nbytes
    for thr in (0.7, 0.7 + 1e-13, 0.9):
        i, j, c = A.abs_corr_pairs(compact, thr, 1.0 - 1e-12)
        assert list(zip(i.tolist(), j.tolist(), c.tolist())) == _loop_pairs(m, thr, 1.0 - 1e-12)
    assert (6, 7, 0.7 + 1e-12) in list(zip(*[x.tolist() for x in A.abs_corr_pairs(compact, 0.7 + 1e-13, 1.0)]))


def test_offdiag_max_and_submatrix_match_the_double_matrix():
    """The off-diagonal maximum and a cluster block equal the double matrix's (the block's single values within one rounding, its pairs at the threshold exact)."""
    m = _matrix()
    m[2, 9] = m[9, 2] = 0.95 + 1e-12
    off = m[~np.eye(m.shape[0], dtype=bool)]
    ref_max = float(np.abs(off[np.isfinite(off)]).max())
    compact = A.CompactAbsCorr(m, 0.7)
    assert A.abs_corr_offdiag_max(compact) == ref_max == A.abs_corr_offdiag_max(m)
    idx = [9, 2, 6, 7, 11]
    sub = A.abs_corr_submatrix(compact, idx)
    ref = m[np.ix_(idx, idx)]
    np.testing.assert_allclose(sub, ref, rtol=1e-7, atol=0)
    big = ref >= 0.7
    assert np.array_equal(sub[big], ref[big])
    assert np.array_equal(A.abs_corr_submatrix(m, idx), ref)


def test_offdiag_max_without_pairs_reads_the_values():
    """Below every threshold (no exact pairs) the maximum is the single-value one; an all-NaN off-diagonal has none."""
    m = np.array([[1.0, 0.25], [0.25, 1.0]])
    assert A.abs_corr_offdiag_max(A.CompactAbsCorr(m, 0.9)) == 0.25
    assert A.abs_corr_offdiag_max(np.array([[1.0, np.nan], [np.nan, 1.0]])) is None


def test_the_memo_holds_the_compact_matrix_and_the_families_read_it(monkeypatch):
    """Inside a scope the memo stores the compact form; the diff-basis pairs and the cluster discovery read from it equal the plain build's."""
    from mlframe.feature_selection.filters import _orthogonal_cluster_basis_fe as cl
    from mlframe.feature_selection.filters import _orthogonal_diff_basis_fe as df

    monkeypatch.setattr("mlframe.feature_selection.filters._dense_abs_corr_device.dense_abs_corr_device", lambda *a, **k: None)
    rng = np.random.default_rng(3)
    base = rng.standard_normal((500, 4)).astype(np.float32)
    cols = {f"c{i}": base[:, i % 4] + 0.3 * rng.standard_normal(500).astype(np.float32) for i in range(16)}
    X = pd.DataFrame(cols)
    ref_pairs = df.detect_correlated_pairs(X, list(X.columns), corr_threshold=0.6, max_pairs=1000)
    ref_clusters = cl.detect_clusters_by_correlation(X, list(X.columns), corr_threshold=0.6, min_cluster_size=3, max_cluster_size=3)
    with M.orth_scoring_memo_scope():
        _names, held = M.cached_dense_finite_corr_matrix(X, list(X.columns), dtype=np.float32, exact_above=0.6)
        assert isinstance(held, A.CompactAbsCorr)
        assert df.detect_correlated_pairs(X, list(X.columns), corr_threshold=0.6, max_pairs=1000) == ref_pairs
        assert cl.detect_clusters_by_correlation(X, list(X.columns), corr_threshold=0.6, min_cluster_size=3, max_cluster_size=3) == ref_clusters
    assert ref_pairs and ref_clusters


def test_offdiag_max_without_a_threshold_is_the_double_maximum():
    """A matrix kept without a threshold (meta-scorer's) still reports the double maximum, not its single rounding."""
    m = np.array([[1.0, 0.9 + 1e-12, 0.1], [0.9 + 1e-12, 1.0, 0.2], [0.1, 0.2, 1.0]])
    assert A.abs_corr_offdiag_max(A.CompactAbsCorr(m, None)) == 0.9 + 1e-12


def test_a_thresholded_matrix_without_pairs_scans_only_when_asked(monkeypatch):
    """No pair at or above the threshold: the build reads no maximum (0.8 s at 10000 columns, read by no caller); ``offdiag_max`` reads the single values when asked."""
    calls = []
    real = A._dense_offdiag_max

    def counted(m):
        """The real scan, counted."""
        calls.append(m.dtype)
        return real(m)

    monkeypatch.setattr(A, "_dense_offdiag_max", counted)
    c = A.CompactAbsCorr(np.array([[1.0, 0.25], [0.25, 1.0]]), 0.9)
    assert calls == [] and c.top is None
    assert c.offdiag_max() == 0.25 and calls == [np.float32]
    A.CompactAbsCorr(np.array([[1.0, 0.25], [0.25, 1.0]]), None)
    assert calls == [np.float32, np.float64]  # without a threshold the double maximum is read at the build
