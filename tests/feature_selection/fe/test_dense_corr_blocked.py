"""The dense |corr| matrix of the cluster- and diff-basis families is built block by block when ``np.corrcoef``'s double copy of the stacked columns would not fit the free
memory; the blocked build equals ``np.abs(np.corrcoef(...))`` to rounding, and the memo routes a wide request to it."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M


def _rows(k: int = 25, n: int = 3000) -> list:
    """Float32 rows with a near-duplicate pair and a scaled copy."""
    rng = np.random.default_rng(0)
    rows = [rng.standard_normal(n).astype(np.float32) for _ in range(k)]
    rows[3] = (2.0 * rows[1] + 0.01 * rows[2]).astype(np.float32)
    rows[7] = (-0.5 * rows[4] + 3.0).astype(np.float32)
    return rows


def test_blocked_build_equals_corrcoef(monkeypatch):
    """Blocks of 7 rows over 25 give ``np.abs(np.corrcoef)`` to one rounding, with the correlated pairs at their values."""
    monkeypatch.setattr(M, "_CORR_BLOCK_ROWS", 7)
    rows = _rows()
    ref = np.abs(np.corrcoef(np.vstack(rows)))
    got = M._blocked_abs_corrcoef(rows)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-15)
    assert got[1, 3] > 0.99 and got[4, 7] > 0.999999


def test_wide_request_takes_the_blocked_build(monkeypatch):
    """Past the memory bound the memo's host build is the blocked one (the device twin declined), with the same names and values as the stacked build."""
    rows = _rows(k=12, n=2000)
    X = pd.DataFrame({f"c{i}": r for i, r in enumerate(rows)})
    monkeypatch.setattr("mlframe.feature_selection.filters._dense_abs_corr_device.dense_abs_corr_device", lambda *a, **k: None)
    monkeypatch.setattr(M, "_corr_needs_blocks", lambda k, n: False)
    names_ref, ref = M.cached_dense_finite_corr_matrix(X, None, dtype=np.float32)
    calls = []
    real = M._blocked_abs_corrcoef
    monkeypatch.setattr(M, "_corr_needs_blocks", lambda k, n: True)
    monkeypatch.setattr(M, "_blocked_abs_corrcoef", lambda r: calls.append(len(r)) or real(r))
    names, got = M.cached_dense_finite_corr_matrix(X, None, dtype=np.float32)
    assert calls == [12] and names == names_ref
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-15)


def test_source_dedup_takes_the_blocked_build_past_the_memory_bound(monkeypatch):
    """The collinear-source dedup's dense |corr| (the numpy backend) is the blocked build past the bound, equal to the stacked ``np.corrcoef`` and kept as the same columns."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_dedup as D

    rows = _rows(k=14, n=2500)
    monkeypatch.setattr(D, "_resolve_pc_backend", lambda q, r, n: "numpy")
    monkeypatch.setattr(M, "_corr_needs_blocks", lambda k, n: False)
    _m_ref, ref = D._dense_abs_corr(rows)
    monkeypatch.setattr(M, "_corr_needs_blocks", lambda k, n: True)
    monkeypatch.setattr(M, "_CORR_BLOCK_ROWS", 5)
    dense, got = D._dense_abs_corr(rows)
    assert dense is not None and dense.shape == (14, 2500)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-15)
